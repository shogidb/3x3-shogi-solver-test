/// Open-addressing key -> index table (linear probing, load <= 0.8).
/// Much leaner than a general HashMap for millions of u128 keys: one
/// u32 slot per entry, keys themselves live in `Solution::keys`.
/// Capacity is not rounded up to a power of two (that wasted up to
/// 2x slots at some sizes: 25.3M keys got a 67.1M-slot table); the
/// home slot uses Fibonacci hashing instead of a mask.
pub(crate) struct KeyIndex {
    slots: Vec<u32>,
    /// SH33_BINARY_INDEX: keys are sorted, so lookup is a binary
    /// search over the key array itself and no slot table is
    /// allocated. For the largest signatures the slot table alone
    /// is ~1 GB (RBSNLP: 202.9M keys -> 253M u32 slots) and pushed
    /// exact-DTM finalisation over the memory limit (peak RSS
    /// 5.9 GB, OOM) even though every root was already resolved.
    /// Slower per lookup, so opt-in only.
    sorted_len: Option<usize>,
}

const EMPTY_SLOT: u32 = u32::MAX;

fn hash_key(key: u128) -> u64 {
    // FxHash-style multiply-rotate over the folded key: one multiply
    // is enough avalanche for Fibonacci home-slot mapping, and this
    // runs once per edge lookup (the solver's hottest operation).
    let x = (key as u64) ^ ((key >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x.rotate_left(23) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95)
}

impl KeyIndex {
    fn home(&self, key: u128) -> usize {
        // Fibonacci hashing: high bits of hash * capacity.
        ((hash_key(key) as u128 * self.slots.len() as u128) >> 64) as usize
    }

    pub(crate) fn build_with(n: usize, key_at: impl Fn(usize) -> u128) -> Self {
        if std::env::var_os("SH33_BINARY_INDEX").is_some() {
            assert!(
                (1..n).all(|i| key_at(i - 1) < key_at(i)),
                "SH33_BINARY_INDEX requires strictly sorted keys"
            );
            return KeyIndex { slots: Vec::new(), sorted_len: Some(n) };
        }
        let capacity = (n * 5 / 4).max(16);
        let mut index = KeyIndex { slots: vec![EMPTY_SLOT; capacity], sorted_len: None };
        for i in 0..n {
            let k = key_at(i);
            let mut slot = index.home(k);
            while index.slots[slot] != EMPTY_SLOT {
                slot += 1;
                if slot == capacity {
                    slot = 0;
                }
            }
            index.slots[slot] = i as u32;
        }
        index
    }

    /// Lookup against SoA storage, comparing the u64 low part first
    /// (almost every probe step rejects there, so the hi/top parts
    /// are rarely touched).
    /// Prefetch the home slot cache line for a coming lookup.
    pub(crate) fn prefetch(&self, key: u128) {
        if self.sorted_len.is_some() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let slot = self.home(key);
            std::arch::x86_64::_mm_prefetch(
                self.slots.as_ptr().add(slot) as *const i8,
                std::arch::x86_64::_MM_HINT_T0,
            );
        }
    }

    pub(crate) fn get_store(&self, key: u128, store: &KeyStore) -> Option<u32> {
        assert!(self.sorted_len.is_none(), "get_store unsupported in binary-index mode");
        let capacity = self.slots.len();
        let lo = key as u64;
        let hi = (key >> 64) as u32;
        let top = (key >> 96) as u64;
        let mut slot = self.home(key);
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            let i = idx as usize;
            if store.lo[i] == lo
                && store.hi[i] == hi
                && ((store.top[i / 64] >> (i % 64)) & 1) == top
            {
                return Some(idx);
            }
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
    }

    pub(crate) fn get(&self, key: u128, key_at: impl Fn(u32) -> u128) -> Option<u32> {
        if let Some(n) = self.sorted_len {
            let (mut lo, mut hi) = (0usize, n);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                match key_at(mid as u32).cmp(&key) {
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                    std::cmp::Ordering::Equal => return Some(mid as u32),
                }
            }
            return None;
        }
        let capacity = self.slots.len();
        let mut slot = self.home(key);
        loop {
            let idx = self.slots[slot];
            if idx == EMPTY_SLOT {
                return None;
            }
            if key_at(idx) == key {
                return Some(idx);
            }
            slot += 1;
            if slot == capacity {
                slot = 0;
            }
        }
    }
}

/// File-backed (mmap) fixed-size array of POD values, zero-filled.
/// For the compact attractor intern table: at ~230M discovered
/// states the RAM slot table (u64 hash + u32 id per slot) must
/// double from 268M to 536M slots, and old+new tables together
/// OOMed (peak RSS 5.8 GB). mmap pages are evictable page cache,
/// so a pre-sized table on SSD does not count against the limit
/// the same way. No munmap on drop (process-lifetime tables).
pub(crate) struct MmapVec<T: Copy> {
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> MmapVec<T> {
    pub(crate) fn new(path: &std::path::Path, len: usize) -> Self {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .expect("mmap vec file");
        let bytes = len * std::mem::size_of::<T>();
        file.set_len(bytes as u64).expect("mmap vec size");
        extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, 1 | 2, 1, file.as_raw_fd(), 0) };
        assert!(ptr as isize != -1, "mmap failed");
        MmapVec { ptr: ptr as *mut T, len }
    }
    /// Open an existing file without truncating (contents kept).
    pub(crate) fn open_existing(path: &std::path::Path, len: usize) -> Self {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .expect("mmap vec reopen");
        let bytes = len * std::mem::size_of::<T>();
        assert_eq!(file.metadata().unwrap().len(), bytes as u64, "mmap vec size mismatch");
        extern "C" {
            fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, 1 | 2, 1, file.as_raw_fd(), 0) };
        assert!(ptr as isize != -1, "mmap failed");
        MmapVec { ptr: ptr as *mut T, len }
    }
    /// Drop resident pages (file contents kept; next access
    /// re-reads from disk). Bounds page-cache/RSS pressure when
    /// many large tables are cycled through.
    pub(crate) fn drop_pages(&self) {
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        unsafe {
            madvise(
                self.ptr as *mut u8,
                self.len * std::mem::size_of::<T>(),
                4, // MADV_DONTNEED
            );
        }
    }
    /// msync MS_SYNC: make mmap writes durable (checkpoint
    /// contract for file-backed attractor arrays).
    pub(crate) fn sync(&self) {
        extern "C" {
            fn msync(addr: *mut u8, len: usize, flags: i32) -> i32;
        }
        let rc = unsafe {
            msync(self.ptr as *mut u8, self.len * std::mem::size_of::<T>(), 4)
        };
        assert_eq!(rc, 0, "msync failed");
    }
    /// MADV_RANDOM: access is random (attractor predecessors);
    /// readahead only evicts useful pages.
    pub(crate) fn advise_random(&self) {
        extern "C" {
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        unsafe {
            madvise(self.ptr as *mut u8, self.len * std::mem::size_of::<T>(), 1);
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.len
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }.iter()
    }
}

impl<T: Copy> std::ops::Index<usize> for MmapVec<T> {
    type Output = T;
    fn index(&self, i: usize) -> &T {
        unsafe { &*self.ptr.add(i) }
    }
}
impl<T: Copy> std::ops::IndexMut<usize> for MmapVec<T> {
    fn index_mut(&mut self, i: usize) -> &mut T {
        unsafe { &mut *self.ptr.add(i) }
    }
}

/// Position keys stored structure-of-arrays style: the 97-bit key as
/// a u64 low part, a u32 high part, and the top bit in a bitset =
/// 12.125 B/position instead of 16 for Vec<u128>. Used inside the
/// solver at peak memory; the finished Solution materialises
/// Vec<u128> for its public API.
pub(crate) struct KeyStore {
    pub(crate) lo: Vec<u64>,
    pub(crate) hi: Vec<u32>,
    pub(crate) top: Vec<u64>,
}

impl KeyStore {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        KeyStore {
            lo: Vec::with_capacity(capacity),
            hi: Vec::with_capacity(capacity),
            top: Vec::with_capacity(capacity.div_ceil(64)),
        }
    }
    pub(crate) fn push(&mut self, key: u128) {
        let i = self.lo.len();
        if i % 64 == 0 {
            self.top.push(0);
        }
        if key >> 96 != 0 {
            let last = self.top.len() - 1;
            self.top[last] |= 1u64 << (i % 64);
        }
        self.lo.push(key as u64);
        self.hi.push((key >> 64) as u32);
    }
    pub(crate) fn get(&self, i: usize) -> u128 {
        let top = (self.top[i / 64] >> (i % 64)) & 1;
        self.lo[i] as u128 | ((self.hi[i] as u128) << 64) | ((top as u128) << 96)
    }
    pub(crate) fn len(&self) -> usize {
        self.lo.len()
    }
    pub(crate) fn shrink_to_fit(&mut self) {
        self.lo.shrink_to_fit();
        self.hi.shrink_to_fit();
        self.top.shrink_to_fit();
    }
    /// Concatenate another store (parallel enumeration merge), shifting
    /// its top-bit bitset by this store's length.
    pub(crate) fn append(&mut self, other: KeyStore) {
        let base = self.len();
        let other_len = other.len();
        self.lo.extend(other.lo);
        self.hi.extend(other.hi);
        self.top.resize((base + other_len).div_ceil(64), 0);
        let word_shift = base / 64;
        let bit_shift = base % 64;
        for (i, &w) in other.top.iter().enumerate() {
            if w == 0 {
                continue;
            }
            self.top[word_shift + i] |= w << bit_shift;
            if bit_shift != 0 && word_shift + i + 1 < self.top.len() {
                self.top[word_shift + i + 1] |= w >> (64 - bit_shift);
            }
        }
    }
}

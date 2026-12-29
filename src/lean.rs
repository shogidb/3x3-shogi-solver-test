use crate::{
    canonical_key_from_key, cell_kind, classify_perpetual_with, legal_moves_into, next_key,
    KeyStore, Move, Position, Solution, HAND_BITS_PER_OWNER, HAND_OFFSET, KING, TURN_SHIFT,
};

/// Lean packed key for one material signature: board (54 bits) +
/// sente hand counts (only kinds present, field width sized to the
/// signature count) + turn. Gote's hand is determined by the
/// signature minus board pieces minus sente's hand. For 6-piece
/// signatures this fits in 61 bits, vs 12.125 B/position for the
/// generic key store — the difference that lets a ~203M-position
/// signature fit in the VM's 6 GB cgroup.
pub(crate) struct LeanPack {
    material: [u8; 7],
    /// (shift in 97-bit key, shift in packed key, bits) per kind.
    fields: [(u32, u32, u32); 7],
    turn_shift: u32,
}

impl LeanPack {
    fn new(material: [u8; 7]) -> Self {
        let mut fields = [(0, 0, 0); 7];
        let mut shift = 54u32;
        for kind in 0..7 {
            let bits = if material[kind] == 0 {
                0
            } else {
                32 - (material[kind] as u32).leading_zeros()
            };
            fields[kind] = (54 + HAND_OFFSET[kind], shift, bits);
            shift += bits;
        }
        assert!(shift < 64, "lean pack overflow: {shift} bits");
        LeanPack { material, fields, turn_shift: shift }
    }

    fn pack(&self, key: u128) -> u64 {
        let mut p = (key as u64) & ((1u64 << 54) - 1);
        for &(src, dst, bits) in &self.fields {
            if bits > 0 {
                let v = ((key >> src) & ((1u128 << bits) - 1)) as u64;
                p |= v << dst;
            }
        }
        if (key >> TURN_SHIFT) & 1 == 1 {
            p |= 1u64 << self.turn_shift;
        }
        p
    }

    pub(crate) fn unpack(&self, p: u64) -> u128 {
        let board_bits = p & ((1u64 << 54) - 1);
        let mut key = board_bits as u128;
        let mut board_counts = [0u8; 7];
        for sq in 0..9 {
            let c = ((board_bits >> (sq * 6)) & 0x3f) as u8;
            if c != 0 && cell_kind(c) != KING {
                board_counts[(cell_kind(c) - 1) as usize] += 1;
            }
        }
        for kind in 0..7 {
            let (_, dst, bits) = self.fields[kind];
            let sente = if bits > 0 {
                ((p >> dst) & ((1u64 << bits) - 1)) as u8
            } else {
                0
            };
            let gote = self.material[kind] - board_counts[kind] - sente;
            key |= (sente as u128) << (54 + HAND_OFFSET[kind]);
            key |= (gote as u128)
                << (54 + HAND_BITS_PER_OWNER + HAND_OFFSET[kind]);
        }
        if (p >> self.turn_shift) & 1 == 1 {
            key |= 1u128 << TURN_SHIFT;
        }
        key
    }
}

/// Open-addressing index over lean packed keys, load factor 16/17.
/// Slots are bit-packed at the minimum width that holds every index
/// plus an all-ones empty sentinel (28 bits at 203M positions,
/// saving ~0.11 GB vs u32 slots — part of fitting RBSNLP in the
/// VM's 6 GB cgroup).
struct LeanIndex {
    slots: Vec<u8>,
    capacity: usize,
    bits: u32,
    empty: u32,
}

impl LeanIndex {
    fn home(&self, p: u64) -> usize {
        let x = p.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let x = (x.rotate_left(23) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
        ((x as u128 * self.capacity as u128) >> 64) as usize
    }

    fn slot(&self, at: usize) -> u32 {
        let bit = at * self.bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.slots[byte..byte + 8]);
        ((u64::from_le_bytes(buf) >> shift) & ((1u64 << self.bits) - 1)) as u32
    }

    fn set_slot(&mut self, at: usize, value: u32) {
        let bit = at * self.bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&self.slots[byte..byte + 8]);
        let mask = ((1u64 << self.bits) - 1) << shift;
        let word = (u64::from_le_bytes(buf) & !mask) | ((value as u64) << shift);
        self.slots[byte..byte + 8].copy_from_slice(&word.to_le_bytes());
    }

    fn build(packed: &[u64]) -> Self {
        let n = packed.len();
        // Width so that indices 0..n and the all-ones sentinel fit.
        let bits = (32 - (n as u32).leading_zeros()).max(1);
        assert!(bits <= 32, "lean index overflow: {n} positions");
        let capacity = (n * 17 / 16).max(16);
        // 0xff fill = every slot holds the all-ones sentinel; the
        // +8 pad lets slot()/set_slot() read a full u64 at the end.
        let mut index = LeanIndex {
            slots: vec![0xff; (capacity * bits as usize).div_ceil(8) + 8],
            capacity,
            bits,
            empty: (1u64 << bits) as u32 - 1,
        };
        for (i, &p) in packed.iter().enumerate() {
            let mut slot = index.home(p);
            while index.slot(slot) != index.empty {
                slot += 1;
                if slot == capacity {
                    slot = 0;
                }
            }
            index.set_slot(slot, i as u32);
        }
        index
    }

    fn get(&self, p: u64, packed: &[u64]) -> Option<u32> {
        let mut slot = self.home(p);
        loop {
            let i = self.slot(slot);
            if i == self.empty {
                return None;
            }
            if packed[i as usize] == p {
                return Some(i);
            }
            slot += 1;
            if slot == self.capacity {
                slot = 0;
            }
        }
    }
}

/// Result of the lean solve, kept in packed form: materialising
/// u128 keys (16 B/position) alongside the packed array would add
/// ~3.2 GB at 203M positions and OOM after the solve itself fits.
pub(crate) struct LeanSolution {
    pub(crate) material: [u8; 7],
    pub(crate) pack: LeanPack,
    /// Packed keys sorted by unpacked (97-bit) key.
    pub(crate) packed: Vec<u64>,
    pub(crate) value: Vec<i8>,
    pub(crate) dtm: Vec<i16>,
    pub(crate) perpetual: Vec<i8>,
    pub(crate) edges: usize,
}

/// Lean solve for oversized signatures: packed u64 keys, high-load
/// index, two-pass reverse CSR, index dropped before retrograde.
/// Peak ~27 B/position vs ~35 for the generic path. Results must
/// agree exactly with `solve_canonical` (tested).
pub(crate) fn solve_lean_core(material: [u8; 7], store: KeyStore, threads: usize) -> LeanSolution {
    let timing = std::env::var_os("SH33_TIMING").is_some();
    let t0 = std::time::Instant::now();
    let pack = LeanPack::new(material);
    let n = store.len();
    // Convert in place reusing the store's lo array: allocating a
    // separate packed vec alongside the store would add ~1.6 GB to
    // peak at 203M positions and OOM in the 6 GB cgroup.
    let KeyStore { mut lo, hi, top } = store;
    for i in 0..n {
        let k = lo[i] as u128
            | ((hi[i] as u128) << 64)
            | ((((top[i / 64] >> (i % 64)) & 1) as u128) << 96);
        lo[i] = pack.pack(k);
    }
    drop(hi);
    drop(top);
    lo.truncate(n);
    let packed = lo;
    let index = LeanIndex::build(&packed);
    let threads = threads.min(n.max(1));
    let chunk = n.div_ceil(threads * 16).max(1);
    let num_chunks = n.div_ceil(chunk);

    fn successors_lean(
        p: u64,
        pack: &LeanPack,
        index: &LeanIndex,
        packed: &[u64],
        move_buf: &mut Vec<Move>,
        seen: &mut Vec<u32>,
    ) {
        let k = pack.unpack(p);
        let pos = Position::from_key(k);
        seen.clear();
        legal_moves_into(&pos, move_buf);
        let mut succ: [u64; 32] = [0; 32];
        let mut n_succ = 0usize;
        for &mv in move_buf.iter() {
            let nk = canonical_key_from_key(next_key(&pos, k, mv));
            let sp = pack.pack(nk);
            if !succ[..n_succ].contains(&sp) && n_succ < succ.len() {
                succ[n_succ] = sp;
                n_succ += 1;
            }
        }
        for &sp in &succ[..n_succ] {
            if let Some(j) = index.get(sp, packed) {
                if !seen.contains(&j) {
                    seen.push(j);
                }
            }
        }
    }

    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    let mut remaining: Vec<u8> = vec![0; n];
    let in_degree: Vec<AtomicU32> = (0..=n).map(|_| AtomicU32::new(0)).collect();
    // Threads write out-degrees directly into disjoint slices of
    // `remaining` (no per-chunk parts duplicating it: that copy is
    // ~0.2 GB at 203M positions).
    {
        let mut slices: Vec<(usize, &mut [u8])> = Vec::with_capacity(num_chunks);
        let mut rest: &mut [u8] = &mut remaining;
        let mut start = 0usize;
        while start < n {
            let len = chunk.min(n - start);
            let (head, tail) = rest.split_at_mut(len);
            slices.push((start, head));
            rest = tail;
            start += len;
        }
        let queue = std::sync::Mutex::new(slices);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let index = &index;
                let packed = &packed;
                let pack = &pack;
                let queue = &queue;
                let in_degree = &in_degree;
                scope.spawn(move || {
                    let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                    let mut seen: Vec<u32> = Vec::new();
                    loop {
                        let item = queue.lock().unwrap().pop();
                        let Some((start, slice)) = item else { break };
                        for (off, cell) in slice.iter_mut().enumerate() {
                            let i = start + off;
                            successors_lean(packed[i], pack, index, packed, &mut move_buf, &mut seen);
                            *cell = u8::try_from(seen.len()).expect("out-degree exceeds u8");
                            for &j in &seen {
                                in_degree[j as usize + 1].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
    }
    // Reinterpret in_degree as reverse_offsets in place (same
    // layout); a second offsets array would add ~0.8 GB transient.
    let mut reverse_offsets: Vec<u32> = {
        let mut deg = std::mem::ManuallyDrop::new(in_degree);
        unsafe {
            Vec::from_raw_parts(deg.as_mut_ptr() as *mut u32, deg.len(), deg.capacity())
        }
    };
    for i in 0..n {
        reverse_offsets[i + 1] += reverse_offsets[i];
    }
    let total_edges = reverse_offsets[n] as usize;
    if timing {
        eprintln!("[timing] lean pass1 edges {total_edges}: {:.3}s", t0.elapsed().as_secs_f64());
    }
    let cursors: Vec<AtomicU32> = {
        let mut offsets = std::mem::ManuallyDrop::new(std::mem::take(&mut reverse_offsets));
        unsafe {
            Vec::from_raw_parts(offsets.as_mut_ptr() as *mut AtomicU32, offsets.len(), offsets.capacity())
        }
    };
    let mut reverse_edges = vec![0u32; total_edges];
    struct SyncPtr(*mut u32);
    unsafe impl Sync for SyncPtr {}
    let out_ptr = SyncPtr(reverse_edges.as_mut_ptr());
    let next_chunk = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let index = &index;
            let packed = &packed;
            let pack = &pack;
            let next_chunk = &next_chunk;
            let cursors = &cursors;
            let out_ptr = &out_ptr;
            scope.spawn(move || {
                let mut move_buf: Vec<Move> = Vec::with_capacity(32);
                let mut seen: Vec<u32> = Vec::new();
                loop {
                    let chunk_idx = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if chunk_idx >= num_chunks {
                        break;
                    }
                    let start = chunk_idx * chunk;
                    let end = (start + chunk).min(n);
                    for i in start..end {
                        successors_lean(packed[i], pack, index, packed, &mut move_buf, &mut seen);
                        for &j in &seen {
                            let slot = cursors[j as usize].fetch_add(1, Ordering::Relaxed);
                            unsafe {
                                *out_ptr.0.add(slot as usize) = i as u32;
                            }
                        }
                    }
                }
            });
        }
    });
    reverse_offsets = {
        let mut cursors = std::mem::ManuallyDrop::new(cursors);
        unsafe {
            Vec::from_raw_parts(cursors.as_mut_ptr() as *mut u32, cursors.len(), cursors.capacity())
        }
    };
    for i in (1..=n).rev() {
        reverse_offsets[i] = reverse_offsets[i - 1];
    }
    reverse_offsets[0] = 0;
    drop(index);
    if timing {
        eprintln!("[timing] lean reverse CSR: {:.3}s", t0.elapsed().as_secs_f64());
    }

    let mut value = vec![0i8; n];
    let mut dtm = vec![-1i16; n];
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    for i in 0..n {
        if remaining[i] == 0 {
            value[i] = -1;
            dtm[i] = 0;
            queue.push_back(i as u32);
        }
    }
    while let Some(j) = queue.pop_front() {
        let j = j as usize;
        for &pi in &reverse_edges[reverse_offsets[j] as usize..reverse_offsets[j + 1] as usize] {
            let p = pi as usize;
            if value[p] != 0 {
                continue;
            }
            if value[j] == -1 {
                value[p] = 1;
                dtm[p] = dtm[j] + 1;
                queue.push_back(pi);
            } else {
                remaining[p] -= 1;
                if remaining[p] == 0 {
                    value[p] = -1;
                    dtm[p] = dtm[j] + 1;
                    queue.push_back(pi);
                }
            }
        }
    }
    drop(reverse_edges);
    drop(reverse_offsets);
    drop(remaining);
    drop(queue);
    if timing {
        eprintln!("[timing] lean retrograde done: {:.3}s", t0.elapsed().as_secs_f64());
    }
    // Perpetual classification on the packed representation:
    // rebuilding the generic store+index here would peak at
    // packed + store + index + value/dtm > 6 GB at 203M positions.
    let index = LeanIndex::build(&packed);
    let perpetual = classify_perpetual_with(
        n,
        |i| pack.unpack(packed[i]),
        |k| index.get(pack.pack(k), &packed),
        &value,
        true,
    );
    drop(index);
    // Sort positions by unpacked key (LSD radix over indices) and
    // permute arrays in place, so the returned keys are sorted and
    // save_compact can skip its sort+aux allocation.
    let mut packed = packed;
    let mut value = value;
    let mut dtm = dtm;
    let mut perpetual = perpetual;
    {
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut aux = vec![0u32; n];
        for shift in (0..97).step_by(16) {
            let mut counts = vec![0u32; 1 << 16];
            for &i in &order {
                counts[((pack.unpack(packed[i as usize]) >> shift) & 0xffff) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for &i in &order {
                let b = ((pack.unpack(packed[i as usize]) >> shift) & 0xffff) as usize;
                aux[cursor[b] as usize] = i;
                cursor[b] += 1;
            }
            std::mem::swap(&mut order, &mut aux);
        }
        drop(aux);
        // In-place permutation: new[i] = old[order[i]].
        fn permute<T: Copy>(arr: &mut [T], order: &[u32]) {
            let mut visited = vec![false; arr.len()];
            for i in 0..arr.len() {
                if visited[i] {
                    continue;
                }
                let mut j = i;
                let tmp = arr[i];
                loop {
                    visited[j] = true;
                    let src = order[j] as usize;
                    if src == i {
                        arr[j] = tmp;
                        break;
                    }
                    arr[j] = arr[src];
                    j = src;
                }
            }
        }
        permute(&mut packed, &order);
        permute(&mut value, &order);
        permute(&mut dtm, &order);
        permute(&mut perpetual, &order);
    }
    LeanSolution {
        material,
        pack,
        packed,
        value,
        dtm,
        perpetual,
        edges: total_edges,
    }
}

pub(crate) fn solve_lean(material: [u8; 7], store: KeyStore, threads: usize) -> Solution {
    let lean = solve_lean_core(material, store, threads);
    let keys: Vec<u128> = lean.packed.iter().map(|&p| lean.pack.unpack(p)).collect();
    Solution {
        material: lean.material,
        keys,
        index: std::sync::OnceLock::new(),
        value: lean.value,
        dtm: lean.dtm,
        perpetual: lean.perpetual,
        edges: lean.edges,
        canonical: true,
    }
}

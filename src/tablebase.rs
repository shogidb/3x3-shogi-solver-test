use crate::{Solution, MATERIAL_CAPS};

impl Solution {
    /// Save the tablebase in the compact distribution format
    /// (`save_compact`); there is no separate bulky format any more.
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.save_compact(path)
    }

    /// Compact distribution format v3 (`SH33C003`), designed for
    /// per-signature xz-compressed release assets and the web UI:
    ///   header: magic 8B, material 7B, pad 1B, count u64 LE
    ///   stream 1: sorted canonical keys, delta-encoded as unsigned
    ///             LEB128 varints (first delta is the first key)
    ///   stream 2: one unsigned LEB128 outcome code per position, in
    ///             the same sorted-key order:
    ///               0 = draw, 1 = perpetual win, 2 = perpetual loss,
    ///               >=3: DTM = code - 3; DTM odd = win, even = loss
    ///             (win DTM is odd, loss DTM even, so this is exact
    ///             for any DTM, unlike the old 6-bit packed field).
    /// Sorted-key deltas are tiny (median gap 128 for SSPP), so the
    /// key stream xz-compresses to ~0.03 B/position and the whole
    /// file to ~0.38 B/position, vs 0.64 for the old fixed-record
    /// format. Decoding needs no enumeration order reproduction:
    /// keys are explicit, so lookup is a binary search.
    pub fn save_compact(&self, path: &std::path::Path) -> std::io::Result<()> {
        self.save_compact_impl(path, None)
    }

    /// Compact format v4 (`SH33C004`): every decisive position
    /// carries its exact fresh-position DTM (see `exact_dtm_all`:
    /// perpetual positions by history-game search, mate positions
    /// shortened where continuous check ends the game sooner than
    /// mate) encoded as code = DTM + 3; codes 1 and 2 are unused.
    /// The conclusion is simply "wins in N plies";
    /// continuous-check illegality is a property of a move in a
    /// game history, not of a position.
    pub fn save_compact_v4(
        &self,
        path: &std::path::Path,
        exact_dtm: &[i16],
    ) -> std::io::Result<()> {
        self.save_compact_impl(path, Some(exact_dtm))
    }

    fn save_compact_impl(
        &self,
        path: &std::path::Path,
        exact_dtm: Option<&[i16]>,
    ) -> std::io::Result<()> {
        use std::io::Write;
        fn write_varint(buf: &mut Vec<u8>, mut v: u128) {
            loop {
                let b = (v & 0x7f) as u8;
                v >>= 7;
                if v == 0 {
                    buf.push(b);
                    break;
                }
                buf.push(b | 0x80);
            }
        }
        // Streaming save for already-sorted keys (SH33_BINARY_INDEX,
        // the largest signatures): the general path allocates an
        // identity order array (~0.8 GB at 203M keys) plus both
        // encoded streams plus the whole file buffer, which OOMed
        // RBSNLP finalisation after exact DTM was already computed
        // (peak RSS 5.9 GB). Here keys are already in file order,
        // so encode and write in chunks: header, key stream, then
        // code stream in a second pass. Byte-identical output.
        if std::env::var_os("SH33_BINARY_INDEX").is_some() {
            assert!(
                self.keys.windows(2).all(|w| w[0] < w[1]),
                "SH33_BINARY_INDEX requires strictly sorted keys"
            );
            let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
            out.write_all(if exact_dtm.is_some() { b"SH33C004" } else { b"SH33C003" })?;
            out.write_all(&self.material)?;
            out.write_all(&[0])?;
            out.write_all(&(self.keys.len() as u64).to_le_bytes())?;
            let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
            let mut prev = 0u128;
            for &k in &self.keys {
                write_varint(&mut buf, k - prev);
                prev = k;
                if buf.len() >= (1 << 20) {
                    out.write_all(&buf)?;
                    buf.clear();
                }
            }
            out.write_all(&buf)?;
            buf.clear();
            for i in 0..self.keys.len() {
                let code: u128 = match self.value[i] {
                    0 => match self.perpetual[i] {
                        1 | -1 => match exact_dtm {
                            Some(dtm) => dtm[i] as u128 + 3,
                            None => {
                                if self.perpetual[i] == 1 {
                                    1
                                } else {
                                    2
                                }
                            }
                        },
                        _ => 0,
                    },
                    _ => match exact_dtm {
                        Some(dtm) => dtm[i] as u128 + 3,
                        None => self.dtm[i] as u128 + 3,
                    },
                };
                write_varint(&mut buf, code);
                if buf.len() >= (1 << 20) {
                    out.write_all(&buf)?;
                    buf.clear();
                }
            }
            out.write_all(&buf)?;
            return out.flush();
        }
        let timing = std::env::var_os("SH33_TIMING").is_some();
        let t_save = std::time::Instant::now();
        // MSD radix sort of indices by key: bucket by 16-bit digits
        // from the top, recursing into buckets. A plain
        // sort_unstable_by_key over tens of millions of u128 keys
        // (random access per comparison) took ~4.6 s for RBSLP,
        // dwarfing the varint encoding itself; a single top-digit
        // bucket pass barely helps because the top bits (turn +
        // hand counts) are skewed.
        fn msd_sort(order: &mut [u32], aux: &mut [u32], keys: &[u128], shift: i32) {
            if order.len() < 8192 || shift < 0 {
                order.sort_unstable_by_key(|&i| keys[i as usize]);
                return;
            }
            let mut counts = vec![0u32; 1 << 16];
            for &i in order.iter() {
                counts[((keys[i as usize] >> shift) & 0xffff) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for &i in order.iter() {
                let b = ((keys[i as usize] >> shift) & 0xffff) as usize;
                aux[cursor[b] as usize] = i;
                cursor[b] += 1;
            }
            order.copy_from_slice(aux);
            for b in 0..(1 << 16) {
                let lo = starts[b] as usize;
                let hi = starts[b + 1] as usize;
                if hi - lo > 1 {
                    let (sub_order, sub_aux) = (
                        &mut order[lo..hi],
                        &mut aux[lo..hi],
                    );
                    msd_sort(sub_order, sub_aux, keys, shift - 16);
                }
            }
        }
        let n = self.keys.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        // Lean solve returns keys already sorted; skip the sort (and
        // its aux array, ~0.8 GB at 203M keys) in that case.
        if self.keys.windows(2).all(|w| w[0] <= w[1]) {
            // order stays identity
        } else {
        let mut aux = vec![0u32; n];
        if n >= 1_000_000 {
            // Bucket by the top digit first, then sort the two halves
            // (split at a bucket boundary) in parallel.
            let mut counts = vec![0u32; 1 << 16];
            for &k in &self.keys {
                counts[(k >> 81) as usize] += 1;
            }
            let mut starts = vec![0u32; (1 << 16) + 1];
            for i in 0..(1 << 16) {
                starts[i + 1] = starts[i] + counts[i];
            }
            let mut cursor = starts[..(1 << 16)].to_vec();
            for (i, &k) in self.keys.iter().enumerate() {
                let b = (k >> 81) as usize;
                aux[cursor[b] as usize] = i as u32;
                cursor[b] += 1;
            }
            order.copy_from_slice(&aux);
            let mid_bucket = (0..(1 << 16))
                .find(|&b| starts[b] as usize >= n / 2)
                .unwrap_or(1 << 16);
            let mid = starts[mid_bucket] as usize;
            let (order_lo, order_hi) = order.split_at_mut(mid);
            let (aux_lo, aux_hi) = aux.split_at_mut(mid);
            let keys = &self.keys;
            let starts_ref = &starts;
            // Each top-digit bucket must be sorted separately (the
            // halves contain whole buckets; sorting a whole half by
            // lower digits would mix them).
            let sort_buckets = |order: &mut [u32],
                                aux: &mut [u32],
                                base: usize,
                                buckets: std::ops::Range<usize>| {
                for b in buckets {
                    let lo = starts_ref[b] as usize - base;
                    let hi = starts_ref[b + 1] as usize - base;
                    if hi - lo > 1 {
                        msd_sort(&mut order[lo..hi], &mut aux[lo..hi], keys, 65);
                    }
                }
            };
            std::thread::scope(|scope| {
                let handle =
                    scope.spawn(move || sort_buckets(order_lo, aux_lo, 0, 0..mid_bucket));
                sort_buckets(order_hi, aux_hi, mid, mid_bucket..(1 << 16));
                handle.join().unwrap();
            });
        } else {
            msd_sort(&mut order, &mut aux, &self.keys, 81);
        }
        drop(aux);
        }
        if timing {
            eprintln!("[timing] save sort: {:.3}s", t_save.elapsed().as_secs_f64());
        }
        // Encode the two streams in parallel halves (key deltas need
        // only the previous key at the split point).
        let mid = order.len() / 2;
        let (order_lo, order_hi) = order.split_at(mid);
        let prev_mid = if mid > 0 {
            self.keys[order_lo[mid - 1] as usize]
        } else {
            0
        };
        let encode = |slice: &[u32], mut prev: u128| -> (Vec<u8>, Vec<u8>) {
            let mut key_stream = Vec::with_capacity(slice.len() * 2);
            let mut code_stream = Vec::with_capacity(slice.len());
            for &i in slice {
                let i = i as usize;
                write_varint(&mut key_stream, self.keys[i] - prev);
                prev = self.keys[i];
                let code: u128 = match self.value[i] {
                    0 => match self.perpetual[i] {
                        1 | -1 => match exact_dtm {
                            Some(dtm) => dtm[i] as u128 + 3,
                            None => {
                                if self.perpetual[i] == 1 {
                                    1
                                } else {
                                    2
                                }
                            }
                        },
                        _ => 0,
                    },
                    // code = dtm + 3 (dtm 0 loss must not collide with
                    // code 2); win dtm is odd, loss dtm even. In v4
                    // this is the exact DTM, which may be smaller
                    // than the mate DTM (continuous-check shortcut).
                    _ => match exact_dtm {
                        Some(dtm) => dtm[i] as u128 + 3,
                        None => self.dtm[i] as u128 + 3,
                    },
                };
                write_varint(&mut code_stream, code);
            }
            (key_stream, code_stream)
        };
        let ((keys_lo, codes_lo), (keys_hi, codes_hi)) = std::thread::scope(|scope| {
            let handle = scope.spawn(|| encode(order_lo, 0));
            let hi = encode(order_hi, prev_mid);
            (handle.join().unwrap(), hi)
        });
        let mut buf = Vec::with_capacity(
            24 + keys_lo.len() + keys_hi.len() + codes_lo.len() + codes_hi.len(),
        );
        buf.extend_from_slice(if exact_dtm.is_some() { b"SH33C004" } else { b"SH33C003" });
        buf.extend_from_slice(&self.material);
        buf.push(0);
        buf.extend_from_slice(&(self.keys.len() as u64).to_le_bytes());
        buf.extend_from_slice(&keys_lo);
        buf.extend_from_slice(&keys_hi);
        buf.extend_from_slice(&codes_lo);
        buf.extend_from_slice(&codes_hi);
        if timing {
            eprintln!("[timing] save encode: {:.3}s", t_save.elapsed().as_secs_f64());
        }
        std::fs::File::create(path)?.write_all(&buf)
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Solution> {
        let buf = std::fs::read(path)?;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad tablebase");
        if buf.len() < 24 || (&buf[..8] != b"SH33C003" && &buf[..8] != b"SH33C004") {
            return Err(bad());
        }
        let is_v4 = &buf[..8] == b"SH33C004";
        let mut material = [0u8; 7];
        material.copy_from_slice(&buf[8..15]);
        // Header invariants the writer guarantees (and the test-side
        // raw parser in tests/oracle_v4.rs already asserts): zero pad,
        // material within the real piece caps. Rejecting here keeps a
        // corrupt/forged file from silently feeding hardest-tb, probe
        // and upgrade-tb with plausible-looking wrong values.
        if buf[15] != 0
            || material
                .iter()
                .zip(MATERIAL_CAPS.iter())
                .any(|(&count, &cap)| count > cap)
        {
            return Err(bad());
        }
        let n = u64::from_le_bytes(buf[16..24].try_into().map_err(|_| bad())?) as usize;
        // Every position needs at least one key-delta byte and one
        // code byte, so a count larger than half the payload is
        // impossible. Checking before allocating keeps a forged
        // header from forcing a huge Vec::with_capacity (abort under
        // panic=abort) instead of a clean InvalidData error.
        if n > (buf.len() - 24) / 2 {
            return Err(bad());
        }
        let mut cursor = 24usize;
        let mut read_varint = |cursor: &mut usize| -> std::io::Result<u128> {
            let mut v: u128 = 0;
            let mut shift = 0u32;
            loop {
                let b = *buf.get(*cursor).ok_or_else(bad)?;
                *cursor += 1;
                // Minimal LEB128 only (the writer never pads): a final
                // zero group after a continuation byte, or bits that
                // would overflow u128 at the last shift, are corrupt.
                // Without this, distinct byte strings alias one value
                // and high bits are silently dropped.
                if shift == 126 && b & 0x7c != 0 {
                    return Err(bad());
                }
                v |= ((b & 0x7f) as u128) << shift;
                if b & 0x80 == 0 {
                    if shift > 0 && b & 0x7f == 0 {
                        return Err(bad());
                    }
                    return Ok(v);
                }
                shift += 7;
                if shift >= 128 {
                    return Err(bad());
                }
            }
        };
        let mut keys = Vec::with_capacity(n);
        let mut prev: u128 = 0;
        for i in 0..n {
            let delta = read_varint(&mut cursor)?;
            // Keys are strictly increasing (sorted, unique) and fit
            // the 97-bit packed layout (board 54 + hands 42 + turn 1).
            if (i > 0 && delta == 0) || delta >= (1u128 << 97) {
                return Err(bad());
            }
            prev = prev.checked_add(delta).ok_or_else(bad)?;
            if prev >= (1u128 << 97) {
                return Err(bad());
            }
            keys.push(prev);
        }
        let mut value = Vec::with_capacity(n);
        let mut dtm = Vec::with_capacity(n);
        let mut perpetual = Vec::with_capacity(n);
        for _ in 0..n {
            let code = read_varint(&mut cursor)?;
            match code {
                0 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(0);
                }
                // Codes 1/2 are the v3 perpetual markers; v4 folds
                // perpetual positions into exact-DTM codes, so their
                // presence in a v4 file is corruption, not a draw.
                1 | 2 if is_v4 => return Err(bad()),
                1 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(1);
                }
                2 => {
                    value.push(0);
                    dtm.push(-1);
                    perpetual.push(-1);
                }
                _ => {
                    let d = code - 3;
                    // DTM is stored as i16; reject instead of the
                    // silent truncation `d as i16` used to perform.
                    if d > i16::MAX as u128 {
                        return Err(bad());
                    }
                    value.push(if d % 2 == 1 { 1 } else { -1 });
                    dtm.push(d as i16);
                    perpetual.push(0);
                }
            }
        }
        if cursor != buf.len() {
            return Err(bad());
        }
        Ok(Solution {
            material,
            keys,
            index: std::sync::OnceLock::new(),
            value,
            dtm,
            perpetual,
            edges: 0,
            canonical: true,
        })
    }

    /// Load only the DTM array from a v4 file, verifying its key
    /// stream against `expected_keys` on the fly. verify-v4 on the
    /// largest signature (RBSNLP, 202.9M positions) cannot hold two
    /// full Solutions (keys alone are 3.25 GB each).
    pub fn load_v4_dtm(
        path: &std::path::Path,
        expected_keys: &[u128],
    ) -> std::io::Result<Vec<i16>> {
        let buf = std::fs::read(path)?;
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "bad v4 tablebase");
        if buf.len() < 24 || &buf[..8] != b"SH33C004" {
            return Err(bad());
        }
        let n = u64::from_le_bytes(buf[16..24].try_into().map_err(|_| bad())?) as usize;
        if n != expected_keys.len() {
            return Err(bad());
        }
        let mut cursor = 24usize;
        let mut read_varint = |cursor: &mut usize| -> std::io::Result<u128> {
            let mut v: u128 = 0;
            let mut shift = 0u32;
            loop {
                let b = *buf.get(*cursor).ok_or_else(bad)?;
                *cursor += 1;
                v |= ((b & 0x7f) as u128) << shift;
                if b & 0x80 == 0 {
                    return Ok(v);
                }
                shift += 7;
                if shift >= 128 {
                    return Err(bad());
                }
            }
        };
        let mut prev: u128 = 0;
        for &expected in expected_keys {
            prev = prev.checked_add(read_varint(&mut cursor)?).ok_or_else(bad)?;
            if prev != expected {
                return Err(bad());
            }
        }
        let mut dtm = Vec::with_capacity(n);
        for _ in 0..n {
            let code = read_varint(&mut cursor)?;
            match code {
                0 => dtm.push(-1),
                1 | 2 => return Err(bad()),
                _ => {
                    let d = code - 3;
                    if d > i16::MAX as u128 {
                        return Err(bad());
                    }
                    dtm.push(d as i16);
                }
            }
        }
        if cursor != buf.len() {
            return Err(bad());
        }
        Ok(dtm)
    }
}

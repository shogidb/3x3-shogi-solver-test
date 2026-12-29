//! `Solution::load` must reject corrupt/forged compact tablebases
//! instead of silently returning plausible-looking wrong values:
//! hardest-tb, probe and upgrade-tb all trust its output, and the
//! 6-piece v4 files feed hardest regeneration and distribution.
//! Every case is handcrafted bytes (no solve), so this suite is
//! instant and pins the exact format invariants the writer
//! guarantees and the raw parser in tests/oracle_v4.rs asserts.

use shogi33_solver::Solution;
use std::path::PathBuf;

fn varint(mut v: u128) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

/// Header + raw key-delta stream + raw code stream, count explicit
/// so forged-count cases can disagree with the payload.
fn tb(magic: &[u8; 8], material: [u8; 7], count: u64, keys: &[u8], codes: &[u8]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(magic);
    buf.extend_from_slice(&material);
    buf.push(0); // pad
    buf.extend_from_slice(&count.to_le_bytes());
    buf.extend_from_slice(keys);
    buf.extend_from_slice(codes);
    buf
}

fn stream(values: &[u128]) -> Vec<u8> {
    values.iter().flat_map(|&v| varint(v)).collect()
}

fn load_bytes(tag: &str, bytes: &[u8]) -> std::io::Result<Solution> {
    let path: PathBuf = std::env::temp_dir().join(format!(
        "sh33-load-{}-{tag}.tb",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let result = Solution::load(&path);
    std::fs::remove_file(&path).ok();
    result
}

const GGGG: [u8; 7] = [0, 0, 4, 0, 0, 0, 0];

#[test]
fn load_accepts_minimal_v3_and_v4() {
    // Keys 5, 9, 100 (deltas 5, 4, 91); codes: draw, perpetual win
    // (v3 only), win in 1 (code 4).
    let keys = stream(&[5, 4, 91]);
    let v3 = tb(b"SH33C003", GGGG, 3, &keys, &stream(&[0, 1, 4]));
    let sol = load_bytes("v3-ok", &v3).unwrap();
    assert_eq!(sol.keys, vec![5, 9, 100]);
    assert_eq!(sol.counts(), (1, 0, 2));
    assert_eq!(sol.perpetual_counts(), (1, 0, 1));
    assert_eq!(sol.max_dtm(), 1);

    // Same keys, v4 codes: draw, loss in 2 (code 5), win in 1.
    let v4 = tb(b"SH33C004", GGGG, 3, &keys, &stream(&[0, 5, 4]));
    let sol = load_bytes("v4-ok", &v4).unwrap();
    assert_eq!(sol.counts(), (1, 1, 1));
    assert_eq!(sol.perpetual_counts(), (0, 0, 1));
    assert_eq!(sol.dtm, vec![-1, 2, 1]);
}

#[test]
fn load_rejects_forged_header() {
    let keys = stream(&[5]);
    let codes = stream(&[0]);
    // Count far beyond payload: must be InvalidData, not a huge
    // allocation attempt (panic=abort would kill the process).
    let forged = tb(b"SH33C004", GGGG, u64::MAX, &keys, &codes);
    assert!(load_bytes("huge-count", &forged).is_err());
    // Count one more than the payload can hold (2 bytes/position).
    let forged = tb(b"SH33C004", GGGG, 2, &keys, &codes);
    assert!(load_bytes("count-plus-one", &forged).is_err());
    // Non-zero pad byte.
    let mut padded = tb(b"SH33C004", GGGG, 1, &keys, &codes);
    padded[15] = 1;
    assert!(load_bytes("pad", &padded).is_err());
    // Material beyond the real caps (R cap 2, P cap 18).
    let over = tb(b"SH33C004", [3, 0, 0, 0, 0, 0, 0], 1, &keys, &codes);
    assert!(load_bytes("cap-r", &over).is_err());
    let over = tb(b"SH33C004", [0, 0, 0, 0, 0, 0, 19], 1, &keys, &codes);
    assert!(load_bytes("cap-p", &over).is_err());
    // Truncated and trailing-byte files (already rejected before;
    // pin them here with the rest).
    let ok = tb(b"SH33C004", GGGG, 1, &keys, &codes);
    assert!(load_bytes("truncated", &ok[..ok.len() - 1]).is_err());
    let mut trailing = ok.clone();
    trailing.push(0);
    assert!(load_bytes("trailing", &trailing).is_err());
}

#[test]
fn load_rejects_bad_key_stream() {
    let codes = stream(&[0, 0]);
    // Zero delta after the first key: duplicate key.
    let dup = tb(b"SH33C004", GGGG, 2, &stream(&[5, 0]), &codes);
    assert!(load_bytes("dup-key", &dup).is_err());
    // Key at/above the 97-bit packed-layout limit.
    let big = tb(b"SH33C004", GGGG, 1, &stream(&[1u128 << 97]), &stream(&[0]));
    assert!(load_bytes("key-97bit", &big).is_err());
    // Cumulative overflow past the limit via two legal deltas.
    let over = tb(
        b"SH33C004",
        GGGG,
        2,
        &stream(&[(1u128 << 97) - 1, 1]),
        &codes,
    );
    assert!(load_bytes("key-overflow", &over).is_err());
    // Non-minimal varint: 5 encoded as 0x85 0x00.
    let padded = tb(b"SH33C004", GGGG, 1, &[0x85, 0x00], &stream(&[0]));
    assert!(load_bytes("nonminimal", &padded).is_err());
    // Varint with bits above u128 (19th group > 3).
    let mut wide = vec![0xffu8; 18];
    wide.push(0x7f);
    let wide = tb(b"SH33C004", GGGG, 1, &wide, &stream(&[0]));
    assert!(load_bytes("varint-overflow", &wide).is_err());
}

#[test]
fn load_rejects_bad_code_stream() {
    let keys = stream(&[5]);
    // v4 must not contain the v3 perpetual markers 1/2.
    for code in [1u128, 2] {
        let v4 = tb(b"SH33C004", GGGG, 1, &keys, &stream(&[code]));
        assert!(load_bytes(&format!("v4-code{code}"), &v4).is_err());
    }
    // DTM beyond i16 must reject, not truncate (code-3 = 32768
    // would wrap to a negative DTM; 65539 would alias DTM 0).
    for dtm in [i16::MAX as u128 + 1, 65_536] {
        let bad = tb(b"SH33C004", GGGG, 1, &keys, &stream(&[dtm + 3]));
        assert!(load_bytes(&format!("dtm-{dtm}"), &bad).is_err());
    }
    // Boundary: DTM exactly i16::MAX (odd, a win) still loads.
    let edge = tb(
        b"SH33C004",
        GGGG,
        1,
        &keys,
        &stream(&[i16::MAX as u128 + 3]),
    );
    let sol = load_bytes("dtm-max", &edge).unwrap();
    assert_eq!(sol.dtm, vec![i16::MAX]);
    assert_eq!(sol.counts(), (1, 0, 0));
}

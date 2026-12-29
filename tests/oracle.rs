//! Oracle tests: established sweep results (results/*.log) as ground
//! truth. Fast (log parsing only); heavy re-solve comparisons belong in
//! #[ignore]d tests run explicitly during optimisation work.

use shogi33_solver::{material_from_str, material_to_str};
use std::collections::HashMap;

struct Row {
    positions: u64,
    win: u64,
    loss: u64,
    draw: u64,
    pwin: u64,
    ploss: u64,
    max_dtm: u64,
}

fn parse_log(size: u8) -> HashMap<String, Row> {
    let path = format!(
        "{}/results/all-{}piece.log",
        env!("CARGO_MANIFEST_DIR"),
        size
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut rows = HashMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 16 || f[0] != "material" {
            continue;
        }
        let get = |name: &str| -> u64 {
            let i = f.iter().position(|&x| x == name).unwrap();
            f[i + 1].parse().unwrap()
        };
        // Later lines win: duplicate lines from past double-runs exist.
        rows.insert(
            f[1].to_string(),
            Row {
                positions: get("positions"),
                win: get("win"),
                loss: get("loss"),
                draw: get("draw"),
                pwin: get("pwin"),
                ploss: get("ploss"),
                max_dtm: get("max_dtm"),
            },
        );
    }
    rows
}

#[test]
fn oracle_signature_counts_and_totals() {
    // (size, signatures, total canonical positions, max mate DTM)
    let expected = [
        (4u8, 196usize, 128_783_909u64, 62u64),
        (5, 402, 2_049_352_625, 94),
        (6, 729, 22_528_366_025, 121),
    ];
    for (size, sigs, total, max_dtm) in expected {
        let rows = parse_log(size);
        assert_eq!(rows.len(), sigs, "{size}-piece signature count");
        assert_eq!(
            rows.values().map(|r| r.positions).sum::<u64>(),
            total,
            "{size}-piece total positions"
        );
        assert_eq!(
            rows.values().map(|r| r.max_dtm).max().unwrap(),
            max_dtm,
            "{size}-piece max mate DTM"
        );
        for (sig, r) in &rows {
            assert_eq!(sig.len(), size as usize, "{sig}");
            assert_eq!(
                r.win + r.loss + r.draw + r.pwin + r.ploss,
                r.positions,
                "{sig} outcome counts must partition positions"
            );
            // Signature strings round-trip through the material codec.
            let m = material_from_str(sig).unwrap();
            assert_eq!(&material_to_str(m), sig);
        }
    }
}

/// Heavy oracle: re-solve a sample signature and compare counts with
/// the log. Run explicitly: cargo test --release -- --ignored
#[test]
#[ignore]
fn oracle_resolve_sample() {
    let rows = parse_log(4);
    let sig = "BGSP";
    let sol = shogi33_solver::solve(material_from_str(sig).unwrap());
    let r = &rows[sig];
    assert_eq!(sol.len() as u64, r.positions);
}

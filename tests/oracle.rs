//! Oracle tests: established sweep results (results/*.log) as ground
//! truth. Fast (log parsing only); heavy re-solve comparisons belong in
//! #[ignore]d tests run explicitly during optimisation work.

use shogi33_solver::{
    is_legal_position, material_from_str, material_to_str, Position, GOTE, SENTE,
};
use std::collections::{HashMap, HashSet};

struct Row {
    positions: u64,
    edges: u64,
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
                edges: get("edges"),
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

#[test]
fn oracle_results_outcome_totals() {
    // (size, edges, win, loss, draw, pwin, ploss) summed over signatures.
    let expected = [
        (
            4u8,
            346_456_213u64,
            54_257_887u64,
            73_774_414u64,
            367_372u64,
            255_347u64,
            128_889u64,
        ),
        (
            5,
            5_252_482_073,
            789_469_566,
            1_253_723_107,
            1_926_852,
            2_801_029,
            1_432_071,
        ),
        (
            6,
            54_873_050_021,
            8_010_677_437,
            14_469_643_885,
            14_325_286,
            22_000_318,
            11_719_099,
        ),
    ];
    for (size, edges, win, loss, draw, pwin, ploss) in expected {
        let rows = parse_log(size);
        let sum = |f: fn(&Row) -> u64| rows.values().map(f).sum::<u64>();
        assert_eq!(sum(|r| r.edges), edges, "{size}-piece total edges");
        assert_eq!(sum(|r| r.win), win, "{size}-piece total win");
        assert_eq!(sum(|r| r.loss), loss, "{size}-piece total loss");
        assert_eq!(sum(|r| r.draw), draw, "{size}-piece total draw");
        assert_eq!(sum(|r| r.pwin), pwin, "{size}-piece total pwin");
        assert_eq!(sum(|r| r.ploss), ploss, "{size}-piece total ploss");
        assert_eq!(
            win + loss + draw + pwin + ploss,
            sum(|r| r.positions),
            "{size}-piece outcomes partition total positions"
        );
    }
}

struct Hardest {
    sig: String,
    max_dtm: u64,
    first_dtm: u64,
    second_dtm: u64,
    first_sfens: Vec<String>,
    second_sfens: Vec<String>,
    v4: bool,
}

/// Minimal docs/hardest.json reader (no serde dependency): the file is
/// machine-generated with a fixed key order, one object per signature
/// under "4"/"5"/"6" arrays.
fn parse_hardest(size: u8) -> Vec<Hardest> {
    let path = format!("{}/docs/hardest.json", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let marker = format!("\"{size}\":[");
    let start = text.find(&marker).unwrap() + marker.len();
    let rest = &text[start..];
    let end = ["\"5\":[", "\"6\":["]
        .iter()
        .filter_map(|m| rest.find(m))
        .min()
        .unwrap_or(rest.len());
    let num_after = |chunk: &str, pat: &str| -> u64 {
        let i = chunk.find(pat).unwrap() + pat.len();
        chunk[i..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse()
            .unwrap()
    };
    let sfens_after = |chunk: &str, pat: &str| -> Vec<String> {
        let i = chunk.find(pat).unwrap() + pat.len();
        let j = chunk[i..].find("\"sfens\":[").unwrap() + i + "\"sfens\":[".len();
        let arr = &chunk[j..chunk[j..].find(']').unwrap() + j];
        arr.split('"')
            .skip(1)
            .step_by(2)
            .map(str::to_string)
            .collect()
    };
    rest[..end]
        .split("{\"sig\":\"")
        .skip(1)
        .map(|chunk| Hardest {
            sig: chunk[..chunk.find('"').unwrap()].to_string(),
            max_dtm: num_after(chunk, "\"max_dtm\":"),
            first_dtm: num_after(chunk, "\"first\":{\"dtm\":"),
            second_dtm: num_after(chunk, "\"second\":{\"dtm\":"),
            first_sfens: sfens_after(chunk, "\"first\":{\"dtm\":"),
            second_sfens: sfens_after(chunk, "\"second\":{\"dtm\":"),
            v4: chunk.contains("\"v4\":true"),
        })
        .collect()
}

#[test]
fn oracle_hardest_consistency() {
    // 4/5-piece are complete v4 exact DTM; 6-piece may still be mate
    // DTM (v4 false) and, at last generation, lacked only RBSNLP (the
    // final signature solved). Both states must satisfy this test.
    for size in [4u8, 5, 6] {
        let rows = parse_log(size);
        let hardest = parse_hardest(size);
        match size {
            4 => assert_eq!(hardest.len(), 196),
            5 => assert_eq!(hardest.len(), 402),
            _ => assert!(
                (728..=729).contains(&hardest.len()),
                "6-piece hardest count {}",
                hardest.len()
            ),
        }
        let sigs: HashSet<&str> = hardest.iter().map(|h| h.sig.as_str()).collect();
        assert_eq!(sigs.len(), hardest.len(), "{size}-piece duplicate sigs");
        for sig in rows.keys() {
            if !sigs.contains(sig.as_str()) {
                assert_eq!(size, 6, "{size}-piece hardest missing {sig}");
                assert_eq!(sig, "RBSNLP", "only RBSNLP may be missing");
            }
        }
        // Ordered by longest sente-to-move win (first DTM) descending.
        assert!(
            hardest.windows(2).all(|w| w[0].first_dtm >= w[1].first_dtm),
            "{size}-piece hardest not sorted by first DTM descending"
        );
        for h in &hardest {
            assert_eq!(h.sig.len(), size as usize, "{}", h.sig);
            assert_eq!(
                &material_to_str(material_from_str(&h.sig).unwrap()),
                &h.sig
            );
            let log = rows.get(&h.sig).unwrap_or_else(|| panic!("{} not in log", h.sig));
            if h.v4 {
                // Exact DTM may extend mate DTM (perpetual lines) or
                // shorten it (continuous-check shortcut wins sooner
                // than mate, 43d85b4); no order vs the mate log max.
                let _ = log;
            } else {
                assert_eq!(size, 6, "{}: only 6-piece may be pre-v4", h.sig);
                assert_eq!(h.max_dtm, log.max_dtm, "{} mate max_dtm", h.sig);
            }
            if size < 6 {
                assert!(h.v4, "{} must be v4 exact", h.sig);
            }
            // Sente-to-move wins end on sente's move: odd plies, and
            // second place is exactly the next odd DTM below first.
            assert_eq!(h.first_dtm % 2, 1, "{} first DTM parity", h.sig);
            assert!(h.first_dtm > h.second_dtm, "{} first > second", h.sig);
            assert_eq!(h.first_dtm, h.second_dtm + 2, "{} DTM gap", h.sig);
            // max_dtm ranges over both sides to move, so it is the
            // sente maximum or one ply above it (gote-to-move loss).
            assert!(
                h.max_dtm == h.first_dtm || h.max_dtm == h.first_dtm + 1,
                "{} max_dtm {} vs first {}",
                h.sig,
                h.max_dtm,
                h.first_dtm
            );
            for (label, sfens) in [("first", &h.first_sfens), ("second", &h.second_sfens)] {
                assert!(!sfens.is_empty(), "{} {label} sfens empty", h.sig);
                let uniq: HashSet<&str> = sfens.iter().map(String::as_str).collect();
                assert_eq!(uniq.len(), sfens.len(), "{} {label} duplicate sfens", h.sig);
                for sfen in sfens {
                    assert!(
                        sfen.contains(" b "),
                        "{} {label} sfen not sente to move: {sfen}",
                        h.sig
                    );
                }
            }
            assert!(
                h.first_sfens.iter().all(|s| !h.second_sfens.contains(s)),
                "{} first/second sfens overlap",
                h.sig
            );
        }
    }
    // Established hardest sente-to-move wins for the completed sizes.
    let h4 = parse_hardest(4);
    assert_eq!((h4[0].sig.as_str(), h4[0].first_dtm), ("BGSP", 67));
    // SSPP exact max shortened 59 -> 55 by continuous-check shortcuts.
    let sspp = h4.iter().find(|h| h.sig == "SSPP").unwrap();
    assert_eq!((sspp.first_dtm, sspp.max_dtm), (55, 55));
    let h5 = parse_hardest(5);
    assert_eq!((h5[0].sig.as_str(), h5[0].first_dtm), ("RRGPP", 101));
}

#[test]
fn oracle_hardest_sfens_are_legal_positions_of_their_signature() {
    // Every hardest-position SFEN published in docs/hardest.json (the
    // links the Pages UI hands to a reader) must itself be a legal,
    // sente-to-move position of exactly its signature, and must
    // round-trip through the SFEN codec unchanged. This catches a
    // generator emitting e.g. a position of the wrong material, a
    // nifu/dead-piece board, or a non-canonical hand spelling, none of
    // which the DTM/count consistency test above can see.
    let mut checked = 0usize;
    for size in [4u8, 5, 6] {
        for h in parse_hardest(size) {
            let material = material_from_str(&h.sig).unwrap();
            for sfen in h.first_sfens.iter().chain(&h.second_sfens) {
                let pos = Position::from_sfen(sfen)
                    .unwrap_or_else(|e| panic!("{} {sfen}: {e}", h.sig));
                assert_eq!(pos.turn, SENTE, "{} {sfen}: not sente to move", h.sig);
                assert_eq!(pos.material(), material, "{} {sfen}: material", h.sig);
                assert!(pos.king_square(SENTE).is_some(), "{} {sfen}: sente king", h.sig);
                assert!(pos.king_square(GOTE).is_some(), "{} {sfen}: gote king", h.sig);
                assert!(is_legal_position(&pos), "{} {sfen}: illegal position", h.sig);
                assert_eq!(&pos.to_sfen(), sfen, "{}: SFEN round-trip", h.sig);
                // Key packing is lossless on every published position.
                assert_eq!(Position::from_key(pos.key()), pos, "{} {sfen}: key", h.sig);
                checked += 1;
            }
        }
    }
    // Guard against the parser silently yielding nothing: at last
    // generation there were 5,502 + 12,255 + 27,302 = 45,059 SFENs.
    // The count may grow (RBSNLP hardest, 6-piece v4 regeneration);
    // it must never collapse.
    assert!(checked >= 44_000, "only {checked} hardest SFENs checked");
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

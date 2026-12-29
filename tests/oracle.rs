//! Oracle tests: established sweep results (results/*.log) as ground
//! truth. Fast (log parsing only); heavy re-solve comparisons belong in
//! #[ignore]d tests run explicitly during optimisation work.

use shogi33_solver::{
    is_legal_position, material_from_str, material_to_str, materials_of_size, Position, GOTE,
    SENTE,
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
    parse_log_with_duplicates(size).0
}

/// Parse a sweep log, returning also the sorted list of signatures
/// that appear on more than one material line. Duplicate lines from
/// past double-runs exist (6-piece: SNNNNL, SSPPPP); they are only
/// tolerated because every numeric field agrees exactly. A duplicate
/// that disagrees would silently replace the oracle row under
/// later-line-wins parsing, so it panics here instead, naming both
/// lines. (The `time` field legitimately differs and is ignored.)
fn parse_log_with_duplicates(size: u8) -> (HashMap<String, Row>, Vec<String>) {
    let path = format!(
        "{}/results/all-{}piece.log",
        env!("CARGO_MANIFEST_DIR"),
        size
    );
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut rows: HashMap<String, Row> = HashMap::new();
    let mut first_line: HashMap<String, String> = HashMap::new();
    let mut duplicates: Vec<String> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 16 || f[0] != "material" {
            continue;
        }
        let get = |name: &str| -> u64 {
            let i = f.iter().position(|&x| x == name).unwrap();
            f[i + 1].parse().unwrap()
        };
        let row = Row {
            positions: get("positions"),
            edges: get("edges"),
            win: get("win"),
            loss: get("loss"),
            draw: get("draw"),
            pwin: get("pwin"),
            ploss: get("ploss"),
            max_dtm: get("max_dtm"),
        };
        if let Some(prev) = rows.get(f[1]) {
            let same = prev.positions == row.positions
                && prev.edges == row.edges
                && prev.win == row.win
                && prev.loss == row.loss
                && prev.draw == row.draw
                && prev.pwin == row.pwin
                && prev.ploss == row.ploss
                && prev.max_dtm == row.max_dtm;
            assert!(
                same,
                "{size}-piece log: duplicate rows for {} disagree:\n  {}\n  {line}",
                f[1],
                first_line[f[1]]
            );
            if !duplicates.iter().any(|d| d == f[1]) {
                duplicates.push(f[1].to_string());
            }
        } else {
            first_line.insert(f[1].to_string(), line.to_string());
            rows.insert(f[1].to_string(), row);
        }
    }
    duplicates.sort();
    (rows, duplicates)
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

#[test]
fn oracle_log_duplicates_and_golden_hash() {
    // Pin the known duplicate set so a new double-run line is a
    // deliberate decision, not silent oracle drift. Duplicates must
    // already agree numerically (parse_log_with_duplicates panics
    // otherwise); here only their identity is pinned.
    for (size, want_dups) in [
        (4u8, Vec::<&str>::new()),
        (5, Vec::new()),
        (6, vec!["SNNNNL", "SSPPPP"]),
    ] {
        let (_, dups) = parse_log_with_duplicates(size);
        assert_eq!(dups, want_dups, "{size}-piece duplicate log rows");
    }
    // Golden FNV-1a hash over sorted per-signature rows. The totals
    // tests pin column sums; this pins the per-signature
    // distribution against compensating edits (two rows swapped or
    // edited in offsetting ways) that sums cannot see. Hand-rolled
    // FNV-1a (not DefaultHasher) so the pinned values are stable
    // across Rust versions. Cross-checked against the totals in
    // oracle_signature_counts_and_totals /
    // oracle_results_outcome_totals before pinning.
    for (size, want) in [
        (4u8, 0xcf53_07e6_ac50_e28fu64),
        (5, 0xaafc_9c46_5dd4_dcaa),
        (6, 0x1f6f_d92e_c6ef_c086),
    ] {
        let rows = parse_log(size);
        let mut sigs: Vec<&String> = rows.keys().collect();
        sigs.sort();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for sig in sigs {
            let r = &rows[sig];
            let line = format!(
                "{sig} {} {} {} {} {} {} {} {}\n",
                r.positions, r.edges, r.win, r.loss, r.draw, r.pwin, r.ploss, r.max_dtm
            );
            for b in line.bytes() {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        assert_eq!(hash, want, "{size}-piece log golden hash");
    }
}

#[test]
fn oracle_memory_log_signature_sets() {
    // The peak-RSS logs must cover exactly the solve-log signatures.
    // Known gap: 6-piece memory log lacks only RBSNLP (the final
    // signature solved, after the memory sweep); pinning it here
    // makes the gap explicit and closes loudly when filled. The
    // same duplicate pair as the solve log appears (peak values may
    // differ slightly between double-runs, so only identity is
    // pinned, not the values).
    for size in [4u8, 5, 6] {
        let path = format!(
            "{}/results/all-{}piece-memory.log",
            env!("CARGO_MANIFEST_DIR"),
            size
        );
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut seen: Vec<String> = Vec::new();
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            // One 6-piece row (RBGSLP) uses the variant spelling
            // "peak_rss 5665.1MB" instead of "peak_rss_mb 5665.1".
            if f.len() >= 4 && f[0] == "material" && (f[2] == "peak_rss_mb" || f[2] == "peak_rss")
            {
                // Peak RSS must be a positive number, not a placeholder.
                let peak: f64 = f[3]
                    .trim_end_matches("MB")
                    .parse()
                    .unwrap_or_else(|_| panic!("{line}"));
                assert!(peak > 0.0, "{line}");
                seen.push(f[1].to_string());
            }
        }
        let unique: HashSet<&str> = seen.iter().map(String::as_str).collect();
        let mut dups: Vec<&str> = unique
            .iter()
            .copied()
            .filter(|s| seen.iter().filter(|x| x.as_str() == *s).count() > 1)
            .collect();
        dups.sort_unstable();
        if size == 6 {
            assert_eq!(dups, ["SNNNNL", "SSPPPP"], "6-piece memory-log duplicates");
        } else {
            assert!(dups.is_empty(), "{size}-piece memory-log duplicates {dups:?}");
        }
        let solve_sigs: HashSet<String> = parse_log(size).into_keys().collect();
        let missing: Vec<&str> = solve_sigs
            .iter()
            .map(String::as_str)
            .filter(|s| !unique.contains(s))
            .collect();
        let extra: Vec<&str> = unique
            .iter()
            .copied()
            .filter(|s| !solve_sigs.contains(*s))
            .collect();
        assert!(extra.is_empty(), "{size}-piece memory log extras {extra:?}");
        if size == 6 {
            assert_eq!(missing, ["RBSNLP"], "6-piece memory log missing set");
        } else {
            assert!(missing.is_empty(), "{size}-piece memory log missing {missing:?}");
        }
    }
}

#[test]
fn ui_signature_lists_match_material_enumeration() {
    // docs/app.js hand-maintains SIG4/SIG5 (the signatures the Pages
    // UI will fetch tablebases for). They must be exactly the
    // caps-aware material enumeration, sorted and duplicate-free:
    // a typo would make a solved signature unreachable in the UI
    // (or fetch a nonexistent tablebase) with no other test
    // noticing. AVAILABLE is pinned to SIG4+SIG5 as a tripwire:
    // when 6-piece distribution lands and SIG6 is added, this test
    // must be extended in the same commit.
    let path = format!("{}/docs/app.js", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let list_after = |name: &str| -> Vec<String> {
        let marker = format!("const {name} = \"");
        let start = text
            .find(&marker)
            .unwrap_or_else(|| panic!("docs/app.js: {name} list not found"))
            + marker.len();
        let end = text[start..].find('"').unwrap() + start;
        text[start..end].split_whitespace().map(str::to_string).collect()
    };
    for (name, size) in [("SIG4", 4u8), ("SIG5", 5)] {
        let ui = list_after(name);
        let mut expected: Vec<String> = materials_of_size(size, u8::MAX)
            .iter()
            .map(|&m| material_to_str(m))
            .collect();
        expected.sort();
        assert_eq!(ui.len(), expected.len(), "{name} length");
        let unique: HashSet<&str> = ui.iter().map(String::as_str).collect();
        assert_eq!(unique.len(), ui.len(), "{name} has duplicates");
        assert!(
            ui.windows(2).all(|w| w[0] < w[1]),
            "{name} not strictly sorted"
        );
        assert_eq!(ui, expected, "{name} vs materials_of_size({size})");
        // Every UI signature is also in the established sweep log.
        let rows = parse_log(size);
        for sig in &ui {
            assert!(rows.contains_key(sig), "{name} {sig} not in {size}-piece log");
        }
    }
    // SIG6 is the converted subset of the 6-piece enumeration (the
    // deferred signatures are not yet distributed); SHARD6 must give
    // one shard digit 1-7 per SIG6 entry.
    let ui6 = list_after("SIG6");
    let mut all6: Vec<String> = materials_of_size(6, u8::MAX)
        .iter()
        .map(|&m| material_to_str(m))
        .collect();
    all6.sort();
    let deferred = ["RBSNLP", "RRGGNN", "RRGLLP", "RRGLPP"];
    let expected6: Vec<String> = all6
        .iter()
        .filter(|s| !deferred.contains(&s.as_str()))
        .cloned()
        .collect();
    assert_eq!(ui6, expected6, "SIG6 vs materials_of_size(6) minus deferred");
    let shard6 = list_after("SHARD6");
    assert_eq!(shard6.len(), 1, "SHARD6 is a single digit string");
    assert_eq!(shard6[0].len(), ui6.len(), "SHARD6 length vs SIG6");
    assert!(
        shard6[0].chars().all(|c| ('1'..='7').contains(&c)),
        "SHARD6 digits must be 1-7"
    );
    assert!(
        text.contains("const AVAILABLE = new Set([...SIG4, ...SIG5, ...SIG6]);"),
        "docs/app.js AVAILABLE changed: extend this test in the same commit"
    );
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

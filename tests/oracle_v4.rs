//! Formal oracle tests for the v4 tablebase format, material-cap
//! enumeration, and repetition adjudication.
//!
//! Ground truth is independent of the code under test where possible:
//! established sweep counts in `results/all-4piece.log`, the v4 exact
//! DTM in `docs/hardest.json`, and the in-repo v3 tablebase
//! `docs/tb/SSSP.tb`. Everything here is fast: the only re-solve is
//! GGGG (10,584 canonical positions, the smallest 4-piece signature,
//! chosen because it has perpetual wins/losses and genuine draws).

use shogi33_solver::{
    adjudicate_repetition, all_materials, material_from_str, material_to_str, materials_of_size,
    perpetual_dtm, solve, Outcome, Position, Repetition, Solution, GOTE, MATERIAL_CAPS, SENTE,
};
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// Material enumeration under the real shogi caps (R2 B2 G4 S4 N4 L4 P18).
// ---------------------------------------------------------------------------

#[test]
fn materials_enumeration_counts_and_caps() {
    // Signature counts by non-king piece count, caps-aware. 4/5/6 are
    // the established sweep scopes (196/402/729).
    let expected = [(0u8, 1usize), (1, 7), (2, 28), (3, 82), (4, 196), (5, 402), (6, 729)];
    for (size, count) in expected {
        let materials = materials_of_size(size, u8::MAX);
        assert_eq!(materials.len(), count, "{size}-piece signature count");
        let uniq: HashSet<[u8; 7]> = materials.iter().copied().collect();
        assert_eq!(uniq.len(), materials.len(), "{size}-piece duplicate signatures");
        for m in &materials {
            assert_eq!(
                m.iter().map(|&n| n as u32).sum::<u32>(),
                size as u32,
                "{m:?} does not sum to {size}"
            );
            for kind in 0..7 {
                assert!(
                    m[kind] <= MATERIAL_CAPS[kind],
                    "{m:?} exceeds cap for kind index {kind}"
                );
            }
            // Every enumerated signature round-trips through the codec
            // and its string form has one letter per non-king piece.
            let s = material_to_str(*m);
            assert_eq!(s.len(), size as usize, "{s}");
            assert_eq!(material_from_str(&s).unwrap(), *m, "{s}");
        }
    }
    // all_materials is exactly the 4-piece scope.
    assert_eq!(all_materials(), materials_of_size(4, u8::MAX));
    assert_eq!(all_materials().len(), 196);

    // The per-kind limit binds independently of the caps: at most one
    // of each kind means choosing kinds, at most two is stricter than
    // the caps only for G/S/N/L/P.
    assert_eq!(materials_of_size(4, 1).len(), 35); // C(7, 4)
    assert_eq!(materials_of_size(6, 1).len(), 7); // C(7, 6)
    assert_eq!(materials_of_size(4, 2).len(), 161);
    assert_eq!(materials_of_size(6, 2).len(), 357);
    for m in materials_of_size(6, 2) {
        assert!(m.iter().all(|&n| n <= 2), "{m:?} violates max_per_kind=2");
    }
    // A limit above every cap changes nothing.
    assert_eq!(materials_of_size(6, 18), materials_of_size(6, u8::MAX));
}

#[test]
fn material_codec_caps_boundaries() {
    // At the cap is legal, one over is not, for every kind. PPP
    // exists in a real shogi set; RRR does not.
    for (at_cap, over_cap) in [
        ("RR", "RRR"),
        ("BB", "BBB"),
        ("GGGG", "GGGGG"),
        ("SSSS", "SSSSS"),
        ("NNNN", "NNNNN"),
        ("LLLL", "LLLLL"),
        ("PPPPPPPPPPPPPPPPPP", "PPPPPPPPPPPPPPPPPPP"), // 18 / 19 pawns
    ] {
        assert!(material_from_str(at_cap).is_ok(), "{at_cap} at cap");
        assert!(material_from_str(over_cap).is_err(), "{over_cap} over cap");
    }
    assert!(material_from_str("PPP").is_ok());
    // Kings are not part of a material signature, unknown letters are
    // rejected, and the empty signature is the kings-only material.
    assert!(material_from_str("K").is_err());
    assert!(material_from_str("GGK").is_err());
    assert!(material_from_str("X").is_err());
    assert_eq!(material_from_str("").unwrap(), [0; 7]);
    assert_eq!(material_to_str([0; 7]), "");
    // String form is canonical kind order regardless of input order.
    assert_eq!(material_to_str(material_from_str("PSGRB").unwrap()), "RBGSP");
}

// ---------------------------------------------------------------------------
// Repetition adjudication (sennichite / continuous check).
//
// Project rule: a move completing a fourfold repetition in which one
// player's moves in the cycle were all checks loses for that player
// (the completing repetition is illegal for the checking side, not a
// draw). Histories are (position key, mover, gave check) per ply,
// ending with a sentinel entry for the final position.
// ---------------------------------------------------------------------------

/// Build a history from 4-ply cycles A B C D (movers S G S G) with the
/// given per-cycle check flags (sente, gote, sente, gote), plus a
/// sentinel repeating A. `cycles.len() == 3` makes A occur four times.
fn cyclic_history(cycles: &[(bool, bool, bool, bool)]) -> Vec<(u128, u8, bool)> {
    let mut history = Vec::new();
    for &(s1, g1, s2, g2) in cycles {
        history.push((10u128, SENTE, s1));
        history.push((11u128, GOTE, g1));
        history.push((12u128, SENTE, s2));
        history.push((13u128, GOTE, g2));
    }
    history.push((10u128, SENTE, false)); // sentinel: final position
    history
}

#[test]
fn repetition_below_fourfold_is_none() {
    assert_eq!(adjudicate_repetition(&[]), Repetition::None);
    assert_eq!(
        adjudicate_repetition(&[(10, SENTE, true)]),
        Repetition::None
    );
    // Three occurrences, sente checking every move: still no ruling.
    let three = cyclic_history(&[(true, false, true, false); 2]);
    assert_eq!(adjudicate_repetition(&three), Repetition::None);
    // Four occurrences of some earlier position do not matter when the
    // final position itself has not repeated fourfold: callers must
    // adjudicate after every ply, not only at the end of the game.
    let mut moved_on = cyclic_history(&[(true, false, true, false); 3]);
    moved_on.push((99, GOTE, false));
    assert_eq!(adjudicate_repetition(&moved_on), Repetition::None);
}

#[test]
fn repetition_continuous_check_loss_both_colours() {
    // Sente checks on every sente move in the cycle, gote never does:
    // sente loses by continuous check, it is not a draw.
    let sente_checks = cyclic_history(&[(true, false, true, false); 3]);
    assert_eq!(
        adjudicate_repetition(&sente_checks),
        Repetition::ContinuousCheckLoss(SENTE)
    );
    // Symmetrically for gote, provided sente is not also always
    // checking (mutual continuous check is assumed not to occur).
    let gote_checks = cyclic_history(&[(false, true, true, true); 3]);
    assert_eq!(
        adjudicate_repetition(&gote_checks),
        Repetition::ContinuousCheckLoss(GOTE)
    );
    // The sentinel entry's mover/check flag describe a move that has
    // not been played yet and must not affect the ruling.
    let mut sentinel_varied = sente_checks.clone();
    *sentinel_varied.last_mut().unwrap() = (10, GOTE, true);
    assert_eq!(
        adjudicate_repetition(&sentinel_varied),
        Repetition::ContinuousCheckLoss(SENTE)
    );
    // Moves before the first occurrence in the cycle are irrelevant:
    // a sente non-check (and a gote check) in the prefix neither
    // acquits sente nor convicts gote.
    let mut prefixed = vec![(99u128, SENTE, false), (98u128, GOTE, true)];
    prefixed.extend_from_slice(&sente_checks);
    assert_eq!(
        adjudicate_repetition(&prefixed),
        Repetition::ContinuousCheckLoss(SENTE)
    );
}

#[test]
fn repetition_single_non_check_breaks_continuous_check() {
    // One sente non-check anywhere in the cycle (here: the last
    // cycle only) makes it an ordinary sennichite draw.
    let mut cycles = [(true, false, true, false); 3];
    cycles[2].2 = false;
    assert_eq!(
        adjudicate_repetition(&cyclic_history(&cycles)),
        Repetition::Draw
    );
    // Likewise one gote non-check when gote otherwise always checks.
    let mut cycles = [(false, true, false, true); 3];
    cycles[0].1 = false;
    assert_eq!(
        adjudicate_repetition(&cyclic_history(&cycles)),
        Repetition::Draw
    );
    // Nobody checks at all, and both sides check only sometimes:
    // plain draws.
    assert_eq!(
        adjudicate_repetition(&cyclic_history(&[(false, false, false, false); 3])),
        Repetition::Draw
    );
    assert_eq!(
        adjudicate_repetition(&cyclic_history(&[(true, true, false, false); 3])),
        Repetition::Draw
    );
}

#[test]
fn repetition_window_is_last_four_occurrences() {
    // Five occurrences of A: the cycle is between the second and the
    // fifth occurrence, so the first cycle's flags are outside it.
    // Sente always checking only in that first cycle is a draw...
    let early_checks = cyclic_history(&[
        (true, false, true, false),
        (true, false, false, false),
        (true, false, true, false),
        (true, false, true, false),
    ]);
    assert_eq!(adjudicate_repetition(&early_checks), Repetition::Draw);
    // ...and a sente non-check only in that first cycle does not
    // acquit sente when every later sente move checks.
    let late_checks = cyclic_history(&[
        (false, false, false, false),
        (true, false, true, false),
        (true, false, true, false),
        (true, false, true, false),
    ]);
    assert_eq!(
        adjudicate_repetition(&late_checks),
        Repetition::ContinuousCheckLoss(SENTE)
    );
}

// ---------------------------------------------------------------------------
// Compact tablebase format parsing (raw bytes, independent of
// Solution::load): header, delta-encoded sorted keys, outcome codes.
//   v3 (SH33C003): code 0 = draw, 1 = perpetual win, 2 = perpetual
//                  loss, >= 3: DTM = code - 3 (odd win, even loss)
//   v4 (SH33C004): codes 1 and 2 unused; perpetual positions carry
//                  their exact DTM as code = DTM + 3 like mate lines
// ---------------------------------------------------------------------------

struct ParsedTb {
    material: [u8; 7],
    keys: Vec<u128>,
    codes: Vec<u128>,
}

fn parse_compact(bytes: &[u8], expected_magic: &[u8; 8]) -> ParsedTb {
    assert!(bytes.len() >= 24, "tablebase shorter than header");
    assert_eq!(&bytes[..8], expected_magic, "magic");
    let mut material = [0u8; 7];
    material.copy_from_slice(&bytes[8..15]);
    assert_eq!(bytes[15], 0, "header pad byte");
    let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;

    let mut cursor = 24usize;
    let read_varint = |cursor: &mut usize| -> u128 {
        let (mut value, mut shift, mut nbytes) = (0u128, 0u32, 0usize);
        loop {
            let b = *bytes.get(*cursor).expect("varint past end of file");
            *cursor += 1;
            nbytes += 1;
            value |= ((b & 0x7f) as u128) << shift;
            if b & 0x80 == 0 {
                // Minimal LEB128: the most significant group of a
                // multi-byte varint must be non-zero.
                assert!(nbytes == 1 || b & 0x7f != 0, "non-minimal varint");
                return value;
            }
            shift += 7;
            assert!(shift < 128, "varint too long");
        }
    };

    let mut keys = Vec::with_capacity(count);
    let mut prev = 0u128;
    for i in 0..count {
        let delta = read_varint(&mut cursor);
        if i > 0 {
            assert!(delta > 0, "key delta {i} not positive: keys not strictly increasing");
        }
        prev += delta;
        keys.push(prev);
    }
    assert!(keys.windows(2).all(|w| w[0] < w[1]), "keys strictly increasing");
    let codes: Vec<u128> = (0..count).map(|_| read_varint(&mut cursor)).collect();
    assert_eq!(cursor, bytes.len(), "trailing bytes after code stream");
    ParsedTb { material, keys, codes }
}

/// (draws, code-1 count, code-2 count, odd-DTM wins, even-DTM losses,
/// max DTM) over an outcome-code stream.
fn code_stats(codes: &[u128]) -> (usize, usize, usize, usize, usize, u128) {
    let (mut draw, mut c1, mut c2, mut win, mut loss, mut max_dtm) = (0, 0, 0, 0, 0, 0u128);
    for &code in codes {
        match code {
            0 => draw += 1,
            1 => c1 += 1,
            2 => c2 += 1,
            _ => {
                let dtm = code - 3;
                max_dtm = max_dtm.max(dtm);
                if dtm % 2 == 1 {
                    win += 1;
                } else {
                    loss += 1;
                }
            }
        }
    }
    (draw, c1, c2, win, loss, max_dtm)
}

#[test]
fn v4_gggg_format_invariants_and_oracle_counts() {
    // Established GGGG row of results/all-4piece.log:
    // positions 10584, win 4393, loss 6099, draw 17, pwin 51,
    // ploss 24, mate max_dtm 27. docs/hardest.json (v4) gives exact
    // max DTM 35, hardest sente-to-move win 35, second place 33.
    let material = material_from_str("GGGG").unwrap();
    let sol = solve(material);
    assert_eq!(sol.len(), 10_584);
    assert_eq!(sol.counts(), (4_393, 6_099, 17 + 51 + 24));
    assert_eq!(sol.perpetual_counts(), (51, 24, 17));
    assert_eq!(sol.max_dtm(), 27);
    // Mate DTM parity in the solution itself: wins odd, losses even.
    for i in 0..sol.len() {
        match sol.value[i] {
            1 => assert_eq!(sol.dtm[i] % 2, 1, "win DTM parity at {i}"),
            -1 => assert_eq!(sol.dtm[i] % 2, 0, "loss DTM parity at {i}"),
            _ => assert_eq!(sol.dtm[i], -1, "graph-draw DTM at {i}"),
        }
    }

    // Exact perpetual DTM: present exactly on perpetual positions,
    // parity matching the winner (win odd, loss even), -1 elsewhere.
    let pdtm = perpetual_dtm(&sol);
    assert_eq!(pdtm.len(), sol.len());
    for i in 0..sol.len() {
        match sol.perpetual[i] {
            1 => {
                assert!(pdtm[i] >= 1 && pdtm[i] % 2 == 1, "pwin DTM {} at {i}", pdtm[i])
            }
            -1 => {
                assert!(pdtm[i] >= 0 && pdtm[i] % 2 == 0, "ploss DTM {} at {i}", pdtm[i])
            }
            _ => assert_eq!(pdtm[i], -1, "non-perpetual DTM at {i}"),
        }
    }

    let path = std::env::temp_dir().join(format!(
        "shogi33-oracle-v4-{}-gggg.tb",
        std::process::id()
    ));
    sol.save_compact_v4(&path, &pdtm).unwrap();
    let bytes = std::fs::read(&path).unwrap();

    let tb = parse_compact(&bytes, b"SH33C004");
    assert_eq!(tb.material, material);
    assert_eq!(tb.keys.len(), 10_584, "header count vs log positions");
    assert_eq!(tb.codes.len(), tb.keys.len());
    // v4 invariants: codes 1/2 (the v3 perpetual markers) are absent,
    // perpetual positions fold into the ordinary win/loss counts, and
    // only genuine draws keep code 0.
    let (draw, c1, c2, win, loss, max_dtm) = code_stats(&tb.codes);
    assert_eq!((c1, c2), (0, 0), "v4 must not contain codes 1/2");
    assert_eq!(draw, 17, "v4 genuine draws");
    assert_eq!(win, 4_393 + 51, "v4 wins = mate wins + perpetual wins");
    assert_eq!(loss, 6_099 + 24, "v4 losses = mate losses + perpetual losses");
    assert_eq!(draw + win + loss, 10_584);
    assert_eq!(max_dtm, 35, "v4 exact max DTM (hardest.json), extends mate 27");

    // The library loader reads the same file back consistently:
    // no perpetual markers survive, DTM parity holds throughout, and
    // the hardest positions from hardest.json look up exactly.
    let loaded = Solution::load(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(loaded.material, material);
    assert_eq!(loaded.len(), 10_584);
    assert_eq!(loaded.counts(), (4_393 + 51, 6_099 + 24, 17));
    assert_eq!(loaded.perpetual_counts(), (0, 0, 17));
    assert_eq!(loaded.max_dtm(), 35);
    assert!(loaded.keys.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(loaded.keys, tb.keys);
    for i in 0..loaded.len() {
        match loaded.value[i] {
            1 => assert_eq!(loaded.dtm[i] % 2, 1, "loaded win DTM parity at {i}"),
            -1 => assert_eq!(loaded.dtm[i] % 2, 0, "loaded loss DTM parity at {i}"),
            _ => assert_eq!(loaded.dtm[i], -1, "loaded draw DTM at {i}"),
        }
    }
    let hardest = Position::from_sfen("gK1/gG1/k2 b G").unwrap();
    assert_eq!(loaded.lookup(&hardest), Some(Outcome::Win(35)));
    let second = Position::from_sfen("ggK/1G1/k2 b G").unwrap();
    assert_eq!(loaded.lookup(&second), Some(Outcome::Win(33)));
}

#[test]
fn v3_sssp_in_repo_tablebase_matches_log() {
    // docs/tb/SSSP.tb is a v3 file: unlike v4 it still carries codes
    // 1/2 for perpetual win/loss. Its header count and code census
    // must match the established SSSP row of results/all-4piece.log:
    // positions 405222, win 189233, loss 214389, draw 965, pwin 399,
    // ploss 236, max_dtm 62.
    let path = format!("{}/docs/tb/SSSP.tb", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let tb = parse_compact(&bytes, b"SH33C003");
    assert_eq!(tb.material, material_from_str("SSSP").unwrap());
    assert_eq!(tb.keys.len(), 405_222, "header count vs log positions");
    let (draw, c1, c2, win, loss, max_dtm) = code_stats(&tb.codes);
    assert_eq!(draw, 965, "v3 genuine draws");
    assert_eq!(c1, 399, "v3 perpetual wins (code 1)");
    assert_eq!(c2, 236, "v3 perpetual losses (code 2)");
    assert_eq!(win, 189_233, "v3 mate wins (odd DTM)");
    assert_eq!(loss, 214_389, "v3 mate losses (even DTM)");
    assert_eq!(draw + c1 + c2 + win + loss, 405_222);
    assert_eq!(max_dtm, 62, "v3 mate max DTM vs log");
}

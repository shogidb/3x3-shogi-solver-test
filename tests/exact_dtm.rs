use shogi33_solver::*;

// Exact fresh-position DTM semantics.
//
// A mate win's stored DTM is the distance to mate under mate-only
// play. If the same position also has a move to a perpetual-loss
// successor whose exact DTM is smaller than mate-DTM - 1, the true
// fresh value (plies to the end under the illegal continuous-check
// repetition rule, attacker minimising, defender maximising) is
// smaller: the attacker wins by continuous check sooner than by
// mate. The stored mate DTM is then only an upper bound.
//
// The exact DTM D must therefore satisfy, for mate positions:
//   win:  D(p) = 1 + min { D(q) : q successor, q losing for STM }
//         where losing successors include perpetual losses;
//   loss: D(p) = 1 + max { D(q) : q successor }
//         (all successors are mate wins; their exact DTMs may
//         themselves be shortened by perpetual successors).
// This recurrence is exact for mate positions because the history
// accumulated before leaving the mate region consists of
// mate-classified positions, disjoint from the residual region in
// which repetition can occur, and D strictly decreases along
// optimal mate-region play, so no repetition can intervene.
// Perpetual positions keep their history-game DTM (for which the
// fresh recurrence need not hold: history shortening).
#[test]
fn exact_dtm_mate_recurrence_and_bounds() {
    let mut total_shortened = 0usize;
    for name in ["GGGG", "SSPP", "BGSP", "RRGN"] {
        let sol = solve(material_from_str(name).unwrap());
        let pdtm = perpetual_dtm(&sol);
        let exact = exact_dtm(&sol, &pdtm);
        assert_eq!(exact.len(), sol.len(), "{name}");
        let index: std::collections::HashMap<u128, usize> =
            sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let mut shortened = 0usize;
        for i in 0..sol.len() {
            let pos = Position::from_key(sol.keys[i]);
            let succ: Vec<(i8, i8, i16)> = legal_moves(&pos)
                .iter()
                .map(|&mv| {
                    let next = apply(&pos, mv);
                    let idx = index[&canonical_key(&next)];
                    (sol.value[idx], sol.perpetual[idx], exact[idx])
                })
                .collect();
            match sol.value[i] {
                1 => {
                    assert!(exact[i] >= 1 && exact[i] % 2 == 1, "{name} win parity");
                    assert!(exact[i] <= sol.dtm[i], "{name} win exact <= mate");
                    let best = succ
                        .iter()
                        .filter(|&&(v, p, _)| v == -1 || (v == 0 && p == -1))
                        .map(|&(_, _, d)| d)
                        .min()
                        .expect("win has losing successor");
                    assert_eq!(exact[i], best + 1, "{name} win recurrence at {}", pos.to_sfen());
                    if exact[i] < sol.dtm[i] {
                        shortened += 1;
                    }
                }
                -1 => {
                    assert!(exact[i] >= 0 && exact[i] % 2 == 0, "{name} loss parity");
                    assert!(exact[i] <= sol.dtm[i], "{name} loss exact <= mate");
                    if sol.dtm[i] == 0 {
                        assert_eq!(exact[i], 0, "{name} terminal loss");
                    } else {
                        let worst = succ.iter().map(|&(_, _, d)| d).max().unwrap();
                        assert_eq!(exact[i], worst + 1, "{name} loss recurrence at {}", pos.to_sfen());
                    }
                    if exact[i] < sol.dtm[i] {
                        shortened += 1;
                    }
                }
                _ => {
                    if sol.perpetual[i] != 0 {
                        assert_eq!(exact[i], pdtm[i], "{name} perpetual DTM kept");
                    } else {
                        assert_eq!(exact[i], -1, "{name} genuine draw");
                    }
                }
            }
        }
        eprintln!("{name}: shortened mate positions {shortened}");
        total_shortened += shortened;
    }
    // The phenomenon is real in at least one of these signatures
    // (29,032 seed mate wins over all 4- and 5-piece tablebases).
    assert!(total_shortened > 0, "expected some shortened mate DTMs");
}

/// Canonical predecessors from unmove generation must equal
/// canonical predecessors from forward move generation (the
/// independent direction). Sparse exact-DTM propagation rests on
/// unmove generation, so a missing unmove kind silently corrupts
/// converted DTMs. `stride` > 1 checks a deterministic sample of
/// target positions (every stride-th canonical index).
fn assert_predecessors_match_forward(sig: &str, want_positions: usize, stride: usize) {
    let sol = solve(material_from_str(sig).unwrap());
    assert_eq!(sol.len(), want_positions, "{sig} positions vs log");
    let index: std::collections::HashMap<u128, usize> =
        sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    // Forward edges as sorted (target, source) pairs: one flat
    // allocation instead of a HashSet per position.
    let mut forward: Vec<(u32, u32)> = Vec::with_capacity(sol.edges);
    for (pi, &k) in sol.keys.iter().enumerate() {
        let pos = Position::from_key(k);
        for mv in legal_moves(&pos) {
            let qi = index[&canonical_key(&apply(&pos, mv))];
            forward.push((qi as u32, pi as u32));
        }
    }
    forward.sort_unstable();
    forward.dedup();
    let mut checked = 0usize;
    for qi in (0..sol.len()).step_by(stride) {
        let q = Position::from_key(sol.keys[qi]);
        let mut unmove: Vec<u32> = predecessors(&q)
            .iter()
            .filter_map(|p| index.get(&canonical_key(p)).copied())
            .map(|pi| pi as u32)
            .collect();
        unmove.sort_unstable();
        unmove.dedup();
        let lo = forward.partition_point(|&(t, _)| (t as usize) < qi);
        let hi = forward.partition_point(|&(t, _)| (t as usize) <= qi);
        let want: Vec<u32> = forward[lo..hi].iter().map(|&(_, s)| s).collect();
        assert_eq!(unmove, want, "{sig} predecessors of {}", q.to_sfen());
        checked += 1;
    }
    assert!(checked > 0, "{sig} checked no targets");
}

#[test]
fn predecessors_match_forward_generation_gggg() {
    // Gold only: no sliding pieces, no promotion, no N/L/P drops.
    assert_predecessors_match_forward("GGGG", 10_584, 1);
}

#[test]
fn predecessors_match_forward_generation_rbgg_nnlp() {
    // RBGG adds rook/bishop sliding unmoves (343,290 positions);
    // NNLP adds knight/lance/pawn drops and promotion unmoves
    // (508,834 positions). No 4-piece signature has R+B+N+L+P, so
    // these two cover every unmove kind between them. Position
    // counts are the results/all-4piece.log rows.
    assert_predecessors_match_forward("RBGG", 343_290, 1);
    assert_predecessors_match_forward("NNLP", 508_834, 1);
}

#[test]
fn exact_dtm_all_joint_fixed_point_and_v4_round_trip_sspp() {
    // Perpetual DTMs are computed with mate terminals; exact mate
    // DTMs depend on perpetual DTMs, and perpetual DTMs in turn
    // shorten when the history search can exit through a mate
    // position whose exact DTM beats its mate DTM. exact_dtm_all
    // iterates the mutual dependence to a fixed point. On SSPP
    // this shortens a further 92 perpetual positions beyond the
    // first round (validated against an independent brute-force
    // history game below), and the v4 file stores the shortened
    // values, not the mate DTMs.
    let sol = solve(material_from_str("SSPP").unwrap());
    let pdtm = perpetual_dtm(&sol);
    let one_round = exact_dtm(&sol, &pdtm);
    let all = exact_dtm_all(&sol);
    let diffs: Vec<(usize, i16, i16)> = (0..sol.len())
        .filter(|&i| all[i] != one_round[i])
        .map(|i| (i, one_round[i], all[i]))
        .collect();
    assert_eq!(diffs.len(), 92, "SSPP perpetual positions shortened by joint iteration");
    assert!(all.iter().zip(&one_round).all(|(a, b)| a <= b));
    let shortened = (0..sol.len())
        .filter(|&i| sol.value[i] != 0 && all[i] < sol.dtm[i])
        .count();
    assert_eq!(shortened, 140, "SSPP shortened mate positions");
    assert_eq!(
        all.iter().max().copied(),
        Some(55),
        "SSPP max exact DTM drops from perpetual 59 via mate shortcuts"
    );
    let path = std::env::temp_dir().join(format!(
        "shogi33-exact-dtm-{}-sspp.tb",
        std::process::id()
    ));
    sol.save_compact_v4(&path, &all).unwrap();
    let loaded = Solution::load(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let loaded_index: std::collections::HashMap<u128, usize> =
        loaded.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    for i in 0..sol.len() {
        let li = loaded_index[&sol.keys[i]];
        if sol.value[i] != 0 || sol.perpetual[i] != 0 {
            assert_eq!(loaded.dtm[li], all[i], "v4 stores exact DTM at {i}");
            assert_eq!(loaded.value[li], if all[i] % 2 == 1 { 1 } else { -1 });
        } else {
            assert_eq!(loaded.value[li], 0);
        }
    }
}

// Independent brute-force history-game check for one root, used to
// validate the joint iteration: mate positions are explored as
// ordinary nodes (not terminals), so a continuous-check shortcut
// through the mate region is only credited if it survives the
// actual accumulated history. Classification is used only to prune
// defender escapes (genuine draw / opponent perpetual region) and
// as an upper bound (mate DTM) at attacker mate-win nodes.
// Bounded form: can the attacker force the end within D plies?
fn assert_brute_history_value(
    sig: &str,
    sol: &Solution,
    index: &std::collections::HashMap<u128, usize>,
    root_idx: usize,
    want_dtm: i16,
) {
    let root = Position::from_key(sol.keys[root_idx]);
    // Attacker is the fresh-position winner: STM iff DTM is odd.
    let attacker = if want_dtm % 2 == 1 { root.turn } else { 1 - root.turn };
    type Entries = Vec<(u128, u8, bool, bool)>;
    fn can_win(
        sol: &Solution,
        index: &std::collections::HashMap<u128, usize>,
        attacker: u8,
        pos: &Position,
        entries: &Entries,
        depth: i32,
        memo: &mut std::collections::HashMap<(u128, Entries, i32), bool>,
    ) -> bool {
        let key = (pos.key(), entries.clone(), depth);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let ci = index[&canonical_key(pos)];
        let (value, perp, mate_dtm) = (sol.value[ci], sol.perpetual[ci], sol.dtm[ci]);
        let winner = if value == 1 {
            Some(pos.turn)
        } else if value == -1 {
            Some(1 - pos.turn)
        } else if perp == 1 {
            Some(pos.turn)
        } else if perp == -1 {
            Some(1 - pos.turn)
        } else {
            None
        };
        let result = if winner != Some(attacker) {
            false
        } else if value == 1 && pos.turn == attacker && mate_dtm as i32 <= depth {
            true
        } else if depth <= 0 {
            // Only a defender with no legal move loses in 0.
            pos.turn != attacker && legal_moves(pos).is_empty()
        } else {
            let mover = pos.turn;
            let mut any_legal = false;
            let mut outcome = mover != attacker; // defender: all; attacker: any
            for mv in legal_moves(pos) {
                let next = apply(pos, mv);
                let gives_check = in_check(&next, next.turn);
                let found = entries.iter().position(|e| e.0 == next.key());
                let move_wins = if let Some(j) = found.filter(|&j| entries[j].1 >= 3) {
                    let (_, _, a_all, d_all) = entries[j];
                    let (mover_all, opp_all) = if mover == attacker {
                        (a_all && gives_check, d_all)
                    } else {
                        (d_all && gives_check, a_all)
                    };
                    if mover_all {
                        continue; // illegal continuous-check repetition
                    }
                    opp_all && mover == attacker
                } else {
                    let mut new_entries: Entries = entries
                        .iter()
                        .map(|&(k, c, a, d)| {
                            if gives_check {
                                (k, c, a, d)
                            } else if mover == attacker {
                                (k, c, false, d)
                            } else {
                                (k, c, a, false)
                            }
                        })
                        .collect();
                    match new_entries.iter_mut().find(|e| e.0 == next.key()) {
                        Some(e) => e.1 += 1,
                        None => {
                            new_entries.push((next.key(), 1, true, true));
                            new_entries.sort_by_key(|e| e.0);
                        }
                    }
                    can_win(sol, index, attacker, &next, &new_entries, depth - 1, memo)
                };
                any_legal = true;
                if mover == attacker && move_wins {
                    outcome = true;
                    break;
                }
                if mover != attacker && !move_wins {
                    outcome = false;
                    break;
                }
            }
            if any_legal {
                outcome
            } else {
                mover != attacker
            }
        };
        memo.insert(key, result);
        result
    }
    eprintln!("{sig} root[{root_idx}] {} exact_dtm_all {want_dtm}", root.to_sfen());
    let entries = vec![(root.key(), 1, true, true)];
    for (depth, want) in [(want_dtm as i32, true), (want_dtm as i32 - 2, false)] {
        let mut memo = std::collections::HashMap::new();
        let v = can_win(&sol, &index, attacker, &root, &entries, depth, &mut memo);
        eprintln!("can_win within {depth}: {v} (memo {})", memo.len());
        assert_eq!(v, want, "depth {depth}");
    }
}

#[test]
fn brute_history_value_sspp_shortcut_root() {
    let sol = solve(material_from_str("SSPP").unwrap());
    let index: std::collections::HashMap<u128, usize> =
        sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let all = exact_dtm_all(&sol);
    assert_brute_history_value("SSPP", &sol, &index, 57329, all[57329]);
}

/// Independent brute-history roots where joint iteration actually
/// changed values (SSSP joint_diffs 35, RRGN 215; pins from the
/// fixed-point test below), plus a shortened mate-loss root in SSSP.
/// Everything else in this file is self-consistency under the same
/// production iteration; these roots check exact DTM against the
/// brute history game (classification pruning + mate-DTM upper bound
/// only, as documented above -- not full independence). Root
/// selection is deterministic: first canonical index satisfying the
/// predicate; counts asserted so selection is over the known
/// population. Ignored tier until timed in a quiet slot (memo size
/// is the unknown; promote SSSP roots only if <10s quiet).
#[test]
#[ignore]
fn brute_history_value_joint_roots_sssp_rrgn() {
    for (sig, want_positions, want_joint) in
        [("SSSP", 405_222usize, 35usize), ("RRGN", 392_671, 215)]
    {
        let sol = solve(material_from_str(sig).unwrap());
        assert_eq!(sol.len(), want_positions, "{sig} positions vs log");
        let index: std::collections::HashMap<u128, usize> =
            sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let one_round = exact_dtm(&sol, &perpetual_dtm(&sol));
        let all = exact_dtm_all(&sol);
        let joint: Vec<usize> = (0..sol.len()).filter(|&i| all[i] < one_round[i]).collect();
        assert_eq!(joint.len(), want_joint, "{sig} joint-shortened population");
        let i = joint[0];
        eprintln!("{sig} joint root[{i}] one_round {} all {}", one_round[i], all[i]);
        assert_brute_history_value(sig, &sol, &index, i, all[i]);
        if sig == "SSSP" {
            // Shortened mate-loss root must exist (shortened=547 and
            // exact max 61 < mate max 62, an even loss); fail loudly
            // rather than silently skipping if the split differs.
            let loss = (0..sol.len())
                .find(|&i| sol.value[i] == -1 && all[i] < sol.dtm[i])
                .expect("SSSP shortened mate-loss root exists");
            eprintln!(
                "SSSP mate-loss root[{loss}] mate_dtm {} all {}",
                sol.dtm[loss], all[loss]
            );
            assert_brute_history_value(sig, &sol, &index, loss, all[loss]);
        }
    }
}

/// Production-path fixed point beyond SSPP: exact_dtm_all output
/// must (a) satisfy mate-recurrence equality, (b) satisfy the
/// perpetual fresh-value inequalities (equality need not hold:
/// history shortening, cf. oracle_v4 GGGG Loss(18) example), and
/// (c) be a true fixed point under re-entry -- one more
/// perpetual_dtm_with_mate_dtm + exact_dtm round changes nothing.
/// (c) is the assertion the skip-confirmation-round optimisation
/// in exact_dtm_all rests on (mate entries stable => perpetual
/// entries stable); SSPP's 92 joint-shortened positions show the
/// iteration is not vacuous in general. want_joint / want_shortened
/// are regression pins measured on first run (None = print only,
/// fill from --nocapture output at landing, never guess).
fn assert_exact_dtm_all_fixed_point(
    sig: &str,
    want_positions: usize,
    want_max: i16,
    want_joint: Option<usize>,
    want_shortened: Option<usize>,
) {
    let sol = solve(material_from_str(sig).unwrap());
    assert_eq!(sol.len(), want_positions, "{sig} positions vs log");
    let one_round = exact_dtm(&sol, &perpetual_dtm(&sol));
    let all = exact_dtm_all(&sol);
    assert_eq!(all.iter().max().copied(), Some(want_max), "{sig} max exact DTM");
    // Joint iteration is monotone decreasing (draws stay -1).
    let up = all.iter().zip(&one_round).position(|(a, b)| a > b);
    assert!(up.is_none(), "{sig} joint iteration increased index {up:?}");
    let joint_diffs = all.iter().zip(&one_round).filter(|(a, b)| a != b).count();
    let shortened = (0..sol.len())
        .filter(|&i| sol.value[i] != 0 && all[i] < sol.dtm[i])
        .count();
    eprintln!("{sig}: joint_diffs {joint_diffs} shortened_mate {shortened}");
    if let Some(want) = want_joint {
        assert_eq!(joint_diffs, want, "{sig} joint-shortened positions");
    }
    if let Some(want) = want_shortened {
        assert_eq!(shortened, want, "{sig} shortened mate positions");
    }
    // (c) fixed-point re-entry: the confirmation round exact_dtm_all skips.
    // perpetual_dtm_with_mate_dtm reads mate_dtm[i] only where
    // value[i] != 0, so passing the full `all` array (perpetual
    // entries included) is exactly the production convention.
    let reentry = exact_dtm(&sol, &perpetual_dtm_with_mate_dtm(&sol, Some(&all)));
    let diff = reentry.iter().zip(&all).position(|(a, b)| a != b);
    assert!(
        diff.is_none(),
        "{sig} exact_dtm_all is not a fixed point, first diff {:?}",
        diff.map(|i| (Position::from_key(sol.keys[i]).to_sfen(), reentry[i], all[i]))
    );
    // (a)+(b) recurrence census on the production array, forward moves
    // (independent direction: legal_moves/apply/canonical_key).
    let index: std::collections::HashMap<u128, usize> =
        sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    for i in 0..sol.len() {
        let pos = Position::from_key(sol.keys[i]);
        let succ: Vec<(i8, i8, i16)> = legal_moves(&pos)
            .iter()
            .map(|&mv| {
                let idx = index[&canonical_key(&apply(&pos, mv))];
                (sol.value[idx], sol.perpetual[idx], all[idx])
            })
            .collect();
        let losing = |&(v, p, _): &(i8, i8, i16)| v == -1 || (v == 0 && p == -1);
        match (sol.value[i], sol.perpetual[i]) {
            (1, _) => {
                // Mate win: equality.
                assert!(all[i] >= 1 && all[i] % 2 == 1 && all[i] <= sol.dtm[i],
                        "{sig} mate-win bounds {}", pos.to_sfen());
                let best = succ.iter().filter(|&s| losing(s)).map(|s| s.2).min()
                    .expect("mate win has losing successor");
                assert_eq!(all[i], best + 1, "{sig} mate-win recurrence {}", pos.to_sfen());
            }
            (-1, _) => {
                // Mate loss: equality (terminal 0 included).
                assert!(all[i] >= 0 && all[i] % 2 == 0 && all[i] <= sol.dtm[i],
                        "{sig} mate-loss bounds {}", pos.to_sfen());
                if sol.dtm[i] == 0 {
                    assert_eq!(all[i], 0, "{sig} terminal loss");
                } else {
                    let worst = succ.iter().map(|s| s.2).max().unwrap();
                    assert_eq!(all[i], worst + 1,
                               "{sig} mate-loss recurrence {}", pos.to_sfen());
                }
            }
            (0, 1) => {
                // Perpetual win: inequalities only.
                assert!(all[i] >= 1 && all[i] % 2 == 1, "{sig} pwin parity");
                assert!(succ.iter().any(|s| losing(s)),
                        "{sig} pwin w/o losing succ {}", pos.to_sfen());
                assert!(succ.iter().filter(|&s| losing(s)).all(|s| s.2 >= all[i] - 1),
                        "{sig} pwin has faster losing succ {}", pos.to_sfen());
            }
            (0, -1) => {
                // Perpetual loss: inequalities only. >= 2: fresh
                // position, defender moves first (has a move, else
                // mate loss 0), so the earliest end is ply 2. If this
                // fires on first run, investigate the position; do
                // not relax to >= 0 without understanding whether
                // classification or DTM is wrong.
                assert!(all[i] >= 2 && all[i] % 2 == 0, "{sig} ploss parity/bound");
                assert!(succ.iter().all(|s| s.0 == 1 || (s.0 == 0 && s.1 == 1)),
                        "{sig} ploss with non-win succ {}", pos.to_sfen());
                assert!(succ.iter().any(|s| s.2 >= all[i] - 1),
                        "{sig} ploss with only faster win succ {}", pos.to_sfen());
            }
            _ => assert_eq!(all[i], -1, "{sig} genuine draw"),
        }
    }
}

#[test]
fn exact_dtm_all_fixed_point_gggg_sssp_rrgn() {
    // GGGG: shortened 0 (CLI-pinned, tests/cli.rs), so joint_diffs 0
    // by construction; exercises the zero-shortening single-pass path
    // (606a1b8). positions/max: results/all-4piece.log +
    // docs/hardest.json (mate max 27 -> exact max 35).
    assert_exact_dtm_all_fixed_point("GGGG", 10_584, 35, Some(0), Some(0));
    // SSSP: mate max 62 (even, a loss) -> exact max 61, so shortening
    // is provably >= 1. Pins measured 2026-12-29 first run.
    assert_exact_dtm_all_fixed_point("SSSP", 405_222, 61, Some(35), Some(547));
    // RRGN: mate max 36 -> exact max 66 (perpetual-dominated;
    // hardest.json first.dtm 65 is sente-only, overall max 66).
    assert_exact_dtm_all_fixed_point("RRGN", 392_671, 66, Some(215), Some(9));
}

#[test]
#[ignore] // heavy tier: 1,250,695 pos; run explicitly in a light slot
fn exact_dtm_all_fixed_point_bgsp() {
    // BGSP: mate max 48, exact max 67, 4-piece hardest (2 first ties).
    assert_exact_dtm_all_fixed_point("BGSP", 1_250_695, 67, Some(0), Some(21));
}

#[test]
#[ignore] // heavy tier: 1,434,926 pos / 3,595,400 edges; explicit run
fn predecessors_match_forward_generation_rbnp() {
    // Interaction class not covered by RBGG (sliding, no N/L/P) +
    // NNLP (drops/promotion, no R/B): sliding unmoves whose path is
    // blocked by N/P, sliding capture of a promoted N/P (captured
    // piece returns to hand unpromoted), and pawn-drop predecessors
    // (nifu / uchifuzume filters in predecessors) in a space that
    // also contains R/B. No 4-piece signature has R+B+N+L+P, so
    // RBNP (log: 1,434,926 positions, 3,595,400 edges, mate max 44,
    // solve 1.647s) is the cheapest single-signature interaction
    // cover; RBLP (1,829,039 pos) is the lance analogue if a second
    // heavy run is wanted. assert_predecessors_match_forward is the
    // existing helper in this file (ae9f92a).
    assert_predecessors_match_forward("RBNP", 1_434_926, 1);
}

// ---- Checkpoint/resume equivalence and rejection ----
//
// Round 1 stores perpetual roots in the checkpoint itself;
// later exact_dtm_all rounds (worklist filtered F / legacy)
// store theirs in `<path>.filtered`, bound by input hash to
// that round's terminals. These tests use the explicit-path seam
// (exact_dtm_all_with_checkpoint / perpetual_dtm_with_checkpoint)
// and never touch SH33_PERP_CHECKPOINT: env vars are
// process-global and cargo test runs tests in parallel, so
// setting it here would corrupt sibling tests. Oracles are also
// computed through the seam with None, so the tests are immune
// to a checkpoint env var leaking in from the shell.

use std::path::{Path, PathBuf};

fn ckpt_temp(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "shogi33-ckpt-{}-{tag}.ckpt",
        std::process::id()
    ))
}

/// Root lines of a checkpoint file as (attacker, index, dtm);
/// panics on any malformed line, so a clean return also proves
/// the file is well-formed (header + 4-field lines).
fn ckpt_root_lines(path: &Path) -> Vec<(u8, usize, i32)> {
    let text = std::fs::read_to_string(path).unwrap();
    assert!(text.ends_with('\n'), "{}: no trailing newline", path.display());
    let mut lines = text.lines();
    let header = lines.next().expect("checkpoint header");
    assert!(header.starts_with("SH33CKPT1 version="), "header: {header}");
    lines
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            assert_eq!(f.len(), 4, "checkpoint line: {l}");
            (
                f[0].parse().unwrap(),
                f[1].parse().unwrap(),
                f[2].parse().unwrap(),
            )
        })
        .collect()
}

/// Assert the checkpoint at `path` records exactly the perpetual
/// roots of `sol`, once each, with round-1 values `pdtm`.
fn assert_ckpt_complete(path: &Path, sol: &Solution, pdtm: &[i16]) {
    let roots = ckpt_root_lines(path);
    let want: std::collections::HashSet<usize> =
        (0..sol.len()).filter(|&i| sol.perpetual[i] != 0).collect();
    assert_eq!(roots.len(), want.len(), "checkpoint root line count");
    let mut seen = std::collections::HashSet::new();
    for &(a, i, v) in &roots {
        assert!(want.contains(&i), "checkpoint non-root index {i}");
        assert!(seen.insert(i), "checkpoint duplicate index {i}");
        let pos = Position::from_key(sol.keys[i]);
        let root_attacker = if sol.perpetual[i] == 1 {
            pos.turn
        } else {
            1 - pos.turn
        };
        assert_eq!(a, root_attacker, "checkpoint attacker at {i}");
        assert_eq!(v, pdtm[i] as i32, "checkpoint value at {i}");
    }
}

fn ckpt_stale_files(path: &Path) -> Vec<PathBuf> {
    let prefix = format!("{}.stale-", path.file_name().unwrap().to_string_lossy());
    std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&prefix)
        })
        .collect()
}

fn ckpt_cleanup(path: &Path) {
    std::fs::remove_file(path).ok();
    for p in ckpt_stale_files(path) {
        std::fs::remove_file(p).ok();
    }
}

#[test]
fn checkpoint_resume_exact_dtm_all_sspp() {
    // SSPP: 529,345 positions, pwin 787 + ploss 362 = 1,149
    // perpetual roots (results/all-4piece.log); shortened mate
    // 140, joint-shortened 92, max exact DTM 55 (test above), so
    // resumed round 1 still feeds real worklist rounds.
    let sol = solve(material_from_str("SSPP").unwrap());
    assert_eq!(sol.len(), 529_345);
    let pdtm = perpetual_dtm_with_checkpoint(&sol, None);
    let oracle = exact_dtm_all_with_checkpoint(&sol, None);
    assert_eq!(oracle.iter().max().copied(), Some(55));

    // Uninterrupted run writing a checkpoint.
    let full = ckpt_temp("sspp-full");
    ckpt_cleanup(&full);
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&full));
    assert_eq!(got, oracle, "checkpoint-writing run != oracle");
    assert_ckpt_complete(&full, &sol, &pdtm);
    assert_eq!(ckpt_root_lines(&full).len(), 1_149);

    // Full-hit resume: every root comes from the checkpoint.
    // Proof the hit path was taken: the file is byte-identical
    // afterwards (recomputed roots would append duplicates).
    let before = std::fs::read(&full).unwrap();
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&full));
    assert_eq!(got, oracle, "full-hit resume != oracle");
    assert_eq!(std::fs::read(&full).unwrap(), before, "full-hit appended");

    // Interrupted resume: header + first third of the root lines,
    // as after a crash between batched flushes.
    let text = String::from_utf8(before).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let partial = ckpt_temp("sspp-partial");
    ckpt_cleanup(&partial);
    std::fs::write(&partial, lines[..1 + 383].join("\n") + "\n").unwrap();
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&partial));
    assert_eq!(got, oracle, "partial resume != oracle");
    assert_ckpt_complete(&partial, &sol, &pdtm);

    ckpt_cleanup(&full);
    ckpt_cleanup(&partial);
}

#[test]
fn checkpoint_torn_tail_and_rejection_gggg() {
    // GGGG: 10,584 positions, pwin 51 + ploss 24 = 75 perpetual
    // roots (results/all-4piece.log), max exact DTM 35.
    let sol = solve(material_from_str("GGGG").unwrap());
    assert_eq!(sol.len(), 10_584);
    let pdtm = perpetual_dtm_with_checkpoint(&sol, None);
    let oracle = exact_dtm_all_with_checkpoint(&sol, None);
    assert_eq!(oracle.iter().max().copied(), Some(35));

    let path = ckpt_temp("gggg");
    ckpt_cleanup(&path);
    assert_eq!(perpetual_dtm_with_checkpoint(&sol, Some(&path)), pdtm);
    assert_ckpt_complete(&path, &sol, &pdtm);
    assert_eq!(ckpt_root_lines(&path).len(), 75);
    let valid = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = valid.lines().collect();

    // Torn final line: header + 37 complete roots + half a line
    // with no trailing newline (crash during flush). Accepted as
    // a partial checkpoint, fragment truncated, result exact.
    let torn = format!(
        "{}\n{}",
        lines[..1 + 37].join("\n"),
        &lines[1 + 37][..lines[1 + 37].len() / 2]
    );
    std::fs::write(&path, torn).unwrap();
    assert_eq!(
        exact_dtm_all_with_checkpoint(&sol, Some(&path)),
        oracle,
        "torn-tail resume != oracle"
    );
    assert_ckpt_complete(&path, &sol, &pdtm);
    assert!(ckpt_stale_files(&path).is_empty(), "torn tail staled");

    // Rejection scenarios: each must rename the file to
    // .stale-*, recompute from scratch, and return the oracle.
    // (a) Corrupted value, parity preserved (+2): only the line
    //     checksum can catch this.
    let mut corrupted: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    let f: Vec<&str> = corrupted[38].split_whitespace().collect();
    corrupted[38] = format!("{} {} {} {}", f[0], f[1], f[2].parse::<i32>().unwrap() + 2, f[3]);
    // (b) Version mismatch in the header.
    let versioned = valid.replacen("version=1", "version=999", 1);
    assert_ne!(versioned, valid, "header carries version=1");
    // (c) Headerless old-format file with stale (+2) values: the
    //     pre-validation format must never be adopted.
    let headerless = ckpt_root_lines(&path)
        .iter()
        .map(|&(a, i, v)| format!("{a} {i} {}", v + 2))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    // (d) Duplicate root line appended to a valid file.
    let duplicated = format!("{valid}{}\n", lines[1]);

    for (tag, content) in [
        ("corrupt", corrupted.join("\n") + "\n"),
        ("version", versioned),
        ("headerless", headerless),
        ("duplicate", duplicated),
    ] {
        let stale_before = ckpt_stale_files(&path).len();
        std::fs::write(&path, content).unwrap();
        assert_eq!(
            exact_dtm_all_with_checkpoint(&sol, Some(&path)),
            oracle,
            "{tag}: rejected checkpoint changed the result"
        );
        assert_eq!(
            ckpt_stale_files(&path).len(),
            stale_before + 1,
            "{tag}: invalid checkpoint not renamed stale"
        );
        // The replacement file is a complete valid checkpoint.
        assert_ckpt_complete(&path, &sol, &pdtm);
    }

    ckpt_cleanup(&path);
}

#[test]
fn checkpoint_filtered_round_resume_sspp() {
    // The worklist filtered round (batch >= 1) must checkpoint its
    // roots too, in `<path>.filtered`, bound to that batch's exact
    // inputs (mate terminals + changed mask). A VM restart
    // mid-filtered-round must resume those roots instead of
    // restarting the round from scratch (the RRGLPP stall).
    // SSPP has real worklist batches (joint-shortened 92).
    let sol = solve(material_from_str("SSPP").unwrap());
    let oracle = exact_dtm_all_with_checkpoint(&sol, None);

    let path = ckpt_temp("sspp-filtered");
    let filtered = PathBuf::from(format!("{}.filtered", path.display()));
    ckpt_cleanup(&path);
    ckpt_cleanup(&filtered);

    // Uninterrupted run: both checkpoints written, result exact.
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&path));
    assert_eq!(got, oracle, "filtered-ckpt run != oracle");
    let roots = ckpt_root_lines(&filtered);
    assert!(!roots.is_empty(), "filtered checkpoint has no roots");
    let mut seen = std::collections::HashSet::new();
    for &(_, i, v) in &roots {
        assert!(sol.perpetual[i] != 0, "filtered ckpt non-root {i}");
        assert!(seen.insert(i), "filtered ckpt duplicate {i}");
        assert_eq!(v % 2 == 1, sol.perpetual[i] == 1, "filtered ckpt parity {i}");
        assert_eq!(v, oracle[i] as i32, "filtered ckpt value at {i}");
    }

    // Full-hit resume: neither file grows (recomputed roots would
    // append duplicates).
    let before = std::fs::read(&path).unwrap();
    let f_before = std::fs::read(&filtered).unwrap();
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&path));
    assert_eq!(got, oracle, "filtered full-hit resume != oracle");
    assert_eq!(std::fs::read(&path).unwrap(), before, "round-1 ckpt appended");
    assert_eq!(
        std::fs::read(&filtered).unwrap(),
        f_before,
        "filtered ckpt appended on full hit"
    );

    // Interrupted mid-filtered-round: header + first third of the
    // filtered root lines, as after a crash between flushes.
    let text = String::from_utf8(f_before).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    let keep = 1 + (lines.len() - 1) / 3;
    std::fs::write(&filtered, lines[..keep].join("\n") + "\n").unwrap();
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&path));
    assert_eq!(got, oracle, "filtered partial resume != oracle");
    assert_eq!(
        ckpt_root_lines(&filtered).len(),
        roots.len(),
        "filtered ckpt not completed after resume"
    );

    // Stale binding: a filtered checkpoint whose header does not
    // match this batch's inputs must be renamed stale, never
    // adopted, and the result stays exact.
    let stale_before = ckpt_stale_files(&filtered).len();
    let mut bad: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    bad[0] = bad[0].replace("hash=", "hash=0");
    std::fs::write(&filtered, bad.join("\n") + "\n").unwrap();
    let got = exact_dtm_all_with_checkpoint(&sol, Some(&path));
    assert_eq!(got, oracle, "stale filtered ckpt changed result");
    assert_eq!(
        ckpt_stale_files(&filtered).len(),
        stale_before + 1,
        "stale filtered ckpt not renamed"
    );
    assert_eq!(ckpt_root_lines(&filtered).len(), roots.len());

    ckpt_cleanup(&path);
    ckpt_cleanup(&filtered);
}

#[test]
fn verify_exact_dtm_census_accepts_and_rejects() {
    // GGGG: production exact DTM passes the exhaustive census;
    // corrupting one perpetual DTM by +2 (parity-preserving) or
    // one mate DTM must be rejected.
    let sol = solve(material_from_str("GGGG").unwrap());
    let all = exact_dtm_all(&sol);
    let (mw, ml, pw, pl, dr) = verify_exact_dtm(&sol, &all).expect("census passes");
    assert_eq!(mw + ml + pw + pl + dr, sol.len());
    assert!(pw > 0 && pl > 0, "GGGG has perpetual positions");
    let mut bad = all.clone();
    let i = (0..sol.len()).find(|&i| sol.value[i] == 1).unwrap();
    bad[i] += 2;
    assert!(verify_exact_dtm(&sol, &bad).is_err(), "mate corruption rejected");
    let mut bad2 = all.clone();
    let j = (0..sol.len()).find(|&j| sol.value[j] == 0 && sol.perpetual[j] == 1).unwrap();
    bad2[j] += 2;
    assert!(verify_exact_dtm(&sol, &bad2).is_err(), "pwin corruption rejected");
}

#[test]
fn memo_cap_eviction_preserves_exact_dtm() {
    // Tiny memo cap forces repeated partial eviction; result must
    // equal the uncapped exact DTM (memo is only a cache).
    let sol = solve(material_from_str("GGGG").unwrap());
    let want = exact_dtm_all(&sol);
    std::env::set_var("SH33_PERP_HASH_MEMO", "1");
    std::env::set_var("SH33_PERP_HASH64", "1");
    std::env::set_var("SH33_PERP_MEMO_CAP", "1000");
    let got = exact_dtm_all(&sol);
    std::env::remove_var("SH33_PERP_HASH_MEMO");
    std::env::remove_var("SH33_PERP_HASH64");
    std::env::remove_var("SH33_PERP_MEMO_CAP");
    assert_eq!(got, want);
}

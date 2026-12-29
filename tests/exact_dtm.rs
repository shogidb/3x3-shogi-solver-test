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
#[test]
fn brute_history_value_sspp_shortcut_root() {
    let sol = solve(material_from_str("SSPP").unwrap());
    let index: std::collections::HashMap<u128, usize> =
        sol.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
    let root = Position::from_key(sol.keys[57329]);
    let attacker = root.turn;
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
    let all = exact_dtm_all(&sol);
    let ri = index[&canonical_key(&root)];
    eprintln!("root {} exact_dtm_all {}", root.to_sfen(), all[ri]);
    let entries = vec![(root.key(), 1, true, true)];
    for (depth, want) in [(all[ri] as i32, true), (all[ri] as i32 - 2, false)] {
        let mut memo = std::collections::HashMap::new();
        let v = can_win(&sol, &index, attacker, &root, &entries, depth, &mut memo);
        eprintln!("can_win within {depth}: {v} (memo {})", memo.len());
        assert_eq!(v, want, "depth {depth}");
    }
}

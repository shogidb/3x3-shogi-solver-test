use shogi33_solver::*;
use std::time::Instant;

fn report(material: [u8; 7]) -> Solution {
    let (solution, line) = report_line(material);
    println!("{line}");
    solution
}

fn report_line(material: [u8; 7]) -> (Solution, String) {
    let start = Instant::now();
    let solution = solve(material);
    let elapsed = start.elapsed();
    let (win, loss, draw) = solution.counts();
    let (pwin, ploss, _) = solution.perpetual_counts();
    let line = format!(
        "material {:<6} positions {:>9} edges {:>10} win {:>9} loss {:>9} draw {:>9} pwin {:>7} ploss {:>7} max_dtm {:>3} time {:.3}s",
        material_to_str(material),
        solution.len(),
        solution.edges,
        win,
        loss,
        draw - pwin - ploss,
        pwin,
        ploss,
        solution.max_dtm(),
        elapsed.as_secs_f64()
    );
    (solution, line)
}

fn outcome_str(outcome: Option<Outcome>, turn: u8) -> String {
    match outcome {
        Some(Outcome::Win(d)) => format!(
            "{} wins in {} plies",
            if turn == SENTE { "sente" } else { "gote" },
            d
        ),
        Some(Outcome::Loss(d)) => format!(
            "{} wins in {} plies",
            if turn == SENTE { "gote" } else { "sente" },
            d
        ),
        Some(Outcome::Draw) => "draw".to_string(),
        Some(Outcome::PerpetualWin) => format!(
            "{} wins by continuous-check repetition",
            if turn == SENTE { "sente" } else { "gote" }
        ),
        Some(Outcome::PerpetualLoss) => format!(
            "{} wins by continuous-check repetition",
            if turn == SENTE { "gote" } else { "sente" }
        ),
        None => "not in solved space".to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("query") => {
            // Arbitrary position in, outcome and optimal moves out. The
            // material signature is derived from the position itself.
            let pos = Position::from_sfen(args.get(2).expect("position sfen")).expect("position");
            if !is_legal_position(&pos) {
                println!("{} -> illegal position", pos.to_sfen());
                return;
            }
            let solution = report(pos.material());
            println!("{} -> {}", pos.to_sfen(), outcome_str(solution.lookup(&pos), pos.turn));
            for mv in legal_moves(&pos) {
                let next = apply(&pos, mv);
                println!("  {} -> {}", mv.to_usi(), outcome_str(solution.lookup(&next), next.turn));
            }
        }
        Some("solve") => {
            let material = material_from_str(args.get(2).map(String::as_str).unwrap_or("SSPP"))
                .expect("material");
            let solution = report(material);
            if let Some(query) = args.get(3) {
                let pos = Position::from_sfen(query).expect("position");
                println!("{} -> {}", pos.to_sfen(), outcome_str(solution.lookup(&pos), pos.turn));
                // Best moves.
                for mv in legal_moves(&pos) {
                    let next = apply(&pos, mv);
                    println!("  {} -> {}", mv.to_usi(), outcome_str(solution.lookup(&next), next.turn));
                }
            }
        }
        Some("count") => {
            let material = material_from_str(args.get(2).expect("material")).expect("material");
            let start = Instant::now();
            println!(
                "material {} positions {} time {:.3}s",
                material_to_str(material),
                count_positions(material),
                start.elapsed().as_secs_f64()
            );
        }
        Some("build") => {
            let material = material_from_str(args.get(2).expect("material")).expect("material");
            let path = args.get(3).expect("tablebase path");
            let solution = report(material);
            solution.save(std::path::Path::new(path)).expect("save tablebase");
            println!("saved {path}");
        }
        Some("build-compact") => {
            let material = material_from_str(args.get(2).expect("material")).expect("material");
            let path = args.get(3).expect("compact path");
            let start = Instant::now();
            let r = build_compact(material, std::path::Path::new(path)).expect("build compact");
            println!(
                "material {:<6} positions {:>9} edges {:>10} win {:>9} loss {:>9} draw {:>9} pwin {:>7} ploss {:>7} max_dtm {:>3} time {:.3}s",
                material_to_str(material),
                r.positions,
                r.edges,
                r.win,
                r.loss,
                r.draw,
                r.pwin,
                r.ploss,
                r.max_dtm,
                start.elapsed().as_secs_f64()
            );
            println!("saved {path}");
        }
        Some("upgrade-tb") => {
            // v3 -> v4: compute exact DTM for perpetual positions
            // (history game, illegal continuous-check repetition)
            // and encode it like mate DTM.
            let solution =
                Solution::load(std::path::Path::new(args.get(2).expect("input tb")))
                    .expect("load tablebase");
            let out = args.get(3).expect("output tb");
            let start = Instant::now();
            let dtm = exact_dtm_all(&solution);
            let (pwin, ploss, _) = solution.perpetual_counts();
            let max_perp = (0..solution.len())
                .filter(|&i| solution.value[i] == 0 && solution.perpetual[i] != 0)
                .map(|i| dtm[i])
                .max()
                .unwrap_or(-1);
            let shortened = (0..solution.len())
                .filter(|&i| solution.value[i] != 0 && dtm[i] < solution.dtm[i])
                .count();
            let max_exact = dtm.iter().max().copied().unwrap_or(-1);
            solution
                .save_compact_v4(std::path::Path::new(out), &dtm)
                .expect("save v4");
            println!(
                "upgraded {} pwin {pwin} ploss {ploss} max_perpetual_dtm {max_perp} shortened_mate {shortened} max_exact_dtm {max_exact} time {:.3}s",
                material_to_str(solution.material),
                start.elapsed().as_secs_f64()
            );
        }
        Some("verify-v4") => {
            // Exhaustive exact-DTM recurrence census: v3 input
            // (mate/perpetual classification) + v4 output.
            let sol = Solution::load(std::path::Path::new(args.get(2).expect("v3 tb")))
                .expect("load v3");
            let v4_dtm = Solution::load_v4_dtm(
                std::path::Path::new(args.get(3).expect("v4 tb")),
                &sol.keys,
            )
            .expect("load v4 dtm (key stream must match v3)");
            let start = Instant::now();
            match verify_exact_dtm(&sol, &v4_dtm) {
                Ok((mw, ml, pw, pl, dr)) => println!(
                    "verify-v4 {} OK positions {} mate_win {mw} mate_loss {ml} pwin {pw} ploss {pl} draw {dr} max_exact_dtm {} time {:.3}s",
                    material_to_str(sol.material), sol.len(),
                    v4_dtm.iter().max().copied().unwrap_or(-1),
                    start.elapsed().as_secs_f64()
                ),
                Err(e) => {
                    println!("verify-v4 {} FAILED: {e}", material_to_str(sol.material));
                    std::process::exit(1);
                }
            }
        }
        Some("trap-metric") => {
            // Approach-1 exit-DTM metric stats; with a v4 tb as
            // second arg, compare against exact DTM.
            let sol = Solution::load(std::path::Path::new(args.get(2).expect("v3 tb")))
                .expect("load v3");
            let start = Instant::now();
            let metric = trap_metric(&sol, None);
            let exact = args.get(3).map(|p| {
                let v4 = Solution::load(std::path::Path::new(p)).expect("load v4");
                assert_eq!(sol.keys, v4.keys, "key sets differ");
                v4.dtm
            });
            let (mut perp, mut equal, mut gap_sum, mut gap_max, mut viol) =
                (0usize, 0usize, 0i64, 0i16, 0usize);
            let mut hist: std::collections::BTreeMap<i16, usize> = Default::default();
            for i in 0..sol.len() {
                if sol.value[i] == 0 && sol.perpetual[i] != 0 {
                    perp += 1;
                    *hist.entry(metric[i]).or_default() += 1;
                    if let Some(exact) = &exact {
                        if metric[i] > exact[i] {
                            viol += 1;
                        }
                        if metric[i] == exact[i] {
                            equal += 1;
                        }
                        gap_sum += (exact[i] - metric[i]) as i64;
                        gap_max = gap_max.max(exact[i] - metric[i]);
                    }
                }
            }
            println!(
                "trap-metric {} perpetual {perp} metric_max {} equal {equal} viol {viol} gap_mean {:.2} gap_max {gap_max} time {:.3}s",
                material_to_str(sol.material),
                hist.keys().max().copied().unwrap_or(-1),
                if perp > 0 { gap_sum as f64 / perp as f64 } else { 0.0 },
                start.elapsed().as_secs_f64()
            );
            println!("metric hist {hist:?}");
        }
        Some("hardest-tb") => {
            // Hardest sente-to-move wins in a compact tb file:
            // JSON with all canonical positions tied for 1st
            // (max DTM) and 2nd (second distinct DTM).
            let solution =
                Solution::load(std::path::Path::new(args.get(2).expect("tablebase path")))
                    .expect("load tablebase");
            let mut max_dtm = 0i16;
            let mut dtms: Vec<i16> = Vec::new();
            for i in 0..solution.keys.len() {
                max_dtm = max_dtm.max(solution.dtm[i]);
                // value 1 = side to move wins; turn bit 96 = gote.
                if solution.value[i] == 1 && (solution.keys[i] >> 96) & 1 == 0 {
                    dtms.push(solution.dtm[i]);
                }
            }
            dtms.sort_unstable();
            dtms.dedup();
            let first_dtm = *dtms.last().expect("a sente win exists");
            let second_dtm = dtms.iter().rev().nth(1).copied();
            let sfens = |want: Option<i16>| -> String {
                let list: Vec<String> = (0..solution.keys.len())
                    .filter(|&i| {
                        solution.value[i] == 1
                            && (solution.keys[i] >> 96) & 1 == 0
                            && Some(solution.dtm[i]) == want
                    })
                    .map(|i| format!("{:?}", Position::from_key(solution.keys[i]).to_sfen()))
                    .collect();
                format!("[{}]", list.join(","))
            };
            println!(
                "{{\"sig\":{:?},\"max_dtm\":{},\"first\":{{\"dtm\":{},\"sfens\":{}}},\"second\":{{\"dtm\":{},\"sfens\":{}}}}}",
                material_to_str(solution.material),
                max_dtm,
                first_dtm,
                sfens(Some(first_dtm)),
                second_dtm.map_or("null".to_string(), |d| d.to_string()),
                sfens(second_dtm)
            );
        }
        Some("probe") => {
            let solution =
                Solution::load(std::path::Path::new(args.get(2).expect("tablebase path")))
                    .expect("load tablebase");
            let pos = Position::from_sfen(args.get(3).expect("position sfen")).expect("position");
            println!("{} -> {}", pos.to_sfen(), outcome_str(solution.lookup(&pos), pos.turn));
            let best: Vec<String> =
                solution.best_moves(&pos).iter().map(|m| m.to_usi()).collect();
            println!("best: {}", best.join(" "));
        }
        Some("longest") => {
            // Hardest positions: maximal DTM among wins (and losses).
            let material = material_from_str(args.get(2).map(String::as_str).unwrap_or("SSPP"))
                .expect("material");
            let solution = report(material);
            for (label, want) in [("win", 1i8), ("loss", -1i8)] {
                let max_dtm = solution
                    .value
                    .iter()
                    .zip(&solution.dtm)
                    .filter(|(&v, _)| v == want)
                    .map(|(_, &d)| d as i32)
                    .max()
                    .unwrap_or(-1);
                let examples: Vec<String> = solution
                    .keys
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| solution.value[*i] == want && solution.dtm[*i] as i32 == max_dtm)
                    .take(5)
                    .map(|(_, &k)| {
                        let pos = Position::from_key(k);
                        let best: Vec<String> =
                            solution.best_moves(&pos).iter().map(|m| m.to_usi()).collect();
                        format!("{} best {}", pos.to_sfen(), best.join(" "))
                    })
                    .collect();
                println!("longest {label} DTM {max_dtm}:");
                for e in examples {
                    println!("  {e}");
                }
            }
        }
        Some("all") => {
            // Solve every signature of a given size (default four
            // non-king pieces, within real shogi caps) sequentially: each
            // solve parallelises edge generation internally, and running
            // solves in parallel as well would multiply memory. With a
            // log path, signatures already recorded there are skipped and
            // each new result is appended and flushed immediately, so an
            // interrupted run resumes where it stopped.
            // Usage: all [size] [log]
            use std::io::Write;
            let start = Instant::now();
            let (size, log_path) = match args.get(2) {
                Some(arg) => match arg.parse::<u8>() {
                    Ok(size) => (size, args.get(3)),
                    Err(_) => (4, Some(arg)),
                },
                None => (4, None),
            };
            let materials = materials_of_size(size, u8::MAX);
            let mut done: std::collections::HashSet<String> = Default::default();
            if let Some(path) = log_path {
                if let Ok(existing) = std::fs::read_to_string(path) {
                    for line in existing.lines() {
                        let mut fields = line.split_whitespace();
                        if fields.next() == Some("material") {
                            if let Some(name) = fields.next() {
                                done.insert(name.to_string());
                            }
                        }
                    }
                }
            }
            let mut log_file = log_path.map(|path| {
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("open log file")
            });
            let mut solved = 0usize;
            let mut skipped = 0usize;
            let mut total_positions = 0usize;
            let mut total_edges = 0usize;
            for material in &materials {
                if done.contains(&material_to_str(*material)) {
                    skipped += 1;
                    continue;
                }
                let (solution, line) = report_line(*material);
                println!("{line}");
                if let Some(file) = log_file.as_mut() {
                    writeln!(file, "{line}").expect("write log");
                    file.flush().expect("flush log");
                }
                solved += 1;
                total_positions += solution.len();
                total_edges += solution.edges;
            }
            println!(
                "TOTAL materials {} solved {} skipped {} positions {} edges {} time {:.3}s",
                materials.len(),
                solved,
                skipped,
                total_positions,
                total_edges,
                start.elapsed().as_secs_f64()
            );
        }
        Some("san-san") => {
            // Original 3三将棋 shape: kings on board, silver + pawn in
            // each hand. King placements vary by source, so report every
            // king placement with sente to move.
            let solution = report(material_from_str("SSPP").unwrap());
            for sente_king in 0..9usize {
                for gote_king in 0..9usize {
                    if sente_king == gote_king {
                        continue;
                    }
                    let mut pos = Position::empty(SENTE);
                    pos.board[sente_king] = cell(KING, SENTE, false);
                    pos.board[gote_king] = cell(KING, GOTE, false);
                    pos.hands[0][(SILVER - 1) as usize] = 1;
                    pos.hands[0][(PAWN - 1) as usize] = 1;
                    pos.hands[1][(SILVER - 1) as usize] = 1;
                    pos.hands[1][(PAWN - 1) as usize] = 1;
                    if !is_legal_position(&pos) {
                        continue;
                    }
                    println!("{} -> {}", pos.to_sfen(), outcome_str(solution.lookup(&pos), pos.turn));
                }
            }
        }
        _ => {
            eprintln!("usage:");
            eprintln!("  shogi33-solver query <position sfen>   # arbitrary position");
            eprintln!("  shogi33-solver solve <material e.g. SSPP> [position sfen]");
            eprintln!("  shogi33-solver all [size] [log]  # solve all signatures of a size (default 4), resuming from log");
            eprintln!("  shogi33-solver san-san    # 3三将棋 king placements, S+P in hand");
            std::process::exit(2);
        }
    }
}

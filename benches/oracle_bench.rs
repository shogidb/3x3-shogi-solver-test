//! Oracle benchmark harness for solver / perpetual-check / v4 work.
//!
//! No criterion dependency: `cargo bench --bench oracle_bench` runs
//! this `main` directly. Every timed phase is verified against the
//! established sweep results before its timing is reported, so a
//! speedup that changes the answer fails the bench instead of
//! looking fast. Timings are min/median over repetitions; the
//! checksum column makes the work observable (no dead-code removal).
//!
//! Configuration (environment):
//!   SH33_BENCH_SIGS   comma-separated signatures
//!                     (default "GGGG,SSSP": smallest signature with
//!                     perpetual win/loss + genuine draws, and a
//!                     mid-size 4-piece signature whose v3 tablebase
//!                     ships in docs/tb/)
//!   SH33_BENCH_REPS   repetitions per signature (default 3)
//!   SH33_THREADS      solver threads; defaults to 1 here for
//!                     reproducible, light runs -- set it explicitly
//!                     to benchmark the parallel path.
//!
//! Example, heavier (still oracle-checked against the table below
//! only for the signatures listed there; others are checked for
//! internal partition/parity invariants):
//!   SH33_BENCH_SIGS=BGSP,SSPP SH33_BENCH_REPS=1 cargo bench --bench oracle_bench

use shogi33_solver::{exact_dtm_all, material_from_str, solve, Outcome, Position, Solution};
use std::hint::black_box;
use std::time::{Duration, Instant};

/// Established rows of results/all-4piece.log:
/// (signature, positions, edges, win, loss, draw, pwin, ploss,
/// mate max DTM, v4 exact max DTM from docs/hardest.json,
/// shortened mate positions under exact_dtm_all where recorded).
/// The last two are `None` where they are not recorded here.
const ORACLE: &[(
    &str,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    i32,
    Option<i32>,
    Option<usize>,
)] = &[
    ("GGGG", 10_584, 31_628, 4_393, 6_099, 17, 51, 24, 27, Some(35), Some(0)),
    ("SSSP", 405_222, 1_248_693, 189_233, 214_389, 965, 399, 236, 62, Some(61), Some(547)),
    ("SSPP", 529_345, 1_573_186, 249_408, 274_697, 4_091, 787, 362, 49, Some(55), Some(140)),
    ("BGSP", 1_250_695, 3_694_149, 553_657, 691_165, 978, 3_101, 1_794, 48, Some(67), Some(21)),
    ("RRGN", 392_671, 887_091, 131_286, 255_818, 216, 3_527, 1_824, 36, Some(66), Some(9)),
];

fn median_min(mut times: Vec<Duration>) -> (Duration, Duration) {
    times.sort();
    (times[times.len() / 2], times[0])
}

fn fmt(d: Duration) -> String {
    format!("{:.3}ms", d.as_secs_f64() * 1e3)
}

fn main() {
    if std::env::var_os("SH33_THREADS").is_none() {
        std::env::set_var("SH33_THREADS", "1");
    }
    let sigs: Vec<String> = std::env::var("SH33_BENCH_SIGS")
        .unwrap_or_else(|_| "GGGG,SSSP".to_string())
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let reps: usize = std::env::var("SH33_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(3);
    println!(
        "# oracle_bench sigs={} reps={reps} SH33_THREADS={}",
        sigs.join(","),
        std::env::var("SH33_THREADS").unwrap()
    );
    println!("sig,positions,phase,median,min,checksum");

    for sig in &sigs {
        let material = material_from_str(sig).unwrap_or_else(|e| panic!("{sig}: {e}"));
        let oracle = ORACLE.iter().find(|row| row.0 == sig.as_str());
        let (mut t_solve, mut t_exact, mut t_save, mut t_load, mut t_lookup) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut positions = 0usize;
        let mut checksum: u128 = 0;

        for _rep in 0..reps {
            let t = Instant::now();
            let sol = solve(material);
            t_solve.push(t.elapsed());
            positions = sol.len();

            // Oracle verification of the timed solve.
            let (win, loss, graph_draw) = sol.counts();
            let (pwin, ploss, draw) = sol.perpetual_counts();
            assert_eq!(win + loss + graph_draw, sol.len(), "{sig} outcome partition");
            assert_eq!(pwin + ploss + draw, graph_draw, "{sig} perpetual partition");
            if let Some(&(_, pos, edges, w, l, d, pw, pl, mate_max, _, _)) = oracle {
                assert_eq!(sol.len(), pos, "{sig} positions vs log");
                assert_eq!(sol.edges, edges, "{sig} edges vs log");
                assert_eq!((win, loss, draw), (w, l, d), "{sig} counts vs log");
                assert_eq!((pwin, ploss), (pw, pl), "{sig} perpetual counts vs log");
                assert_eq!(sol.max_dtm(), mate_max, "{sig} mate max DTM vs log");
            }

            // Production upgrade-tb path: joint fixed point, not a
            // single perpetual_dtm + exact_dtm round.
            let t = Instant::now();
            let exact = exact_dtm_all(&sol);
            t_exact.push(t.elapsed());
            assert_eq!(exact.len(), sol.len(), "{sig} exact DTM length");
            let mut shortened = 0usize;
            for i in 0..sol.len() {
                match (sol.value[i], sol.perpetual[i]) {
                    (1, _) => {
                        assert!(exact[i] >= 1 && exact[i] % 2 == 1, "{sig} win DTM parity");
                        assert!(exact[i] <= sol.dtm[i], "{sig} win exact <= mate");
                    }
                    (-1, _) => {
                        assert!(exact[i] >= 0 && exact[i] % 2 == 0, "{sig} loss DTM parity");
                        assert!(exact[i] <= sol.dtm[i], "{sig} loss exact <= mate");
                    }
                    (0, 1) => assert!(exact[i] >= 1 && exact[i] % 2 == 1, "{sig} pwin DTM parity"),
                    (0, -1) => assert!(exact[i] >= 0 && exact[i] % 2 == 0, "{sig} ploss DTM parity"),
                    _ => assert_eq!(exact[i], -1, "{sig} genuine draw DTM"),
                }
                if sol.value[i] != 0 && exact[i] < sol.dtm[i] {
                    shortened += 1;
                }
            }
            if let Some(&(_, _, _, _, _, _, _, _, _, _, Some(want))) = oracle {
                assert_eq!(shortened, want, "{sig} shortened mate positions");
            }

            let path = std::env::temp_dir().join(format!(
                "shogi33-oracle-bench-{}-{sig}.tb",
                std::process::id()
            ));
            let t = Instant::now();
            sol.save_compact_v4(&path, &exact).unwrap();
            t_save.push(t.elapsed());
            let bytes = std::fs::metadata(&path).unwrap().len();
            assert_eq!(&std::fs::read(&path).unwrap()[..8], b"SH33C004", "{sig} v4 magic");

            let t = Instant::now();
            let loaded = Solution::load(&path).unwrap();
            t_load.push(t.elapsed());
            std::fs::remove_file(&path).ok();
            assert_eq!(loaded.len(), sol.len(), "{sig} v4 loaded length");
            assert_eq!(
                loaded.counts(),
                (win + pwin, loss + ploss, draw),
                "{sig} v4 counts = mate + perpetual, genuine draws only"
            );
            assert_eq!(loaded.perpetual_counts(), (0, 0, draw), "{sig} v4 has no perpetual codes");
            if let Some(&(_, _, _, _, _, _, _, _, _, Some(v4_max), _)) = oracle {
                assert_eq!(loaded.max_dtm(), v4_max, "{sig} v4 exact max DTM vs hardest.json");
            }

            // Full lookup sweep over every canonical key (builds the
            // lazy index on first lookup, as a cold UI/solver query
            // would), checksum over outcomes.
            let t = Instant::now();
            let mut sum: u128 = bytes as u128;
            for &k in &loaded.keys {
                let pos = Position::from_key(k);
                sum = sum.wrapping_add(match loaded.lookup(&pos) {
                    Some(Outcome::Win(d)) => (d as u128) + 1,
                    Some(Outcome::Loss(d)) => ((d as u128) + 1) << 32,
                    Some(Outcome::Draw) => 1 << 64,
                    other => panic!("{sig} v4 lookup leaked {other:?}"),
                });
            }
            t_lookup.push(t.elapsed());
            checksum = black_box(sum);
        }

        for (phase, times) in [
            ("solve", t_solve),
            ("exact_dtm_all", t_exact),
            ("save_compact_v4", t_save),
            ("load_v4", t_load),
            ("lookup_all", t_lookup),
        ] {
            let (median, min) = median_min(times);
            println!(
                "{sig},{positions},{phase},{},{},{checksum:#x}",
                fmt(median),
                fmt(min)
            );
        }
    }
}

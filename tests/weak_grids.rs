//! Weak and meshed grids: the solver converges up to the analytic collapse point, reports a
//! grid past it as unsolvable, and every outcome of a generated corpus of inverter-heavy urban
//! low-voltage meshes is a balanced solution or an error with a reason.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Line, Load, Node, SequenceParameters, Source};
use gridflow::units::{kv, ohm, va, var, w};
use gridflow::{Error, Grid, Method, Model, Options, StopReason, Symmetry};

/// Source, one line `R + jX`, one constant-power load `k·(P + jQ)`.
fn two_bus(p: f64, q: f64) -> Model {
    Model {
        nodes: vec![Node::new(1, kv(10.0)), Node::new(2, kv(10.0))],
        sources: vec![Source { sk: va(1e30), ..Source::new(10, 1) }],
        lines: vec![Line::with_sequence(
            20,
            1,
            2,
            SequenceParameters {
                r1: ohm(2.0),
                x1: ohm(3.0),
                r0: Some(ohm(6.0)),
                x0: Some(ohm(9.0)),
                ..SequenceParameters::default()
            },
        )],
        loads: vec![Load::new(30, 2, w(p), var(q))],
        ..Model::default()
    }
}

/// The largest scale `k` of the load `P + jQ` (per phase) a line `R + jX` behind `E` carries:
/// `|V₂|⁴ + (2k(PR + QX) − E²)·|V₂|² + k²(P² + Q²)(R² + X²) = 0` has a real root while its
/// discriminant `(2k(PR + QX) − E²)² − 4k²(P² + Q²)|Z|²` is non-negative (Kersting 2017, §2.2;
/// Van Cutsem & Vournas 1998, *Voltage Stability of Electric Power Systems*, §2.3).
fn nose(p: f64, q: f64, r: f64, x: f64, e: f64) -> f64 {
    let a = p * r + q * x;
    let s = (p * p + q * q).sqrt() * (r * r + x * x).sqrt();
    // 2k·a − E² = −2k·s (the low-voltage branch merges with the high one).
    e * e / (2.0 * (a + s))
}

#[test]
fn converges_up_to_the_nose_and_is_unsolvable_past_it() {
    let (p, q) = (1.0e6, 0.3e6);
    let k = nose(p / 3.0, q / 3.0, 2.0, 3.0, 10e3 / 3f64.sqrt());
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        for method in [Method::Auto, Method::Newton] {
            let options = Options { symmetry, method, ..Options::default() };
            let near = Grid::new(two_bus(0.99 * k * p, 0.99 * k * q)).unwrap();
            let sol = near.solve(&options).unwrap_or_else(|e| panic!("{symmetry:?} {method:?} at 99 %: {e}"));
            common::check(&near, &sol);
            let past = Grid::new(two_bus(1.01 * k * p, 1.01 * k * q)).unwrap();
            let error = past.solve(&options).unwrap_err();
            let Error::NotConverged(nc) = &error else { panic!("{error}") };
            let newton = nc.attempts.last().unwrap();
            println!("{symmetry:?} {method:?}: {error}");
            assert_eq!(newton.reason, StopReason::Unsolvable, "{error}");
            let (amperes, node, _) = newton.mismatch.unwrap();
            assert!(amperes > 0.1 && node == 2, "{error}");
            assert!(error.to_string().contains("cannot carry this load"), "{error}");
        }
    }
}

/// A small deterministic generator (`SplitMix64`; Steele, Lea & Flood 2014).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// An urban low-voltage mesh: `rows × cols` street corners joined by cables along every street,
/// fed at its corners by `feeders` 630 kVA Dyn5 transformers from one 10 kV node. Every corner
/// has customers: a constant-power load (single-phase on a drawn phase, or three-phase), a PV
/// inverter under the VDE-AR-N 4105:2026-03 static Q(U) curve and, at every third corner, a
/// second one under P(U). `load` and `pv` scale every customer.
fn mesh(seed: u64, rows: u32, cols: u32, feeders: u32, load: f64, pv: f64) -> String {
    let mut rng = Rng(seed);
    let node = |r: u32, c: u32| 100 + r * cols + c;
    let mut nodes = vec![r#"{"id": 1, "u_rated_v": 10000}"#.to_string()];
    let mut lines = Vec::new();
    let mut loads = Vec::new();
    let mut generators = Vec::new();
    let mut id = 1000;
    for r in 0..rows {
        for c in 0..cols {
            let n = node(r, c);
            nodes.push(format!(r#"{{"id": {n}, "u_rated_v": 400}}"#));
            for (r2, c2) in [(r + 1, c), (r, c + 1)] {
                if r2 >= rows || c2 >= cols {
                    continue;
                }
                // NAYY 4×150 (0.206 + j0.080 Ω/km) or, in a weak street, 4×50 (0.642 + j0.083).
                let (r1, x1) = if rng.below(3) == 0 { (0.642, 0.083) } else { (0.206, 0.080) };
                let km = rng.uniform(0.06, 0.25);
                id += 1;
                lines.push(format!(
                    r#"{{"id": {id}, "from": {n}, "to": {}, "length_m": {}, "i_rated_a": 275,
                      "sequence": {{"r1_ohm": {}, "x1_ohm": {}, "r0_ohm": {}, "x0_ohm": {}}}}}"#,
                    node(r2, c2),
                    km * 1e3,
                    r1 * km,
                    x1 * km,
                    4.0 * r1 * km,
                    3.6 * x1 * km
                ));
            }
            let p = rng.uniform(4e3, 12e3) * load;
            id += 1;
            if rng.below(5) < 3 {
                let phase = ["a", "b", "c"][rng.below(3) as usize];
                loads.push(format!(
                    r#"{{"id": {id}, "node": {n}, "phases": ["{phase}"], "p_w": {p}, "q_var": {}}}"#,
                    0.3 * p
                ));
            } else {
                loads.push(format!(
                    r#"{{"id": {id}, "node": {n}, "p_w": {}, "q_var": {}}}"#,
                    3.0 * p,
                    0.9 * p
                ));
            }
            let g = rng.uniform(6e3, 15e3);
            id += 1;
            // The preset's reactive limit: 0.33 of the rating (cos φ 0.95 at full power).
            generators.push(format!(
                r#"{{"id": {id}, "node": {n}, "p_w": {}, "sn_va": {}, "control":
                  {{"mode": "vde_4105_2026_q_u", "q_max_var": {}, "watt_priority": {}}}}}"#,
                g * pv,
                1.1 * g,
                0.33 * 1.1 * g,
                rng.below(2) == 0
            ));
            if (r * cols + c).is_multiple_of(3) {
                id += 1;
                generators.push(format!(
                    r#"{{"id": {id}, "node": {n}, "p_w": {}, "sn_va": 6000,
                      "control": {{"mode": "p_u", "start_pu": 1.06, "end_pu": 1.10}}}}"#,
                    5e3 * pv
                ));
            }
        }
    }
    let corners = [node(0, 0), node(rows - 1, cols - 1), node(0, cols - 1)];
    let transformers: Vec<String> = corners
        .iter()
        .take(feeders as usize)
        .enumerate()
        .map(|(k, to)| {
            format!(
                r#"{{"id": {}, "from": 1, "to": {to}, "u1_v": 10000, "u2_v": 400, "sn_va": 630000,
                  "uk": 0.06, "pk_w": 6500, "winding_from": "d", "winding_to": "yn", "clock": 5}}"#,
                10 + k
            )
        })
        .collect();
    format!(
        r#"{{"nodes": [{}], "sources": [{{"id": 2, "node": 1}}], "transformers": [{}], "lines": [{}],
           "loads": [{}], "generators": [{}]}}"#,
        nodes.join(","),
        transformers.join(","),
        lines.join(","),
        loads.join(","),
        generators.join(",")
    )
}

/// What became of one operating point.
#[derive(Default)]
struct Tally {
    points: u32,
    fixed_point: u32,
    newton_fallback: u32,
    unsolvable: u32,
    other: u32,
    worst: f64,
}

#[test]
fn weak_meshed_inverter_heavy_grids_balance_or_say_why() {
    // (rows, cols, transformers) of the 12 meshes.
    let shapes = [
        (3, 4, 1),
        (3, 5, 2),
        (4, 4, 2),
        (4, 5, 3),
        (4, 6, 2),
        (5, 5, 3),
        (3, 6, 1),
        (5, 4, 2),
        (4, 4, 1),
        (5, 6, 3),
        (3, 3, 1),
        (6, 5, 2),
    ];
    let loads = [0.2, 0.6, 1.0, 1.6, 2.4];
    let pvs = [0.0, 0.7, 1.4];
    let build = gridflow::FourWire::new(Some(gridflow::model::Impedance::ohm(10.0)));
    let mut t = Tally::default();
    for (g, &(rows, cols, feeders)) in shapes.iter().enumerate() {
        for &load in &loads {
            for &pv in &pvs {
                let text = mesh(2026 + g as u64, rows, cols, feeders, load, pv);
                let grid = Grid::from_json(&text).unwrap().four_wire(&build).unwrap();
                t.points += 1;
                match grid.solve(&Options::default()) {
                    Ok(sol) => {
                        common::check(&grid, &sol);
                        t.worst = t.worst.max(sol.islands().worst());
                        match sol.method() {
                            gridflow::SolveMethod::FixedPoint => t.fixed_point += 1,
                            _ => t.newton_fallback += 1,
                        }
                    }
                    Err(Error::NotConverged(nc)) => {
                        let last = nc.attempts.last().unwrap();
                        assert!(last.mismatch.is_some(), "{nc:?}");
                        if last.reason == StopReason::Unsolvable {
                            // Unsolvable only near the nose: four fifths of the load converge.
                            let lighter = mesh(2026 + g as u64, rows, cols, feeders, 0.8 * load, pv);
                            let lighter = Grid::from_json(&lighter).unwrap().four_wire(&build).unwrap();
                            assert!(lighter.solve(&Options::default()).is_ok(), "mesh {g} at load {load}");
                            t.unsolvable += 1;
                        } else {
                            t.other += 1;
                        }
                    }
                    Err(e) => panic!("mesh {g} at load {load}, PV {pv}: {e}"),
                }
            }
        }
    }
    println!(
        "{} points: {} fixed point, {} Newton after the fixed point, {} unsolvable, {} other failures; \
         worst island mismatch {:.1e}",
        t.points, t.fixed_point, t.newton_fallback, t.unsolvable, t.other, t.worst
    );
    assert_eq!(
        (t.points, t.fixed_point, t.newton_fallback, t.unsolvable, t.other),
        (180, 178, 0, 2, 0),
        "the verification guide publishes these counts"
    );
    assert!(t.worst <= 1e-6);
}

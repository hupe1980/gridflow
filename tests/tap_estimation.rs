//! Tap positions in the state estimate: recovery on a synthetic MV/LV grid, observability,
//! limits, refusals, the bad-data test, and an exhaustive search over positions as the
//! independent check.
#![allow(clippy::disallowed_methods)]

use gridflow::{Error, Estimation, Grid, Options, Symmetry, TapSelection, Terminal};

/// An MV feeder with `taps.len()` MV/LV transformers (20/0.4 kV, tap on the MV side, ±2 steps
/// of 2.5 %), each with two LV nodes and a load at each. `meters`: smart meters at every LV
/// node (voltage, and the power of its load); `measurements` extra JSON measurements.
fn grid_json(taps: &[i32], meters: &[(u32, f64, f64, f64)], extra: &str) -> String {
    let mut nodes = vec![r#"{"id": 1, "u_rated_v": 20000}"#.to_string()];
    let mut lines = Vec::new();
    let mut transformers = Vec::new();
    let mut loads = Vec::new();
    for (k, &pos) in taps.iter().enumerate() {
        let k = k as u32;
        let (mv, lv1, lv2) = (10_000 + k, 20_000 + k, 30_000 + k);
        nodes.push(format!(r#"{{"id": {mv}, "u_rated_v": 20000}}"#));
        nodes.push(format!(r#"{{"id": {lv1}, "u_rated_v": 400}}"#));
        nodes.push(format!(r#"{{"id": {lv2}, "u_rated_v": 400}}"#));
        let from = if k == 0 {
            1
        } else if big(taps.len()) {
            10_000 + (k - 1) / 4
        } else {
            9_999 + k
        };
        lines.push(format!(
            r#"{{"id": {}, "from": {from}, "to": {mv}, "sequence": {{"r1_ohm": 0.4, "x1_ohm": 0.35, "r0_ohm": 1.2, "x0_ohm": 1.0}}}}"#,
            40_000 + k
        ));
        lines.push(format!(
            r#"{{"id": {}, "from": {lv1}, "to": {lv2}, "sequence": {{"r1_ohm": 0.06, "x1_ohm": 0.025, "r0_ohm": 0.24, "x0_ohm": 0.1}}}}"#,
            50_000 + k
        ));
        transformers.push(format!(
            r#"{{"id": {}, "from": {mv}, "to": {lv1}, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
               "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5,
               "tap": {{"side": "from", "pos": {pos}, "min": -2, "max": 2, "size_v": 500}}}}"#,
            60_000 + k
        ));
        for (j, node) in [lv1, lv2].into_iter().enumerate() {
            let p = load(taps.len(), k, j as u32);
            loads.push(format!(
                r#"{{"id": {}, "node": {node}, "p_w": {p}, "q_var": {}}}"#,
                70_000 + 2 * k + j as u32,
                0.2 * p
            ));
        }
    }
    let mut measurements = vec![extra.to_string()];
    for &(node, u, p, q) in meters {
        let load =
            if node >= 30_000 { 70_000 + 2 * (node - 30_000) + 1 } else { 70_000 + 2 * (node - 20_000) };
        measurements.push(format!(
            r#"{{"kind": "voltage", "id": {}, "node": {node}, "u_v": {u}, "sigma_v": 1}}"#,
            100_000 + node
        ));
        measurements.push(format!(
            r#"{{"kind": "power", "id": {}, "element": {load}, "p_w": {p}, "q_var": {q}, "sigma_w": {}}}"#,
            200_000 + node,
            0.02 * p
        ));
    }
    let measurements: Vec<String> = measurements.into_iter().filter(|m| !m.is_empty()).collect();
    format!(
        r#"{{"nodes": [{}], "sources": [{{"id": 10, "node": 1}}], "lines": [{}], "transformers": [{}],
            "loads": [{}], "measurements": [{}]}}"#,
        nodes.join(","),
        lines.join(","),
        transformers.join(","),
        loads.join(","),
        measurements.join(",")
    )
}

/// A large grid branches its MV feeder four ways and loads its LV nodes lightly.
fn big(transformers: usize) -> bool {
    transformers > 100
}

/// The load at LV node `j` behind transformer `k`.
fn load(transformers: usize, k: u32, j: u32) -> f64 {
    let p = 40_000.0 + 9_000.0 * f64::from((k * 7 + j * 3) % 5);
    if big(transformers) { p / 20.0 } else { p }
}

/// Standard normal numbers from a fixed seed (a linear congruential generator and the
/// Box–Muller transform).
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * core::f64::consts::PI * b).cos()
    }
}

/// Measured values of the grid solved at `truth`: (node, phase voltage, load P, load Q) at
/// every LV node with smart-meter noise (1 V, 2 %), and the source voltage (0.2 %).
/// A smart meter: node, phase voltage, load P and Q.
type Meter = (u32, f64, f64, f64);

fn measure(truth: &[i32], seed: u64, skip: &[usize]) -> (Vec<Meter>, String, Vec<(u32, f64)>) {
    let grid = Grid::from_json(&grid_json(truth, &[], "")).unwrap();
    let sol = grid.solve(&Options::default().symmetry(Symmetry::Symmetric)).unwrap();
    let mut noise = Noise(seed);
    let mut meters = Vec::new();
    let mut exact = Vec::new();
    for k in 0..truth.len() as u32 {
        for (j, node) in [20_000 + k, 30_000 + k].into_iter().enumerate() {
            let u = sol.voltage(i64::from(node), Terminal::A).unwrap().norm();
            exact.push((node, u));
            if skip.contains(&(k as usize)) {
                continue;
            }
            let p = load(truth.len(), k, j as u32);
            meters.push((
                node,
                u + noise.normal(),
                p * (1.0 + 0.02 * noise.normal()),
                0.2 * p * (1.0 + 0.02 * noise.normal()),
            ));
        }
    }
    let u0 = sol.voltage(1, Terminal::A).unwrap().norm();
    let source = format!(
        r#"{{"kind": "voltage", "id": 9000, "node": 1, "u_v": {}, "sigma_v": 23}}"#,
        u0 * (1.0 + 0.002 * noise.normal())
    );
    (meters, source, exact)
}

fn all_taps() -> Estimation {
    Estimation::default().taps(TapSelection::All)
}

fn options() -> Options {
    Options::default().symmetry(Symmetry::Symmetric)
}

/// Largest voltage error (V) of an estimate against the truth.
fn error(sol: &gridflow::Solution, exact: &[(u32, f64)]) -> f64 {
    exact
        .iter()
        .map(|&(node, u)| (sol.voltage(i64::from(node), Terminal::A).unwrap().norm() - u).abs())
        .fold(0.0, f64::max)
}

#[test]
fn smart_meters_recover_every_tap() {
    let truth: Vec<i32> = (0..30).map(|k| [-2, 1, 0, 2, -1, 1][k % 6]).collect();
    let given = vec![0; truth.len()];
    let mut correct = 0;
    let mut total = 0;
    for seed in 1..=4 {
        let (meters, source, exact) = measure(&truth, seed, &[]);
        let grid = Grid::from_json(&grid_json(&given, &meters, &source)).unwrap();
        let est = grid.estimate_with(&all_taps(), &options()).unwrap();
        let taps = est.taps();
        assert_eq!(taps.len(), truth.len());
        for (k, &t) in truth.iter().enumerate() {
            let r = taps.row(60_000 + k as i64).unwrap();
            assert!(taps.observable[r], "tap {k}: sigma {}", taps.sigma[r]);
            assert!(taps.sigma[r] < 0.3, "tap {k}: sigma {}", taps.sigma[r]);
            total += 1;
            correct += usize::from(taps.position[r] == t);
        }
        // At the estimated taps the voltage error is at most half that at neutral.
        let fixed = grid.estimate(&options()).unwrap();
        let (with, without) = (error(est.solution(), &exact), error(fixed.solution(), &exact));
        assert!(with <= 0.5 * without, "seed {seed}: {with} V with taps, {without} V at neutral");
    }
    // Every tap of every seed rounds to its true position (the guide says so).
    assert_eq!(correct, total);
}

#[test]
fn a_tap_without_meters_is_unobservable_and_kept() {
    let truth = [2, -1, 1];
    let (meters, source, _) = measure(&truth, 7, &[1]);
    let grid = Grid::from_json(&grid_json(&[0, 0, 0], &meters, &source)).unwrap();
    let obs = grid.observability(&all_taps(), &options()).unwrap();
    assert_eq!(obs.taps, vec![60_001]);
    assert_eq!(obs.sources, Vec::<i64>::new());
    let est = grid.estimate_with(&all_taps(), &options()).unwrap();
    let taps = est.taps();
    let r = taps.row(60_001).unwrap();
    assert!(!taps.observable[r]);
    assert_eq!(taps.position[r], 0);
    assert_eq!(taps.position[taps.row(60_000).unwrap()], 2);
    assert!(taps.at_limit[taps.row(60_000).unwrap()] || taps.estimated[0] < 2.0);
    assert_eq!(taps.position[taps.row(60_002).unwrap()], 1);
    // None asked for: none reported.
    assert!(grid.observability(&Estimation::default(), &options()).unwrap().is_observable());
}

#[test]
fn held_out_meters_inform_no_tap() {
    let truth = [2, -1, 1];
    let (meters, source, _) = measure(&truth, 7, &[]);
    let grid = Grid::from_json(&grid_json(&[0, 0, 0], &meters, &source)).unwrap();
    // The voltages behind transformer 60_001 held out: its tap is undetermined.
    let settings = all_taps().held_out(vec![120_001, 130_001]);
    assert_eq!(grid.observability(&settings, &options()).unwrap().taps, vec![60_001]);
    let est = grid.estimate_with(&settings, &options()).unwrap();
    let taps = est.taps();
    let r = taps.row(60_001).unwrap();
    assert!(!taps.observable[r]);
    assert_eq!(taps.position[r], 0);
    assert_eq!(est.held_out().count, 2);
}

#[test]
fn a_tap_beyond_its_range_stops_at_the_limit() {
    // The truth needs more than the range: +2 is the closest the estimate may come.
    let wide =
        grid_json(&[2], &[], "").replace(r#""max": 2"#, r#""max": 4"#).replace(r#""pos": 2"#, r#""pos": 4"#);
    let sol = Grid::from_json(&wide).unwrap().solve(&options()).unwrap();
    let meters: Vec<Meter> = [(20_000u32, 40_000.0), (30_000, 49_000.0)]
        .into_iter()
        .map(|(n, p)| (n, sol.voltage(i64::from(n), Terminal::A).unwrap().norm(), p, 0.2 * p))
        .collect();
    let u0 = sol.voltage(1, Terminal::A).unwrap().norm();
    let source = format!(r#"{{"kind": "voltage", "id": 9000, "node": 1, "u_v": {u0}, "sigma_v": 23}}"#);
    let grid = Grid::from_json(&grid_json(&[0], &meters, &source)).unwrap();
    let est = grid.estimate_with(&all_taps(), &options()).unwrap();
    let taps = est.taps();
    assert!(taps.at_limit[0], "{taps:?}");
    assert_eq!(taps.position[0], 2);
    assert!((taps.estimated[0] - 2.0).abs() < 1e-6);
}

#[test]
fn transformers_that_do_not_qualify_are_named() {
    let (meters, source, _) = measure(&[0, 0], 3, &[]);
    let flow = r#"{"kind": "power", "id": 9100, "element": 60001, "side": "to", "p_w": 1, "sigma_w": 10}"#;
    let json = grid_json(&[0, 0], &meters, &format!("{source},{flow}")).replacen(
        r#""size_v": 500}"#,
        r#""size_v": 500, "angle_deg": 30}"#,
        1,
    );
    let grid = Grid::from_json(&json).unwrap();
    let Err(Error::Invalid(problems)) = grid.estimate_with(
        &Estimation::default().taps(TapSelection::Only(vec![60_000, 60_001, 40_000])),
        &options(),
    ) else {
        panic!("refused")
    };
    let codes: Vec<&str> = problems.iter().map(|p| p.rule).collect();
    assert_eq!(codes, ["phase_shifter", "measured_flow", "unknown_transformer"]);
    // The default selection skips them.
    let est = grid.estimate_with(&all_taps(), &options()).unwrap();
    assert!(est.taps().is_empty());
}

#[test]
fn parallel_transformers_share_one_observable_sum() {
    // Two transformers between the same MV and LV nodes: only the sum of their taps shows.
    let (meters, source, _) = measure(&[1], 5, &[]);
    let json = grid_json(&[0], &meters, &source).replace(
        r#""transformers": ["#,
        r#""transformers": [{"id": 69999, "from": 10000, "to": 20000, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
           "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5,
           "tap": {"side": "from", "pos": 0, "min": -2, "max": 2, "size_v": 500}},"#,
    );
    let grid = Grid::from_json(&json).unwrap();
    let mut taps = grid.observability(&all_taps(), &options()).unwrap().taps;
    taps.sort_unstable();
    assert_eq!(taps, vec![60_000, 69_999]);
}

#[test]
fn the_estimate_finds_the_best_combination_of_positions() {
    // Exhaustive search: the fixed-tap estimate at every combination; the least J wins.
    let truth = [1, -2];
    let (meters, source, _) = measure(&truth, 11, &[]);
    let grid = Grid::from_json(&grid_json(&[0, 0], &meters, &source)).unwrap();
    let est = grid.estimate_with(&all_taps(), &options()).unwrap();
    let mut best = (f64::INFINITY, [0, 0]);
    for a in -2..=2 {
        for b in -2..=2 {
            let j = Grid::from_json(&grid_json(&[a, b], &meters, &source))
                .unwrap()
                .estimate(&options())
                .unwrap()
                .objective();
            if j < best.0 {
                best = (j, [a, b]);
            }
        }
    }
    assert_eq!(est.taps().position, best.1.to_vec());
    assert!((est.objective() - best.0).abs() < 1e-6 * best.0);
}

#[test]
fn bad_data_is_detected_and_left_to_the_caller() {
    let truth = [1, 0];
    let (mut meters, source, _) = measure(&truth, 13, &[]);
    let clean = Grid::from_json(&grid_json(&truth, &meters, &source)).unwrap().estimate(&options()).unwrap();
    let test = clean.bad_data(0.99);
    assert!(!test.detected, "{test:?}");
    assert!(test.threshold > 0.0 && test.degrees_of_freedom > 0);
    meters[1].1 += 15.0; // 15 σ on one voltage
    let grid = Grid::from_json(&grid_json(&truth, &meters, &source)).unwrap();
    let est = grid.estimate(&options()).unwrap();
    let test = est.bad_data(0.99);
    assert!(test.detected, "{test:?}");
    let (row, normalized) = test.worst.unwrap();
    assert_eq!(est.measurements().id[row], i64::from(100_000 + meters[1].0));
    assert!(normalized.abs() > 3.0);
    assert_eq!(est.measurements().len(), clean.measurements().len());
}

#[test]
fn an_asymmetric_estimate_recovers_the_taps_too() {
    let truth = [2, -1, 1];
    let (meters, source, exact) = measure(&truth, 17, &[]);
    let grid = Grid::from_json(&grid_json(&[0, 0, 0], &meters, &source)).unwrap();
    let est = grid.estimate_with(&all_taps(), &Options::default().symmetry(Symmetry::Asymmetric)).unwrap();
    assert_eq!(est.taps().position, truth.to_vec());
    assert!(error(est.solution(), &exact) < 2.0);
}

/// On a grid of 10,000 nodes (3,333 transformers): every tap but one rounds to its true
/// position, the figure the guide and the README state.
#[test]
fn three_thousand_taps_all_but_one_recovered() {
    let truth: Vec<i32> = (0..3333).map(|k| [-2, 1, 0, 2, -1, 1][k % 6]).collect();
    let (meters, source, _) = measure(&truth, 1, &[]);
    let grid = Grid::from_json(&grid_json(&vec![0; truth.len()], &meters, &source)).unwrap();
    let est = grid.estimate_with(&all_taps(), &options()).unwrap();
    let wrong = est.taps().position.iter().zip(&truth).filter(|(a, b)| a != b).count();
    assert_eq!(wrong, 1, "{wrong} of {} wrong", truth.len());
}

/// The tap estimate against the fixed-tap one on the grid above.
/// `cargo test --release --test tap_estimation -- --ignored --nocapture`.
#[test]
#[ignore = "timing; run in release"]
fn timing() {
    let truth: Vec<i32> = (0..3333).map(|k| [-2, 1, 0, 2, -1, 1][k % 6]).collect();
    let (meters, source, _) = measure(&truth, 1, &[]);
    let grid = Grid::from_json(&grid_json(&vec![0; truth.len()], &meters, &source)).unwrap();
    let best = |f: &dyn Fn()| {
        (0..if std::env::var("REPEAT").is_ok() { 60 } else { 3 })
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let fixed = best(&|| {
        grid.estimate(&options()).unwrap();
    });
    let json = grid_json(&vec![0; truth.len()], &meters, &source);
    let cold = best(&|| {
        Grid::from_json(&json).unwrap().estimate(&options()).unwrap();
    });
    let parse = best(&|| {
        Grid::from_json(&json).unwrap();
    });
    let wrong = std::cell::Cell::new(0);
    let taps = best(&|| {
        let est = grid.estimate_with(&all_taps(), &options()).unwrap();
        wrong.set(est.taps().position.iter().zip(&truth).filter(|(a, b)| a != b).count());
    });
    let held: Vec<i64> = (0..100).map(|k| 100_000 + 20_000 + i64::from(k) * 30).collect();
    let settings = Estimation::default().held_out(held);
    let held_out = best(&|| {
        grid.estimate_with(&settings, &options()).unwrap();
    });
    println!("held-out 100 meters {held_out:.3} s against {fixed:.3} s ({:.2}×)", held_out / fixed);
    println!("first fixed-tap estimate {:.3} s", cold - parse);
    println!(
        "fixed taps {fixed:.3} s, estimated taps {taps:.3} s ({:.2}×), {} of {} wrong",
        taps / fixed,
        wrong.get(),
        truth.len()
    );
}

#[test]
fn a_tap_is_as_certain_as_the_meters_behind_it() {
    let (meters, source, _) = measure(&[1], 19, &[]);
    let sigma = |meter_sigma: f64| {
        let json = grid_json(&[0], &meters, &source)
            .replace(r#""sigma_v": 1}"#, &format!(r#""sigma_v": {meter_sigma}}}"#));
        Grid::from_json(&json).unwrap().estimate_with(&all_taps(), &options()).unwrap().taps().sigma[0]
    };
    let (fine, coarse) = (sigma(1.0), sigma(4.0));
    assert!(fine < 0.2 && coarse > 2.0 * fine, "{fine} vs {coarse}");
}

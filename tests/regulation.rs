//! Tap regulators: on-load tap changers keeping a controlled voltage in a band.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Measurement, Model, PowerSpec, Regulator, Side};
use gridflow::units::{ohm, v as volts};
use gridflow::{Batch, Error, Grid, Options, Profile, RegulatorState, Solution, Symmetry, Taps, Terminal};

/// 10 kV/0.4 kV Dyn5 with a ±5 × 10 V tap on the LV side, a 0.1 Ω cable and 150 kW at its
/// end; at the given position the LV busbar is near 418 V.
fn grid(tap: &str, regulators: &str) -> Model {
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}}, {{"id": 2, "u_rated_v": 400}}, {{"id": 3, "u_rated_v": 400}}],
        "sources": [{{"id": 20, "node": 1, "sk_va": 1e9}}],
        "transformers": [{{"id": 10, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 420, "sn_va": 630000,
          "uk": 0.04, "pk_w": 6000, "winding_from": "d", "winding_to": "yn", "clock": 5,
          "tap": {tap}}}],
        "lines": [{{"id": 11, "from": 2, "to": 3,
          "sequence": {{"r1_ohm": 0.1, "x1_ohm": 0.05, "r0_ohm": 0.4, "x0_ohm": 0.2}}}}],
        "loads": [{{"id": 30, "node": 3, "p_w": 150000, "q_var": 20000}}],
        "regulators": [{regulators}]}}"#
    );
    serde_json::from_str(&text).unwrap()
}

const TAP: &str = r#"{"side": "to", "pos": 0, "min": -5, "max": 5, "size_v": 10}"#;

fn tap_at(pos: i32) -> String {
    format!(r#"{{"side": "to", "pos": {pos}, "min": -5, "max": 5, "size_v": 10}}"#)
}

fn regulator(u_set: f64, u_band: f64) -> String {
    format!(r#"{{"id": 40, "transformer": 10, "u_set_v": {u_set}, "u_band_v": {u_band}}}"#)
}

fn solve(model: Model, options: &Options) -> Solution {
    let grid = Grid::new(model).unwrap();
    let sol = grid.solve(options).unwrap();
    common::check(&grid, &sol);
    sol
}

/// Line-to-line voltage magnitude at a node (positive sequence of the phases).
fn u_ll(sol: &Solution, node: i64) -> f64 {
    let n = sol.nodes();
    let a = num_complex::Complex64::from_polar(1.0, 2.0 * std::f64::consts::FRAC_PI_3);
    let mut u1 = num_complex::Complex64::new(0.0, 0.0);
    let mut phases = 0;
    for r in 0..n.len() {
        if n.node[r] != node {
            continue;
        }
        let rot = match n.terminal[r] {
            Terminal::A => num_complex::Complex64::new(1.0, 0.0),
            Terminal::B => a,
            Terminal::C => a * a,
            Terminal::N => continue,
        };
        u1 += rot * n.voltage[r];
        phases += 1;
    }
    if phases > 1 {
        u1 /= 3.0;
    }
    3f64.sqrt() * u1.norm()
}

fn assert_same_voltages(a: &Solution, b: &Solution, rel: f64) {
    let (x, y) = (a.nodes(), b.nodes());
    assert_eq!(x.len(), y.len());
    for r in 0..x.len() {
        let tol = rel * x.base[r].max(1.0);
        assert!((x.voltage[r] - y.voltage[r]).norm() <= tol, "node {} differs", x.node[r]);
    }
}

#[test]
fn a_regulator_brings_the_busbar_into_its_band_and_equals_a_plain_solve_at_that_tap() {
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        let options = Options::default().symmetry(symmetry);
        let sol = solve(grid(TAP, &regulator(400.0, 10.0)), &options);
        let r = sol.regulators();
        assert_eq!(r.len(), 1);
        assert_eq!(r.tap[0], -2, "{symmetry:?}");
        assert_eq!(r.state[0], RegulatorState::InBand);
        assert!((395.0..=405.0).contains(&r.u_control[0]));
        assert!((r.u_control[0] - u_ll(&sol, 2)).abs() < 1e-6);
        let plain = solve(grid(&tap_at(-2), ""), &options);
        assert_same_voltages(&sol, &plain, 1e-9);
    }
}

#[test]
fn a_band_narrower_than_a_step_keeps_the_closer_position() {
    // −2 gives about 398.2 V and −1 about 408.2 V: 403 lies between, closer to −2.
    let sol = solve(grid(TAP, &regulator(403.0, 2.0)), &Options::default());
    let r = sol.regulators();
    assert_eq!(r.tap[0], -2);
    assert_eq!(r.state[0], RegulatorState::Outside);
    let sol = solve(grid(&tap_at(-5), &regulator(403.5, 2.0)), &Options::default());
    assert_eq!(sol.regulators().tap[0], -1);
}

#[test]
fn an_unreachable_band_ends_at_the_limit() {
    for (set, tap) in [(300.0, -5), (500.0, 5)] {
        let sol = solve(grid(TAP, &regulator(set, 10.0)), &Options::default());
        let r = sol.regulators();
        assert_eq!(r.tap[0], tap);
        assert_eq!(r.state[0], RegulatorState::AtLimit);
    }
}

#[test]
fn hold_and_a_switched_off_regulator_keep_the_given_tap() {
    let plain = solve(grid(TAP, ""), &Options::default());
    let held = solve(grid(TAP, &regulator(400.0, 10.0)), &Options::default().taps(Taps::Hold));
    assert_same_voltages(&held, &plain, 0.0);
    let r = held.regulators();
    assert_eq!((r.tap[0], r.state[0]), (0, RegulatorState::Outside));
    assert!((r.u_control[0] - u_ll(&held, 2)).abs() < 1e-6);
    let off = r#"{"id": 40, "transformer": 10, "status": false, "u_set_v": 400, "u_band_v": 10}"#;
    let sol = solve(grid(TAP, off), &Options::default());
    assert_same_voltages(&sol, &plain, 0.0);
    let r = sol.regulators();
    assert_eq!((r.tap[0], r.state[0]), (0, RegulatorState::Off));
    assert!(r.u_control[0].is_nan());
}

#[test]
fn line_drop_compensation_regulates_the_voltage_behind_its_impedance() {
    let reg =
        r#"{"id": 40, "transformer": 10, "u_set_v": 400, "u_band_v": 10, "r_ohm": 0.01, "x_ohm": 0.005}"#;
    let sol = solve(grid(TAP, reg), &Options::default());
    let r = sol.regulators();
    assert_eq!(r.tap[0], -1);
    // √3·|U − I·Z| from the node voltage and the current leaving the transformer.
    let n = sol.nodes();
    let row = (0..n.len()).find(|&k| n.node[k] == 2 && n.terminal[k] == Terminal::A).unwrap();
    let c = sol.conductors();
    let cur = (0..c.len())
        .find(|&k| c.id[k] == 10 && c.side[k] == Side::To && c.terminal[k] == Terminal::A)
        .map(|k| -c.current[k])
        .unwrap();
    let z = num_complex::Complex64::new(0.01, 0.005);
    let expected = 3f64.sqrt() * (n.voltage[row] - cur * z).norm();
    assert!((r.u_control[0] - expected).abs() < 1e-6, "{} vs {expected}", r.u_control[0]);
    assert!((395.0..=405.0).contains(&expected));
}

#[test]
fn lowest_and_highest_pick_the_extremes_of_the_band() {
    // ±15 V around 400: −3, −2 and −1 lie in the band.
    let all: Vec<(i32, f64)> =
        (-5..=5).map(|p| (p, u_ll(&solve(grid(&tap_at(p), ""), &Options::default()), 2))).collect();
    let in_band: Vec<i32> =
        all.iter().filter(|(_, u)| (385.0..=415.0).contains(u)).map(|&(p, _)| p).collect();
    assert_eq!(in_band, vec![-3, -2, -1]);
    for (taps, expected) in [(Taps::Lowest, -3), (Taps::Highest, -1), (Taps::Band, -1)] {
        for start in [-5, 0, 5] {
            let sol = solve(grid(&tap_at(start), &regulator(400.0, 30.0)), &Options::default().taps(taps));
            let want = if taps == Taps::Band && start == -5 { -3 } else { expected };
            assert_eq!(sol.regulators().tap[0], want, "{taps:?} from {start}");
            assert_eq!(sol.regulators().state[0], RegulatorState::InBand);
        }
    }
}

#[test]
fn a_reversed_tap_range_counts_positions_downwards() {
    let reversed = r#"{"side": "to", "pos": -1, "min": 5, "max": -5, "size_v": 10}"#;
    let a = solve(grid(reversed, ""), &Options::default());
    let b = solve(grid(&tap_at(1), ""), &Options::default());
    assert_same_voltages(&a, &b, 1e-12);
    let reg = solve(
        grid(r#"{"side": "to", "pos": 0, "min": 5, "max": -5, "size_v": 10}"#, &regulator(400.0, 10.0)),
        &Options::default(),
    );
    assert_eq!(reg.regulators().tap[0], 2);
}

/// 110 kV → 10 kV (tap on the HV side, regulated) → 0.4 kV (tap on the LV side, regulated).
fn cascade() -> Model {
    let text = r#"{"nodes": [{"id": 1, "u_rated_v": 110000}, {"id": 2, "u_rated_v": 10000},
        {"id": 3, "u_rated_v": 10000}, {"id": 4, "u_rated_v": 400}, {"id": 5, "u_rated_v": 400}],
      "sources": [{"id": 20, "node": 1, "u_ref_pu": 1.03, "sk_va": 3e9}],
      "transformers": [
        {"id": 10, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 10500, "sn_va": 40e6, "uk": 0.12, "pk_w": 150000,
         "winding_from": "yn", "winding_to": "d", "clock": 5,
         "tap": {"side": "from", "pos": 0, "min": -9, "max": 9, "size_v": 1650}},
        {"id": 12, "from": 3, "to": 4, "u1_v": 10000, "u2_v": 420, "sn_va": 630000, "uk": 0.04, "pk_w": 6000,
         "winding_from": "d", "winding_to": "yn", "clock": 5,
         "tap": {"side": "to", "pos": 0, "min": -4, "max": 4, "size_v": 10}}],
      "lines": [
        {"id": 11, "from": 2, "to": 3, "sequence": {"r1_ohm": 1.2, "x1_ohm": 1.0, "r0_ohm": 3.6, "x0_ohm": 3.0}},
        {"id": 13, "from": 4, "to": 5, "sequence": {"r1_ohm": 0.1, "x1_ohm": 0.05, "r0_ohm": 0.4, "x0_ohm": 0.2}}],
      "loads": [{"id": 30, "node": 3, "p_w": 8e6, "q_var": 2e6}, {"id": 31, "node": 5, "p_w": 150000, "q_var": 20000}],
      "regulators": [
        {"id": 41, "transformer": 12, "u_set_v": 400, "u_band_v": 10},
        {"id": 40, "transformer": 10, "u_set_v": 10300, "u_band_v": 300}]}"#;
    serde_json::from_str(text).unwrap()
}

#[test]
fn cascaded_regulators_settle_from_the_source_outward() {
    let sol = solve(cascade(), &Options::default());
    let r = sol.regulators();
    assert_eq!(r.id, vec![41, 40]);
    assert!(r.state.iter().all(|&s| s == RegulatorState::InBand), "{r:?}");
    assert!((r.u_control[1] - u_ll(&sol, 2)).abs() < 1e-6);
    // The result is the plain power flow at the reported positions.
    let mut plain = cascade();
    plain.regulators.clear();
    plain.transformers[0].tap.as_mut().unwrap().pos = r.tap[1];
    plain.transformers[1].tap.as_mut().unwrap().pos = r.tap[0];
    assert_same_voltages(&sol, &solve(plain, &Options::default()), 1e-9);
}

#[test]
fn a_regulated_batch_equals_its_single_solves() {
    let n = 48;
    let mv: Vec<f64> = (0..n).map(|k| 1e6 + 1.2e5 * k as f64).collect();
    let lv: Vec<f64> = (0..n).map(|k| 260_000.0 * ((k * 7) % n) as f64 / n as f64).collect();
    let batch = Batch::new(n).load(Profile::new(30).p_w(mv.clone())).load(Profile::new(31).p_w(lv.clone()));
    let grid = Grid::new(cascade()).unwrap();
    let one = grid.solve_batch(batch.clone(), &Options { threads: Some(1), ..Options::default() }).unwrap();
    for (start, part) in grid.solve_batch_chunks(batch.clone(), &Options::default(), 7).unwrap() {
        for k in 0..part.len() {
            assert_eq!(part.regulators(k), one.regulators(start + k));
        }
    }
    let four = grid.solve_batch(batch, &Options { threads: Some(4), ..Options::default() }).unwrap();
    assert_eq!(one.failed(), 0);
    let mut vectors = std::collections::HashSet::new();
    for k in 0..n {
        assert_eq!(one.taps(k), four.taps(k));
        vectors.insert(one.taps(k).unwrap().to_vec());
        let mut model = cascade();
        model.loads[0].p = PowerSpec::Total(mv[k]);
        model.loads[1].p = PowerSpec::Total(lv[k]);
        let single = solve(model, &Options::default());
        let from_batch = one.solution(k).unwrap();
        assert_eq!(single.regulators().tap, from_batch.regulators().tap, "scenario {k}");
        assert_eq!(single.regulators().state, from_batch.regulators().state);
        assert_same_voltages(&single, &from_batch, 1e-7);
    }
    assert!(vectors.len() >= 4, "only {} position vectors", vectors.len());
    // Flows use each scenario's own taps.
    let projected = one.loadings();
    let flows = one.flows();
    assert_eq!(projected.id, flows.branch_id);
    for (a, b) in projected.loading.iter().zip(&flows.loading) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    let rows = flows.branch_id.len();
    for k in [0, n / 2, n - 1] {
        let b = one.solution(k).unwrap();
        let t = b.branches();
        for r in 0..rows {
            assert!((flows.p_from[k * rows + r] - t.p_from[r]).abs() < 1e-6 * t.p_from[r].abs().max(1.0));
        }
    }
}

#[test]
fn a_failing_scenario_fails_alone() {
    let batch = Batch::new(3).load(Profile::new(30).p_w(vec![1e5, 5e7, 2e5]));
    let sol = Grid::new(grid(TAP, &regulator(400.0, 10.0)))
        .unwrap()
        .solve_batch(batch, &Options::default())
        .unwrap();
    assert!(sol.ok(0) && sol.ok(2));
    assert!(!sol.ok(1));
    assert!(sol.taps(1).is_none());
    assert_eq!(sol.error(1).unwrap().kind(), "not_converged");
}

#[test]
fn an_estimate_takes_the_taps_as_given() {
    let mut model = grid(TAP, &regulator(400.0, 10.0));
    model.measurements.push(Measurement::voltage(50, 1, volts(10000.0 / 3f64.sqrt()), volts(10.0)));
    let est = Grid::new(model).unwrap().estimate(&Options::default()).unwrap();
    assert!(est.solution().regulators().is_empty());
    let held = solve(grid(TAP, ""), &Options::default());
    assert!((u_ll(est.solution(), 2) - u_ll(&held, 2)).abs() < 8.0);
}

#[test]
fn regulators_round_trip_through_the_json_format() {
    let reg =
        Regulator::new(40, 10, volts(400.0), volts(10.0)).side(Side::To).compensation(ohm(0.01), ohm(0.0));
    let mut model = grid(TAP, "");
    model.regulators.push(reg);
    let grid = Grid::new(model).unwrap();
    let again = Grid::from_json(&grid.to_json()).unwrap();
    assert_eq!(again.model().regulators, vec![reg]);
}

#[test]
fn regulator_errors_name_the_regulators() {
    let e = Error::Regulation { regulators: vec![40, 41], message: "x".into() };
    assert_eq!(e.kind(), "regulation");
    assert!(e.to_string().contains("40, 41"));
}

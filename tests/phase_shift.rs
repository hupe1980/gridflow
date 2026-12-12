//! Phase shifts on top of the clock number and taps that add voltage at an angle.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::Measurement;
use gridflow::units::{v, var, w};
use gridflow::{
    Complex64 as C, ElementKind, Grid, Method, Options, SensitivityOptions, ShortCircuitOptions, Solution,
    Symmetry, Terminal,
};
use serde_json::{Value, json};
use std::f64::consts::PI;

fn phases(sol: &Solution, node: i64) -> [C; 3] {
    Terminal::PHASES.map(|t| sol.voltage(node, t).unwrap())
}

/// Zero, positive and negative sequence (Fortescue 1918).
fn sequences(v: [C; 3]) -> [C; 3] {
    let a = C::from_polar(1.0, 2.0 * PI / 3.0);
    [
        (v[0] + v[1] + v[2]) / 3.0,
        (v[0] + a * v[1] + a * a * v[2]) / 3.0,
        (v[0] + a * a * v[1] + a * v[2]) / 3.0,
    ]
}

fn solve(model: &Value, symmetry: Symmetry) -> Solution {
    let grid = Grid::from_json(&model.to_string()).unwrap_or_else(|e| panic!("{e}: {model}"));
    // Delta-delta leaves the common mode to a weak reference, where rounding ends near 1e-10.
    let options = Options { symmetry, tolerance: 1e-9, method: Method::Newton, ..Options::default() };
    let sol = grid.solve(&options).unwrap();
    common::check(&grid, &sol);
    sol
}

/// A source, a line, a transformer and loads on its side 2: balanced or one per phase.
fn grid(windings: (&str, &str), clock: i32, change: &Value, balanced: bool) -> Value {
    let mut transformer = json!({"id": 30, "from": 2, "to": 3, "u1_v": 10e3, "u2_v": 400.0,
        "sn_va": 4e5, "uk": 0.04, "pk_w": 4600.0, "i0": 0.005, "p0_w": 600.0,
        "winding_from": windings.0, "winding_to": windings.1, "clock": clock});
    for (k, v) in change.as_object().unwrap() {
        transformer[k] = v.clone();
    }
    let loads = if balanced {
        json!([{"id": 40, "node": 3, "connection": "delta", "p_w": 2e5, "q_var": 5e4}])
    } else {
        json!([{"id": 40, "node": 3, "connection": "delta", "p_w": [9e4, 2e4, 5e4], "q_var": [1e4, 0.0, 3e4]}])
    };
    json!({
        "nodes": [{"id": 1, "u_rated_v": 10e3}, {"id": 2, "u_rated_v": 10e3}, {"id": 3, "u_rated_v": 400.0}],
        "sources": [{"id": 10, "node": 1, "sk_va": 1e8}],
        "lines": [{"id": 20, "from": 1, "to": 2, "sequence":
            {"r1_ohm": 0.5, "x1_ohm": 0.4, "r0_ohm": 2.0, "x0_ohm": 1.6, "c1_f": 1e-7, "c0_f": 1e-7}}],
        "transformers": [transformer],
        "loads": loads,
    })
}

const WINDINGS: [(&str, &str, i32); 8] = [
    ("yn", "yn", 0),
    ("y", "yn", 6),
    ("d", "d", 2),
    ("d", "yn", 5),
    ("yn", "d", 1),
    ("y", "zn", 5),
    ("d", "zn", 0),
    ("zn", "y", 11),
];

/// A balanced grid behind a shift is the same grid turned, with any windings and symmetry.
#[test]
fn a_shift_turns_a_balanced_grid() {
    for (w1, w2, clock) in WINDINGS {
        for steps in [1, 2, -3, 4, 6] {
            let w = (w1, w2);
            let shifted = grid(w, clock, &json!({"shift_deg": 30 * steps}), true);
            for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
                let (a, b) = (solve(&shifted, symmetry), solve(&grid(w, clock, &json!({}), true), symmetry));
                let turn = C::from_polar(1.0, -f64::from(steps) * PI / 6.0);
                let (va, vb) = (a.voltage(3, Terminal::A).unwrap(), b.voltage(3, Terminal::A).unwrap());
                let off = (va - vb * turn).norm() / 231.0;
                assert!(off < 1e-9, "{w:?}{clock} {steps} {symmetry:?}: {off:e}");
            }
        }
    }
}

/// 60 degrees are two clock numbers, in unbalanced grids too. Positive and negative sequence
/// are compared: the winding of a star reversed for an odd multiple also reverses its zero
/// sequence, which a phase shift does not.
#[test]
fn unbalanced_grids_agree_with_the_equivalent_clock_number() {
    for (w1, w2, clock) in WINDINGS {
        for steps in [2, -2, 4, 6] {
            let w = (w1, w2);
            let a = solve(&grid(w, clock, &json!({"shift_deg": 30 * steps}), false), Symmetry::Asymmetric);
            let b = solve(&grid(w, (clock + steps).rem_euclid(12), &json!({}), false), Symmetry::Asymmetric);
            for node in [2, 3] {
                let (va, vb) = (phases(&a, node), phases(&b, node));
                let base = if node == 2 { 5773.0 } else { 231.0 };
                for (x, y) in sequences(va).iter().zip(sequences(vb)).skip(1) {
                    let off = (x - y).norm() / base;
                    assert!(off < 1e-9, "{w:?}{clock} {steps} node {node}: {off:e}");
                }
            }
        }
    }
}

/// Behind a shift of any angle, positive and negative sequence are turned by it in opposite
/// directions; nothing else changes.
#[test]
fn the_negative_sequence_turns_the_other_way() {
    for (w1, w2, clock) in WINDINGS {
        for shift in [7.3f64, -41.0, 133.0] {
            let mut plain = grid((w1, w2), clock, &json!({}), true);
            let mut turned = grid((w1, w2), clock, &json!({"shift_deg": shift}), true);
            // The unbalance comes from side 1, so it is the same with and without the shift.
            for m in [&mut plain, &mut turned] {
                m["loads"] = json!([
                    {"id": 40, "node": 3, "connection": "delta", "p_w": 2e5, "q_var": 5e4, "model": "impedance"},
                    {"id": 41, "node": 2, "connection": "delta", "p_w": [9e5, 0.0, 2e5], "q_var": [0.0, 1e5, 0.0], "model": "impedance"}]);
            }
            let (p, t) = (solve(&plain, Symmetry::Asymmetric), solve(&turned, Symmetry::Asymmetric));
            let (p, t) = (sequences(phases(&p, 3)), sequences(phases(&t, 3)));
            let turn = C::from_polar(1.0, -shift.to_radians());
            assert!(p[2].norm() > 0.1, "{}", p[2].norm());
            assert!((t[1] - p[1] * turn).norm() / 231.0 < 1e-9);
            assert!((t[2] - p[2] * turn.conj()).norm() / 231.0 < 1e-9);
        }
    }
}

/// A tap with an angle is a ratio and a shift: `1 + k·e^{jα}`, on side 1 and, the other way
/// round, on side 2.
#[test]
fn a_tap_with_an_angle_is_a_ratio_and_a_shift() {
    for (side, u, sign) in [("from", "u1_v", 1.0), ("to", "u2_v", -1.0)] {
        let rated = if side == "from" { 10e3 } else { 400.0 };
        for angle in [90.0, 60.0, -120.0, 180.0] {
            let t = 1.0 + C::from_polar(0.06, f64::to_radians(angle));
            let tap = json!({"tap": {"side": side, "pos": -3, "min": 5, "max": -5,
                "size_v": 0.02 * rated, "angle_deg": angle}});
            let mut same = json!({"shift_deg": sign * t.arg().to_degrees()});
            same[u] = json!(t.norm() * rated);
            for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
                let a = solve(&grid(("d", "yn"), 5, &tap, true), symmetry);
                let b = solve(&grid(("d", "yn"), 5, &same, true), symmetry);
                for node in [2, 3] {
                    let d = a.voltage(node, Terminal::A).unwrap() - b.voltage(node, Terminal::A).unwrap();
                    assert!(d.norm() < 1e-7, "{side} {angle} {symmetry:?}: {d}");
                }
            }
        }
    }
}

/// `OpenDSS` oracle: phase shifters built from single-phase transformers in one of two parallel
/// paths, unbalanced loads (`oracle/phase_shift.py`).
#[test]
fn phase_shifters_agree_with_opendss() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle");
    for angle in [90, 60] {
        let read = |end: &str| -> Value {
            let path = dir.join(format!("phase_shift_{angle}.{end}.json"));
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        let sol = solve(&read("gridflow"), Symmetry::Asymmetric);
        let answer = read("dss");
        let mut dv = 0.0f64;
        for node in [1, 2, 3] {
            for (k, ours) in phases(&sol, node).into_iter().enumerate() {
                let v = &answer["nodes"][node.to_string()][k];
                dv = dv.max((ours - C::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap())).norm());
            }
        }
        let dv = dv / (10e3 / 3f64.sqrt());
        println!("phase_shift_{angle} dv {dv:.2e}");
        assert!(dv < 1e-6, "{angle}: {dv:e} pu");
    }
}

/// Faults, estimation and sensitivities use the same transformer: 60 degrees more are two
/// clock numbers more in each.
#[test]
fn every_calculation_applies_the_shift() {
    let build = |clock: i32, shift: f64| {
        let mut model = grid(("d", "yn"), clock, &json!({"shift_deg": shift}), false);
        model["loads"] = json!([
            {"id": 40, "node": 3, "p_w": [9e4, 2e4, 5e4], "q_var": [1e4, 0.0, 3e4]},
            {"id": 41, "node": 2, "connection": "delta", "p_w": 3e5, "q_var": 1e5}]);
        // A second way round, so that the shift decides how the power divides.
        let mut second = model["transformers"][0].clone();
        second["id"] = json!(31);
        second["clock"] = json!(7);
        second["shift_deg"] = json!(1.5);
        model["transformers"].as_array_mut().unwrap().push(second);
        model
    };
    let close = |what: &str, a: &[f64], b: &[f64]| {
        let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(scale > 0.0 && a.len() == b.len(), "{what}");
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-7 * scale, "{what}: {x} {y}");
        }
    };
    let options = Options { symmetry: Symmetry::Asymmetric, tolerance: 1e-11, ..Options::default() };
    let results = |model: &Value| {
        let grid = Grid::from_json(&model.to_string()).unwrap();
        let sol = grid.solve(&options).unwrap();
        let faults = grid.short_circuit(&ShortCircuitOptions::default()).unwrap();
        let sensitivities =
            grid.sensitivities(&SensitivityOptions { solve: options, ..Default::default() }).unwrap();
        // The estimate from exact measurements is the power flow itself.
        let mut measured = grid.model().clone();
        for (id, t) in (100..).zip(Terminal::PHASES) {
            let u = v(sol.voltage(2, t).unwrap().norm());
            measured.measurements.push(Measurement::voltage(id, 2, u, v(1.0)).terminal(t));
        }
        let c = sol.connections();
        for k in (0..c.len()).filter(|&k| c.kind[k] == ElementKind::Load) {
            let power = Measurement::power(200 + k as i64, c.id[k], w(c.p[k]), w(10.0));
            measured.measurements.push(power.q(var(c.q[k])).terminal(c.terminal[k]));
        }
        let estimate = Grid::new(measured).unwrap().estimate(&options).unwrap();
        for node in [2, 3] {
            for (x, y) in phases(estimate.solution(), node).iter().zip(phases(&sol, node)) {
                assert!((x - y).norm() < 1e-6 * y.norm(), "estimate at node {node}: {x} {y}");
            }
        }
        (sol.branches().p_from.clone(), faults.ik, sensitivities)
    };
    let (a, b) = (results(&build(5, 60.0)), results(&build(7, 0.0)));
    close("flows", &a.0, &b.0);
    close("faults", &a.1, &b.1);
    close("du/dP", &a.2.du_dp, &b.2.du_dp);
    close("du/dQ", &a.2.du_dq, &b.2.du_dq);
    // The shift of the second transformer moves power round the loop.
    assert!((a.0[1] - a.0[2]).abs() > 0.1 * a.0[1].abs(), "{:?}", a.0);
}

/// Both fields are left out of the JSON when they are zero.
#[test]
fn grids_without_a_shift_are_written_as_before() {
    let tap = json!({"tap": {"side": "to", "pos": 1, "min": -2, "max": 2, "size_v": 10}});
    let text = Grid::from_json(&grid(("d", "yn"), 5, &tap, true).to_string()).unwrap().to_json();
    assert!(!text.contains("shift_deg") && !text.contains("angle_deg"), "{text}");
}

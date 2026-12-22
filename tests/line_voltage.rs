//! Voltage readings between phases (`"connection": "delta"`) in the state estimate.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Measurement, Terminal};
use gridflow::units::Volts;
use gridflow::{Batch, Error, Estimation, Grid, MeasurementProfile, Options, Quantity, Solution, Symmetry};
use serde_json::{Value, json};

/// A 10/0.4 kV transformer, a cable and one load; the 10 kV node is three-wire.
fn model(loads: [f64; 3]) -> Value {
    json!({
        "nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}, {"id": 3, "u_rated_v": 400}],
        "sources": [{"id": 10, "node": 1, "u_ref_pu": 1.02, "sk_va": 1e8}],
        "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400_000,
                          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}],
        "lines": [{"id": 30, "from": 2, "to": 3,
                   "sequence": {"r1_ohm": 0.06, "x1_ohm": 0.024, "r0_ohm": 0.25, "x0_ohm": 0.097}}],
        "loads": [{"id": 40, "node": 3, "p_w": loads, "q_var": [5000, 3000, 1000]}],
    })
}

fn with(mut doc: Value, measurements: Value) -> Result<Grid, Error> {
    doc["measurements"] = measurements;
    Grid::from_json(&doc.to_string())
}

fn line(s: &Solution, node: i64, from: Terminal, to: Terminal) -> gridflow::Complex64 {
    s.voltage(node, from).unwrap() - s.voltage(node, to).unwrap()
}

const PAIRS: [(&str, Terminal, Terminal); 3] =
    [("a", Terminal::A, Terminal::B), ("b", Terminal::B, Terminal::C), ("c", Terminal::C, Terminal::A)];

fn powers(loads: [f64; 3]) -> Vec<Value> {
    ["a", "b", "c"]
        .iter()
        .zip(loads.iter().zip([5000.0, 3000.0, 1000.0]))
        .map(|(t, (p, q))| {
            json!({"kind": "power", "id": 60, "element": 40, "terminal": t, "p_w": p, "q_var": q, "sigma_w": 1})
        })
        .collect()
}

fn close(a: &Solution, b: &Solution, tolerance: f64) {
    for (node, base) in [(1, 10000.0), (2, 400.0), (3, 400.0)] {
        for t in Terminal::PHASES {
            let d = (a.voltage(node, t).unwrap() - b.voltage(node, t).unwrap()).norm() / base * 3f64.sqrt();
            assert!(d < tolerance, "node {node} {t}: {d:e} pu");
        }
    }
}

#[test]
fn exact_line_to_line_readings_give_the_power_flow() {
    let loads = [60_000.0, 30_000.0, 5_000.0];
    let options = Options::default();
    let truth = Grid::from_json(&model(loads).to_string()).unwrap().solve(&options).unwrap();
    let mut readings = powers(loads);
    for node in [1, 3] {
        for (t, from, to) in PAIRS {
            let u = line(&truth, node, from, to).norm();
            readings.push(json!({"kind": "voltage", "id": 50 + node, "node": node, "terminal": t,
                                 "connection": "delta", "u_v": u, "sigma_v": u / 1000.0}));
        }
    }
    let estimate = with(model(loads), json!(readings)).unwrap().estimate(&options).unwrap();
    close(estimate.solution(), &truth, 1e-8);
    assert!(estimate.objective() < 1e-8);
    let table = estimate.measurements();
    let rows: Vec<usize> = (0..table.len()).filter(|&k| table.quantity[k] == Quantity::Ull).collect();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|&k| table.quantity[k].as_str() == "u_ll" && table.terminal[k].is_some()));
    assert!((table.estimated[rows[0]] - line(&truth, 1, Terminal::A, Terminal::B).norm()).abs() < 1e-3);
}

#[test]
fn a_balanced_line_to_line_reading_is_the_phase_reading_times_root_three() {
    let doc = json!({"loads": [{"id": 40, "node": 3, "p_w": 90000, "q_var": 9000}]});
    let mut balanced = model([0.0; 3]);
    balanced["loads"] = doc["loads"].clone();
    let sensor = |delta: bool, angle: f64| {
        let (u, s) = if delta { (10_300.0, 30.0) } else { (10_300.0 / 3f64.sqrt(), 30.0 / 3f64.sqrt()) };
        let mut m =
            json!([{"kind": "voltage", "id": 50, "node": 1, "u_v": u, "sigma_v": s, "angle_rad": angle}]);
        if delta {
            m[0]["connection"] = json!("delta");
        }
        with(balanced.clone(), m).unwrap()
    };
    // u_ab leads u_a by 30°.
    let thirty = core::f64::consts::PI / 6.0;
    for symmetry in [Symmetry::Auto, Symmetry::Asymmetric] {
        let options = Options { symmetry, ..Options::default() };
        let of_line = sensor(true, thirty).estimate(&options).unwrap();
        let of_phase = sensor(false, 0.0).estimate(&options).unwrap();
        close(of_line.solution(), of_phase.solution(), 1e-8);
        let table = of_line.measurements();
        let rows = (0..table.len()).filter(|&k| table.quantity[k] == Quantity::Ull).count();
        assert_eq!(rows, if symmetry == Symmetry::Auto { 1 } else { 3 });
        assert!((table.estimated[0] - 10_300.0).abs() < 1.0, "{}", table.estimated[0]);
    }
}

#[test]
fn a_line_to_line_meter_is_batched_missed_and_held_out() {
    let loads = [60_000.0, 30_000.0, 5_000.0];
    let options = Options::default();
    let mut readings = powers(loads);
    readings.push(
        json!({"kind": "voltage", "id": 50, "node": 1, "u_v": 10_200, "sigma_v": 20, "connection": "delta"}),
    );
    readings.push(json!({"kind": "voltage", "id": 51, "node": 3, "u_v": 400, "sigma_v": 1, "connection": "delta", "terminal": "b"}));
    let grid = with(model(loads), json!(readings)).unwrap();
    let batch = Batch::new(3)
        .measurement(MeasurementProfile::new(50, vec![10_200.0, 10_300.0, f64::NAN]))
        .measurement(MeasurementProfile::new(51, vec![398.0, 402.0, f64::NAN]));
    let settings = Estimation::default().held_out(vec![51]);
    let result = grid.estimate_batch_with(batch, &settings, &options).unwrap();
    for (k, reading) in [398.0, 402.0].into_iter().enumerate() {
        let errors = result.held_out(k).unwrap();
        let u_bc = line(&result.solution(k).unwrap(), 3, Terminal::B, Terminal::C).norm();
        assert_eq!(errors.count, 1);
        assert!((errors.mean_abs_v - (reading - u_bc).abs()).abs() < 1e-6);
    }
    // The only fitted voltage is missing in the last step.
    assert!(matches!(result.solution(2), Err(Error::NotObservable { .. })));
}

#[test]
fn a_pair_the_node_lacks_is_refused() {
    let mut doc = model([1000.0; 3]);
    doc["nodes"][2]["terminals"] = json!(["a", "c"]);
    doc["lines"] = json!([{"id": 30, "from": 2, "to": 3, "matrix": {"conductors": ["a", "c"],
        "r_ohm": [[0.1, 0.0], [0.0, 0.1]], "x_ohm": [[0.1, 0.0], [0.0, 0.1]]}}]);
    doc["loads"] = json!([]);
    let reading = |terminal: Option<&str>| {
        let mut m = json!([{"kind": "voltage", "id": 50, "node": 3, "u_v": 400, "sigma_v": 1, "connection": "delta"}]);
        if let Some(t) = terminal {
            m[0]["terminal"] = json!(t);
        }
        with(doc.clone(), m)
    };
    assert!(reading(Some("c")).is_ok(), "c-a exists");
    for (terminal, missing) in [(Some("a"), "b"), (None, "b")] {
        let Err(Error::Invalid(problems)) = reading(terminal) else { panic!("{terminal:?} must be refused") };
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].id, Some(50));
        assert!(problems[0].message.contains(&format!("no phase {missing}")), "{}", problems[0].message);
        assert!(problems[0].fix.contains("a is a-b"));
    }
}

#[test]
fn the_builder_and_the_file_agree() {
    let built = Measurement::line_voltage(50, 1, Volts(10_300.0), Volts(30.0)).terminal(Terminal::C);
    let text = serde_json::to_value(built).unwrap();
    assert_eq!(text["connection"], "delta");
    assert_eq!(serde_json::from_value::<Measurement>(text).unwrap(), built);
    let phase = serde_json::to_value(Measurement::voltage(50, 1, Volts(230.0), Volts(1.0))).unwrap();
    assert!(phase.get("connection").is_none(), "wye is the default and is not written");
}

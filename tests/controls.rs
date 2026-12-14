//! Grid-code control of generators: fixed cos φ, cos φ(P), Q(U), P(U).

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Control, Excitation, Model};
use gridflow::{Batch, ElementKind, Grid, Method, Options, Profile, Solution, Symmetry, Terminal};

/// A four-wire LV feeder, 10 kV/0.4 kV Dyn5, five 120 m segments, earthed at the
/// transformer, with generators added by each test.
fn feeder(generators: &str) -> Model {
    let line = |id: u32, from: u32, to: u32| {
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "matrix": {{"conductors": ["a","b","c","n"],
            "r_ohm": [[0.0254,0.006,0.006,0.006],[0.006,0.0254,0.006,0.006],[0.006,0.006,0.0254,0.006],[0.006,0.006,0.006,0.0254]],
            "x_ohm": [[0.0096,0.0036,0.0036,0.0036],[0.0036,0.0096,0.0036,0.0036],[0.0036,0.0036,0.0096,0.0036],[0.0036,0.0036,0.0036,0.0096]]}}}}"#
        )
    };
    let lines: Vec<String> = (0..5).map(|k| line(30 + k, 2 + k, 3 + k)).collect();
    let nodes: Vec<String> = (2..=7)
        .map(|k| {
            let earth = if k == 2 { r#", "earthing": {"n": {}}"# } else { "" };
            format!(r#"{{"id": {k}, "u_rated_v": 400, "terminals": ["a","b","c","n"]{earth}}}"#)
        })
        .collect();
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}}, {}],
        "sources": [{{"id": 10, "node": 1}}],
        "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
        "lines": [{}],
        "loads": [{{"id": 40, "node": 4, "phases": ["b"], "p_w": 2000}}],
        "generators": [{generators}]}}"#,
        nodes.join(","),
        lines.join(",")
    );
    serde_json::from_str(&text).unwrap()
}

const Q_U: &str = r#"{"mode": "q_u", "points": [[0.93, 0.436], [0.97, 0], [1.03, 0], [1.07, -0.436]]}"#;

/// The control voltage of a generator: mean phase-to-neutral voltage of its phases in pu.
fn control_voltage(sol: &Solution, node: i64, phases: &[Terminal]) -> f64 {
    let n = sol.nodes();
    let v = |t: Terminal| {
        (0..n.len())
            .find(|&r| n.node[r] == node && n.terminal[r] == t)
            .map(|r| (n.voltage[r], n.base[r]))
            .unwrap()
    };
    let (vn, _) = v(Terminal::N);
    phases.iter().map(|&t| (v(t).0 - vn).norm() / v(t).1).sum::<f64>() / phases.len() as f64
}

fn generator(sol: &Solution, id: i64) -> (f64, f64, f64, bool) {
    let a = sol.appliances();
    let k = (0..a.len()).find(|&k| a.id[k] == id && a.kind[k] == ElementKind::Generator).unwrap();
    (a.p[k], a.q[k], a.curtailed[k], a.limited[k])
}

fn interp(points: &[[f64; 2]], x: f64) -> f64 {
    if x <= points[0][0] {
        return points[0][1];
    }
    for w in points.windows(2) {
        if x < w[1][0] {
            return w[0][1] + (w[1][1] - w[0][1]) * (x - w[0][0]) / (w[1][0] - w[0][0]);
        }
    }
    points[points.len() - 1][1]
}

#[test]
fn fixed_cos_phi_equals_the_fixed_q_solve() {
    let tan = (1.0f64 - 0.95 * 0.95).sqrt() / 0.95;
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        let mut controlled = feeder(r#"{"id": 50, "node": 6, "p_w": 30000}"#);
        controlled.generators[0].control =
            Some(Control::CosPhi { cos_phi: 0.95, excitation: Excitation::Under });
        let mut fixed =
            feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": 30000, "q_var": {}}}"#, -30000.0 * tan));
        // A symmetric solve needs a balanced grid: drop the single-phase load.
        if symmetry == Symmetry::Symmetric {
            controlled.loads.clear();
            fixed.loads.clear();
        }
        let options = Options::default().symmetry(symmetry);
        let a = Grid::new(controlled).unwrap();
        let a = a.solve(&options).unwrap();
        let b = Grid::new(fixed).unwrap().solve(&options).unwrap();
        let (p, q, _, limited) = generator(&a, 50);
        assert!((q + 30000.0 * tan).abs() < 1e-6 * 30000.0 && (p - 30000.0).abs() < 1e-6, "{p} {q}");
        assert!(!limited);
        for k in 0..a.nodes().len() {
            assert!((a.nodes().voltage[k] - b.nodes().voltage[k]).norm() < 1e-9 * 400.0);
        }
    }
}

#[test]
fn cos_phi_p_uses_the_simplified_rating_curve() {
    let curve = r#""sn_va": 10000, "control": {"mode": "cos_phi_p"}"#;
    // A schedule beginning at unity also holds unity on import (VDE FNN, 2026, FAQ §5.7.2.5).
    let charging = Grid::new(feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": -8000, {curve}}}"#))).unwrap();
    let (p, q, _, _) = generator(&charging.solve(&Options::default()).unwrap(), 50);
    assert!(p < 0.0 && q.abs() < 1e-6, "{p} {q}");
    // Below half the rated power: cos φ = 1.
    let low = Grid::new(feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": 4000, {curve}}}"#))).unwrap();
    let sol = low.solve(&Options::default()).unwrap();
    let (_, q, _, limited) = generator(&sol, 50);
    assert!(q.abs() < 1e-6 && !limited, "{q}");
    // At the rated power of a unit above 4.6 kVA: cos φ = 0.90 under-excited, at its end point.
    let full = Grid::new(feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": 10000, {curve}}}"#))).unwrap();
    let sol = full.solve(&Options::default()).unwrap();
    let (p, q, _, limited) = generator(&sol, 50);
    let tan = (1.0f64 - 0.81).sqrt() / 0.9;
    assert!((q + p * tan).abs() < 1e-6 * p && limited, "{p} {q}");
    common::check(&full, &sol);
    // Three-quarters on a 4.6 kVA unit: halfway between 1 and 0.95.
    let small = r#""sn_va": 4600, "control": {"mode": "cos_phi_p"}"#;
    let mid =
        Grid::new(feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": 3450, "phases": ["a"], {small}}}"#)));
    let sol = mid.unwrap().solve(&Options::default()).unwrap();
    let (p, q, _, _) = generator(&sol, 50);
    let cos = 0.975f64;
    assert!((q + p * (1.0 - cos * cos).sqrt() / cos).abs() < 1e-6 * p, "{p} {q}");
}

/// PV along the feeder raises the voltage into the Q(U) and P(U) ranges.
fn controlled_feeder() -> Grid {
    let generators = format!(
        r#"{{"id": 50, "node": 4, "p_w": 30000, "sn_va": 30000, "control": {Q_U}}},
           {{"id": 51, "node": 7, "p_w": 40000, "sn_va": 40000, "control": {Q_U}}},
           {{"id": 52, "node": 6, "phases": ["a"], "p_w": 12000, "sn_va": 12000,
             "control": {{"mode": "p_u", "start_pu": 1.05, "end_pu": 1.12}}}},
           {{"id": 53, "node": 5, "phases": ["c"], "p_w": 8000, "sn_va": 8000, "control": {{"mode": "cos_phi_p"}}}}"#
    );
    Grid::new(feeder(&generators)).unwrap()
}

fn assert_on_characteristic(sol: &Solution) {
    let q_u = [[0.93, 0.436], [0.97, 0.0], [1.03, 0.0], [1.07, -0.436]];
    for (id, node, sn) in [(50, 4, 30000.0), (51, 7, 40000.0)] {
        let u = control_voltage(sol, node, &Terminal::PHASES);
        let (_, q, _, _) = generator(sol, id);
        assert!((q - interp(&q_u, u) * sn).abs() < 1e-5 * sn, "generator {id}: q {q} at u {u}");
    }
    let u = control_voltage(sol, 6, &[Terminal::A]);
    let (p, _, curtailed, limited) = generator(sol, 52);
    let share = ((1.12 - u) / (1.12 - 1.05)).clamp(0.0, 1.0);
    assert!((p - 12000.0 * share).abs() < 1e-5 * 12000.0, "p {p} at u {u}");
    assert!((p + curtailed - 12000.0).abs() < 1e-6 * 12000.0);
    assert_eq!(limited, u > 1.05);
}

#[test]
fn q_u_and_p_u_hold_at_the_solved_voltage_for_every_method() {
    let grid = controlled_feeder();
    let mut solutions = Vec::new();
    for method in [Method::Auto, Method::FixedPoint, Method::Newton] {
        let sol = grid.solve(&Options::default().method(method)).unwrap();
        assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
        assert_on_characteristic(&sol);
        common::check(&grid, &sol);
        solutions.push(sol);
    }
    let u = control_voltage(&solutions[0], 7, &Terminal::PHASES);
    assert!(u > 1.03, "the far end must reach the Q(U) range: {u}");
    let (_, _, curtailed, limited) = generator(&solutions[0], 52);
    assert!(curtailed > 0.0 && limited, "P(U) must act: {curtailed}");
    let (a, b) = (&solutions[1], &solutions[2]);
    for k in 0..a.nodes().len() {
        assert!((a.nodes().voltage[k] - b.nodes().voltage[k]).norm() < 1e-6 * 400.0);
    }
    // Newton converges quadratically with the control derivative.
    assert!(solutions[2].iterations() <= 8, "{}", solutions[2].iterations());
}

#[test]
fn a_q_u_dead_band_gives_no_reactive_power() {
    let generators = format!(r#"{{"id": 50, "node": 3, "p_w": 2000, "sn_va": 10000, "control": {Q_U}}}"#);
    let grid = Grid::new(feeder(&generators)).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    let (_, q, _, limited) = generator(&sol, 50);
    assert!(q.abs() < 1e-9 && !limited, "{q}");
}

#[test]
fn a_q_u_at_its_limit_is_marked() {
    // A low voltage: a heavy load at the far end, a Q(U) unit next to it.
    let generators = format!(r#"{{"id": 50, "node": 7, "p_w": 1000, "sn_va": 10000, "control": {Q_U}}}"#);
    let mut model = feeder(&generators);
    model.loads[0].p = gridflow::model::PowerSpec::Total(150_000.0);
    model.loads[0].phases = None;
    model.loads[0].node = 7;
    let grid = Grid::new(model).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    let u = control_voltage(&sol, 7, &Terminal::PHASES);
    let (_, q, _, limited) = generator(&sol, 50);
    assert!(u < 0.93 && limited && (q - 4360.0).abs() < 1e-6 * 10000.0, "u {u} q {q}");
}

#[test]
fn symmetric_solves_use_the_positive_sequence_voltage() {
    let generators = format!(r#"{{"id": 50, "node": 7, "p_w": 60000, "sn_va": 60000, "control": {Q_U}}}"#);
    let mut model = feeder(&generators);
    model.loads.clear();
    let grid = Grid::new(model).unwrap();
    for method in [Method::FixedPoint, Method::Newton] {
        let sol = grid.solve(&Options::default().symmetry(Symmetry::Symmetric).method(method)).unwrap();
        let u = sol.u_pu(7, Terminal::A).unwrap();
        let (_, q, _, _) = generator(&sol, 50);
        let q_u = [[0.93, 0.436], [0.97, 0.0], [1.03, 0.0], [1.07, -0.436]];
        assert!(u > 1.03 && (q - interp(&q_u, u) * 60000.0).abs() < 1e-5 * 60000.0, "u {u} q {q}");
    }
}

#[test]
fn a_batch_with_controls_equals_single_solves_and_is_deterministic() {
    let grid = controlled_feeder();
    let n = 40;
    let p: Vec<f64> = (0..n).map(|k| 2000.0 + 1000.0 * k as f64).collect();
    let batch = Batch::new(n)
        .generator(Profile::new(51).p_w(p.clone()))
        .generator(Profile::new(53).p_w((0..n).map(|k| 200.0 * k as f64).collect()));
    let one = grid.solve_batch(batch.clone(), &Options { threads: Some(1), ..Options::default() }).unwrap();
    let four = grid.solve_batch(batch, &Options { threads: Some(4), ..Options::default() }).unwrap();
    assert_eq!(one.failed(), 0);
    let bits = |f: &gridflow::BatchFlows| -> Vec<u64> {
        f.q.iter().chain(&f.curtailed).map(|x| x.to_bits()).collect()
    };
    assert_eq!(bits(one.flows()), bits(four.flows()));
    assert_eq!(one.flows().limited, four.flows().limited);
    let flows = one.flows();
    let rows = flows.appliance_id.len();
    for k in [0, 17, 39] {
        let sol = one.solution(k).unwrap();
        assert_on_characteristic(&sol);
        let a = sol.appliances();
        for r in 0..rows {
            assert!((flows.q[k * rows + r] - a.q[r]).abs() < 1e-9 * 1e5);
            assert_eq!(flows.limited[k * rows + r], a.limited[r]);
        }
    }
}

#[test]
fn controls_round_trip_through_the_json_format() {
    let grid = controlled_feeder();
    let again = Grid::from_json(&grid.to_json()).unwrap();
    assert_eq!(grid.model(), again.model());
    let text = grid.to_json();
    assert!(text.contains(r#""mode": "q_u""#) && text.contains(r#""mode": "cos_phi_p""#), "{text}");
}

#[test]
fn a_steep_q_u_is_converged_or_an_error_never_an_unsettled_state() {
    // 0.436 of the rated power over 0.02 % of voltage, where the feeder settles: a slope far
    // beyond any grid code.
    let steep = r#"{"mode": "q_u", "points": [[1.0199, 0.436], [1.0200, 0], [1.0201, -0.436]]}"#;
    let generators = format!(r#"{{"id": 50, "node": 7, "p_w": 40000, "sn_va": 40000, "control": {steep}}}"#);
    let grid = Grid::new(feeder(&generators)).unwrap();
    for method in [Method::FixedPoint, Method::Newton, Method::Auto] {
        match grid.solve(&Options::default().method(method)) {
            Ok(sol) => {
                let u = control_voltage(&sol, 7, &Terminal::PHASES);
                let (_, q, _, _) = generator(&sol, 50);
                let q_u = [[1.0199, 0.436], [1.0200, 0.0], [1.0201, -0.436]];
                assert!((q - interp(&q_u, u) * 40000.0).abs() < 1e-5 * 40000.0, "{method:?}: q {q} at u {u}");
            }
            Err(e) => {
                assert_eq!(e.kind(), "not_converged", "{e}");
            }
        }
    }
}

#[test]
fn an_unsettled_control_is_named_in_the_error() {
    let steep = r#"{"mode": "q_u", "points": [[1.0199, 0.436], [1.0200, 0], [1.0201, -0.436]]}"#;
    let generators = format!(r#"{{"id": 50, "node": 7, "p_w": 40000, "sn_va": 40000, "control": {steep}}}"#);
    let grid = Grid::new(feeder(&generators)).unwrap();
    let options = Options { max_iterations: Some(2), ..Options::default().method(Method::FixedPoint) };
    let Err(gridflow::Error::NotConverged(e)) = grid.solve(&options) else {
        panic!("converged in 2 iterations")
    };
    assert_eq!(e.attempts[0].controls, vec![50], "{e}");
    let text = e.to_string();
    assert!(text.contains("generator 50 controls the voltage") && text.contains("flatten"), "{text}");
}

#[test]
fn p_u_reduces_feed_in_and_never_consumption() {
    // The source at 1.1 pu: above the end of the characteristic everywhere.
    let solve = |p: f64, control: &str, method: Method| {
        let mut model = feeder(&format!(r#"{{"id": 50, "node": 6, "p_w": {p}, "sn_va": 30000{control}}}"#));
        model.sources[0].u_ref_pu = 1.1;
        Grid::new(model).unwrap().solve(&Options { method, ..Options::default() }).unwrap()
    };
    let p_u = r#", "control": {"mode": "p_u", "start_pu": 1.02, "end_pu": 1.05}"#;
    for method in [Method::FixedPoint, Method::Newton] {
        assert!(generator(&solve(20e3, p_u, method), 50).0.abs() < 1e-6);
        // A battery that charges: as without the control.
        let charging = solve(-20e3, p_u, method);
        let (p, _, curtailed, limited) = generator(&charging, 50);
        assert!((p + 20e3).abs() < 1e-6, "{p}");
        assert_eq!((curtailed, limited), (0.0, false));
        for (a, b) in charging.nodes().voltage.iter().zip(&solve(-20e3, "", method).nodes().voltage) {
            assert!((a - b).norm() < 1e-6, "{a} and {b}");
        }
    }
}

#[test]
fn vde_2026_voltage_shape_and_limits() {
    let model = |u: f64| -> Model {
        serde_json::from_str(&format!(
            r#"{{
            "nodes":[{{"id":1,"u_rated_v":400}}],
            "sources":[{{"id":2,"node":1,"u_ref_pu":{u}}}],
            "generators":[{{"id":3,"node":1,"sn_va":4000,"p_w":2500,
                "control":{{"mode":"vde_4105_2026_q_u","q_max_var":1200}}}}]
        }}"#
        ))
        .unwrap()
    };
    for (u, expected) in [
        (0.92, 1200.),
        (0.93, 1200.),
        (0.95, 600.),
        (0.97, 0.),
        (1., 0.),
        (1.03, 0.),
        (1.05, -600.),
        (1.07, -1200.),
        (1.08, -1200.),
    ] {
        let grid = Grid::new(model(u)).unwrap();
        for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
            let sol = grid.solve(&Options::default().symmetry(symmetry)).unwrap();
            let (_, q, _, _) = generator(&sol, 3);
            // The source has finite impedance, so the terminal voltage differs from u.
            assert!((q - expected).abs() < 0.02, "u={u}, q={q}");
            let nodes = sol.nodes();
            let measured = nodes.voltage[0].norm() / nodes.base[0];
            let demand = 1200.0
                * (((0.97 - measured) / 0.04).clamp(0., 1.) - ((measured - 1.03) / 0.04).clamp(0., 1.));
            assert!((q - demand).abs() < 1e-6, "{measured}: {q} vs {demand}");
        }
    }
    for q_max_var in [f64::NAN, f64::INFINITY, -1., 0., 4001.] {
        let mut m = model(1.);
        m.generators[0].control = Some(Control::Vde4105Qu { q_max_var, watt_priority: false });
        assert!(Grid::new(m).is_err());
    }
}

#[test]
fn capability_inputs_are_checked() {
    let mut m = feeder(
        r#"{"id":50,"node":6,"p_w":0,"control":{"mode":"q_u","watt_priority":true,"points":[[0.9,1],[1.1,-1]]}}"#,
    );
    assert!(Grid::new(m.clone()).is_err());
    m.generators[0].sn = Some(gridflow::units::VoltAmperes(5000.));
    assert!(Grid::new(m.clone()).is_ok());
    if let Some(Control::QU { points, .. }) = &mut m.generators[0].control {
        *points = (1..=65).map(|k| [f64::from(k) / 50., 0.]).collect();
    }
    assert!(Grid::new(m).is_err());
    assert!(
        serde_json::from_str::<Control>(r#"{"mode":"vde_4105_2026_q_u","watt_priority":1,"q_max_var":20}"#)
            .is_err()
    );
}

#[test]
fn watt_priority_matches_fixed_power() {
    for (request, p, q, cut) in [
        (4000., 4000., 3000., 0.),
        (-4000., -4000., 3000., 0.),
        (-6000., -5000., 0., 1000.),
        (6000., 5000., 0., 1000.),
    ] {
        for sign in [1., -1.] {
            let y = sign * 0.8;
            let mut m = feeder(&format!(
                r#"{{"id":50,"node":6,"sn_va":5000,"p_w":{request},"control":{{"mode":"q_u","watt_priority":true,"points":[[0.9,{y}],[1.1,{y}]]}}}}"#
            ));
            m.loads.clear();
            let mut fixed = feeder(&format!(r#"{{"id":50,"node":6,"p_w":{p},"q_var":{}}}"#, sign * q));
            fixed.loads.clear();
            let grid = Grid::new(m).unwrap();
            let reference = Grid::new(fixed).unwrap();
            for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
                for method in [Method::Newton, Method::FixedPoint] {
                    let opts = Options::default().symmetry(symmetry).method(method);
                    let sol = grid.solve(&opts).unwrap();
                    let expected = reference.solve(&opts).unwrap();
                    let (a, b, c, limited) = generator(&sol, 50);
                    assert!(
                        limited
                            && (a - p).abs() < 1e-3
                            && (b - sign * q).abs() < 1e-3
                            && (c - cut).abs() < 1e-3,
                        "{a} {b} {c}"
                    );
                    for (v, w) in sol.nodes().voltage.iter().zip(&expected.nodes().voltage) {
                        assert!((v - w).norm() < 1e-6);
                    }
                }
            }
        }
    }
}

#[test]
fn watt_priority_respects_the_most_loaded_connection() {
    let grid=Grid::new(feeder(r#"{"id":50,"node":6,"sn_va":15000,"p_w":[6000,0,-2000],"control":{"mode":"q_u","watt_priority":true,"points":[[0.9,0.8],[1.1,0.8]]}}"#)).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    let table = sol.connections();
    let rows: Vec<_> = (0..table.len()).filter(|&k| table.id[k] == 50).collect();
    assert_eq!(rows.len(), 3);
    for (k, expected) in rows.into_iter().zip([5000., 0., -5000. / 3.]) {
        assert!((table.p[k] - expected).abs() < 1e-3);
        assert!(table.p[k].hypot(table.q[k]) <= 5000.001);
    }
    let (p, q, cut, limited) = generator(&sol, 50);
    assert!(
        limited && (p - 4000. * 5. / 6.).abs() < 1e-3 && q.abs() < 1e-3 && (cut - 8000. / 6.).abs() < 1e-3,
        "{p} {q} {cut}"
    );
}

#[test]
fn scenario_ratings_match_independent_grids() {
    for control in [
        r#"{"mode":"vde_4105_2026_q_u","q_max_var":1800}"#,
        r#"{"mode":"vde_4105_2026_q_u","q_max_var":1800,"watt_priority":true}"#,
        Q_U,
        r#"{"mode":"q_u","points":[[0.9,0.8],[1.1,0.8]],"watt_priority":true}"#,
        r#"{"mode":"cos_phi_p"}"#,
        r#"{"mode":"cos_phi_p","points":[[0,1],[1,0.92]]}"#,
    ] {
        let mut model =
            feeder(&format!(r#"{{"id":50,"node":6,"p_w":4500,"sn_va":6000,"control":{control}}}"#));
        model.loads.clear();
        model.sources[0].u_ref_pu = 1.05;
        let grid = Grid::new(model.clone()).unwrap();
        let ratings = vec![4000., f64::NAN, 10000., 4600., 4601.];
        let limits = [900., 1300., f64::NAN, 4600., 500.];
        let mut profile = Profile::new(50).sn_va(ratings.clone());
        let explicit =
            matches!(model.generators[0].control, Some(Control::Vde4105Qu { watt_priority: true, .. }));
        if explicit {
            profile = profile.q_max_var(limits.to_vec());
        }
        let batch = Batch::new(ratings.len()).generator(profile);
        for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
            for method in [Method::Newton, Method::FixedPoint] {
                let opts = Options::default().symmetry(symmetry).method(method);
                let result = grid.solve_batch(batch.clone(), &opts).unwrap();
                for (k, &sn) in ratings.iter().enumerate() {
                    let mut single = model.clone();
                    if !sn.is_nan() {
                        let g = &mut single.generators[0];
                        g.sn = Some(gridflow::units::VoltAmperes(sn));
                        if let Some(Control::Vde4105Qu { q_max_var, .. }) = &mut g.control {
                            *q_max_var = 0.3 * sn;
                        }
                    }
                    if explicit && !limits[k].is_nan() {
                        single.generators[0].control =
                            Some(Control::Vde4105Qu { q_max_var: limits[k], watt_priority: true });
                    }
                    let expected = Grid::new(single).unwrap().solve(&opts).unwrap();
                    let actual = result.solution(k).unwrap();
                    let (p, q, cut, limited) = generator(&actual, 50);
                    let (ep, eq, ec, el) = generator(&expected, 50);
                    assert!(
                        (p - ep).abs() < 1e-5
                            && (q - eq).abs() < 1e-5
                            && (cut - ec).abs() < 1e-5
                            && limited == el,
                        "{control} {k} {q} {eq}"
                    );
                    if control.contains("vde") && !explicit {
                        assert!(q < -100.);
                    }
                    for (v, w) in actual.nodes().voltage.iter().zip(&expected.nodes().voltage) {
                        assert!((v - w).norm() < 1e-6);
                    }
                }
            }
        }
    }
}

#[test]
fn scenario_ratings_survive_switching() {
    let grid = Grid::new(feeder(
        r#"{"id":50,"node":7,"sn_va":5000,"control":{"mode":"cos_phi_p"}},
        {"id":51,"node":5,"sn_va":6000,"control":{"mode":"q_u","points":[[0.9,0.3],[1.1,0.3]]}}"#,
    ))
    .unwrap();
    let batch = Batch::new(4)
        .generator(Profile::new(50).sn_va(vec![2000.; 4]))
        .generator(
            Profile::new(51)
                .sn_va(vec![4000., 10000., f64::NAN, 4000.])
                .status(vec![true, true, true, false]),
        )
        .branch(gridflow::BranchProfile::new(34).status(vec![true, false, true, false]));
    let result = grid.solve_batch(batch, &Options::default()).unwrap();
    for (k, q) in [1200., 3000., 1800., 0.].into_iter().enumerate() {
        assert!((generator(&result.solution(k).unwrap(), 51).1 - q).abs() < 1e-5);
    }
    assert!((generator(&grid.solve(&Options::default()).unwrap(), 51).1 - 1800.).abs() < 1e-5);
}

#[test]
fn scenario_ratings_reject_bad_profiles() {
    let grid = Grid::new(feeder(
        r#"{"id":50,"node":6,"sn_va":6000,"control":{"mode":"cos_phi_p"}},{"id":51,"node":5}"#,
    ))
    .unwrap();
    for (id, values, rule) in [
        (50, vec![0.], "not_positive"),
        (50, vec![-1.], "not_positive"),
        (50, vec![f64::INFINITY], "not_positive"),
        (50, vec![f64::NEG_INFINITY], "not_positive"),
        (50, vec![1.; 3], "wrong_length"),
        (51, vec![1.], "unused"),
        (40, vec![1.], "unused"),
    ] {
        let p = Profile::new(id).sn_va(values);
        let batch = if id == 40 { Batch::new(1).load(p) } else { Batch::new(1).generator(p) };
        let err = grid.solve_batch(batch, &Options::default()).unwrap_err();
        let issue = &err.problems()[0];
        assert_eq!((issue.id, issue.field, issue.rule), (Some(id), Some("sn_va"), rule));
    }
}

#[test]
fn scenario_ratings_preserve_a_one_var_reference_limit() {
    // At the upper plateau the generator absorbs the full scaled limit
    // (VDE-AR-N 4105:2026-03 §5.7.2.4, Fig. 7).
    let mut model = feeder(
        r#"{"id":50,"node":6,"phases":["a"],"sn_va":2,
        "control":{"mode":"vde_4105_2026_q_u","q_max_var":1}}"#,
    );
    model.sources[0].u_ref_pu = 1.09;
    let grid = Grid::new(model).unwrap();
    let profile = Profile::new(50).sn_va(vec![4000., f64::NAN, 10000.]);
    let batch = Batch::new(3).generator(profile);
    let result = grid.solve_batch(batch.clone(), &Options::default()).unwrap();
    for (k, expected) in [-2000., -1., -5000.].into_iter().enumerate() {
        let sol = result.solution(k).unwrap();
        assert!((generator(&sol, 50).1 - expected).abs() < 1e-5);
    }
    let error = grid.estimate_batch(batch, &Options::default()).unwrap_err();
    assert!(error.to_string().contains("sn_va"));
}

#[test]
fn scenario_limits_validate_the_effective_rating() {
    let grid = Grid::new(feeder(
        r#"{"id":50,"node":6,"sn_va":6000,
        "control":{"mode":"vde_4105_2026_q_u","q_max_var":1800}},
        {"id":51,"node":5,"sn_va":6000,"control":{"mode":"cos_phi_p"}}"#,
    ))
    .unwrap();
    for (id, limits, rule) in [
        (50, vec![1.], "wrong_length"),
        (50, vec![0., 1.], "out_of_range"),
        (50, vec![-1., 1.], "out_of_range"),
        (50, vec![f64::INFINITY, 1.], "out_of_range"),
        (50, vec![6001., 1.], "out_of_range"),
        (50, vec![f64::NAN, 4001.], "out_of_range"),
        (51, vec![1., 1.], "unused"),
    ] {
        let p = Profile::new(id).sn_va(vec![f64::NAN, 4000.]).q_max_var(limits).status(vec![true, false]);
        let err = grid.solve_batch(Batch::new(2).generator(p), &Options::default()).unwrap_err();
        let problem = &err.problems()[0];
        assert_eq!((problem.id, problem.field, problem.rule), (Some(id), Some("q_max_var"), rule));
    }
}

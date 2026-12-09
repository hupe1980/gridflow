//! Short-circuit currents against the formulas of IEC 60909-0 and hand calculations of the
//! fault loop.

use gridflow::{Fault, FaultCase, FaultKind, Grid, ShortCircuitOptions, Terminal};
use num_complex::Complex64 as C;

const SK: f64 = 200e6;
const RX: f64 = 0.1;
const Z01: f64 = 1.5;

/// A 10 kV source and a 2 km sequence line from node 1 to node 2; a spur to node 3.
fn mv() -> Grid {
    Grid::from_json(&format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}}, {{"id": 2, "u_rated_v": 10000}}, {{"id": 3, "u_rated_v": 10000}}],
        "sources": [{{"id": 9, "node": 1, "sk_va": {SK}, "rx_ratio": {RX}, "z01_ratio": {Z01}}}],
        "lines": [{{"id": 10, "from": 1, "to": 2, "sequence": {{"r1_ohm": 0.5, "x1_ohm": 0.8, "r0_ohm": 1.5, "x0_ohm": 2.4, "c1_f": 5e-7}}}},
                  {{"id": 11, "from": 1, "to": 3, "sequence": {{"r1_ohm": 0.3, "x1_ohm": 0.2, "r0_ohm": 0.9, "x0_ohm": 0.6}}}}],
        "loads": [{{"id": 20, "node": 2, "p_w": 1e6, "q_var": 2e5}}]}}"#
    ))
    .unwrap()
}

/// Feeder impedance `Z_Q = c·U²/S''_kQ` with the source's R/X.
fn zq(c: f64, u: f64) -> C {
    let z = c * u * u / SK;
    let x = z / (1.0 + RX * RX).sqrt();
    C::new(RX * x, x)
}

fn close(a: f64, b: f64, tol: f64) {
    assert!(((a - b) / b).abs() < tol, "{a} vs {b}");
}

#[test]
fn faults_at_a_line_end_follow_the_sequence_formulas() {
    let grid = mv();
    let u = 10e3;
    for (case, c, warm) in [(FaultCase::Max, 1.10, 1.0), (FaultCase::Min, 1.00, 1.0 + 0.004 * 60.0)] {
        let options = ShortCircuitOptions { case, temperature_c: 80.0, ..ShortCircuitOptions::default() };
        let t = grid.short_circuit(&options).unwrap();
        let z1 = zq(c, u) + C::new(0.5 * warm, 0.8);
        let z0 = zq(c, u) * Z01 + C::new(1.5 * warm, 2.4);
        let e = c * u / 3f64.sqrt();
        let a = C::from_polar(1.0, 2.0 * std::f64::consts::FRAC_PI_3);
        let ik = |kind| t.ik[t.row(2, kind).unwrap()];
        close(ik(FaultKind::ThreePhase), e / z1.norm(), 1e-9);
        close(ik(FaultKind::TwoPhase), c * u / (2.0 * z1).norm(), 1e-9);
        close(ik(FaultKind::PhaseEarth), 3.0 * e / (2.0 * z1 + z0).norm(), 1e-9);
        // Two phases to earth: the phase currents c·U·|Z₀ − a·Z₁|/|Z₁² + 2·Z₁Z₀| and with a².
        let d = (z1 * z1 + 2.0 * z1 * z0).norm();
        let phases = [(z0 - a * z1).norm(), (z0 - a * a * z1).norm()].map(|x| c * u * x / d);
        let want = if case == FaultCase::Max { phases[0].max(phases[1]) } else { phases[0].min(phases[1]) };
        close(ik(FaultKind::TwoPhaseEarth), want, 1e-9);
        // A three-wire node has no phase-to-neutral fault.
        assert!(t.row(2, FaultKind::PhaseNeutral).is_none());
    }
}

#[test]
fn a_fault_at_the_source_node_draws_the_feeder_power() {
    let t = mv().short_circuit(&ShortCircuitOptions::default()).unwrap();
    let ik = t.ik[t.row(1, FaultKind::ThreePhase).unwrap()];
    close(ik, SK / (3f64.sqrt() * 10e3), 1e-9);
}

#[test]
fn peak_and_thermal_currents_follow_the_standard() {
    let options = ShortCircuitOptions { duration_s: 0.5, ..ShortCircuitOptions::default() };
    let t = mv().short_circuit(&options).unwrap();
    let k = t.row(1, FaultKind::ThreePhase).unwrap();
    // One branch: method C gives the branch's own R/X.
    let kappa = 1.02 + 0.98 * (-3.0 * RX).exp();
    close(t.ip[k], kappa * 2f64.sqrt() * t.ik[k], 1e-9);
    let l = (kappa - 1.0).ln();
    let (f, tk) = (50.0, 0.5);
    let m = ((4.0 * f * tk * l).exp() - 1.0) / (2.0 * f * tk * l);
    close(t.ith[k], t.ik[k] * (m + 1.0).sqrt(), 1e-9);

    // Two branches of different R/X in parallel: R/X of their combination at 0.4·f.
    let grid = Grid::from_json(
        r#"{"nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 10000}],
        "sources": [{"id": 9, "node": 1, "sk_va": 1e15}],
        "lines": [{"id": 10, "from": 1, "to": 2, "sequence": {"r1_ohm": 1.0, "x1_ohm": 0.5, "r0_ohm": 3, "x0_ohm": 1.5}},
                  {"id": 11, "from": 1, "to": 2, "sequence": {"r1_ohm": 0.1, "x1_ohm": 2.0, "r0_ohm": 0.3, "x0_ohm": 6}}]}"#,
    )
    .unwrap();
    let t = grid.short_circuit(&ShortCircuitOptions::default()).unwrap();
    let k = t.row(2, FaultKind::ThreePhase).unwrap();
    let (z1, z2) = (C::new(1.0, 0.2), C::new(0.1, 0.8));
    let zc = z1 * z2 / (z1 + z2);
    let rx = zc.re / zc.im * 0.4;
    let kappa = 1.02 + 0.98 * (-3.0 * rx).exp();
    close(t.ip[k], kappa * 2f64.sqrt() * t.ik[k], 1e-6);
}

/// A 400 V four-wire source node, neutral solidly earthed, and a four-wire cable with
/// mutual impedances to node 2, whose neutral is earthed through `earthing` if given.
fn lv(earthing: Option<f64>) -> Grid {
    let earth = earthing.map_or(String::new(), |r| format!(r#", "earthing": {{"n": {{"r_ohm": {r}}}}}"#));
    Grid::from_json(&format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {{"n": {{}}}}}},
                     {{"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]{earth}}}],
        "sources": [{{"id": 9, "node": 1, "sk_va": 1e7, "rx_ratio": 0.2, "z01_ratio": 1.0}}],
        "lines": [{{"id": 10, "from": 1, "to": 2, "matrix": {{"conductors": ["a", "b", "c", "n"],
          "r_ohm": [[0.2, 0.05, 0.05, 0.05], [0.05, 0.2, 0.05, 0.05], [0.05, 0.05, 0.2, 0.05], [0.05, 0.05, 0.05, 0.3]],
          "x_ohm": [[0.08, 0.03, 0.03, 0.04], [0.03, 0.08, 0.03, 0.03], [0.03, 0.03, 0.08, 0.03], [0.04, 0.03, 0.03, 0.09]]}}}}]}}"#
    ))
    .unwrap()
}

#[test]
fn four_wire_faults_follow_the_conductor_loop() {
    let zs = |c: f64| {
        let z = c * 400.0 * 400.0 / 1e7;
        let x = z / (1.0f64 + 0.04).sqrt();
        C::new(0.2 * x, x)
    };
    // Self impedances equal; the mutual impedance to the neutral is larger for phase a.
    let (zpp, znn) = (C::new(0.2, 0.08), C::new(0.3, 0.09));
    let zpn = [C::new(0.05, 0.04), C::new(0.05, 0.03), C::new(0.05, 0.03)];
    let names = ["an", "bn", "cn"];
    for (case, c) in [(FaultCase::Min, 0.95), (FaultCase::Max, 1.10)] {
        let options = ShortCircuitOptions {
            case,
            kinds: vec![FaultKind::PhaseNeutral, FaultKind::PhaseEarth],
            ..Default::default()
        };
        let e = c * 400.0 / 3f64.sqrt();
        // The extreme over the phases, and which phase it is.
        let pick = |loop_z: &dyn Fn(C) -> C| {
            let ik: Vec<f64> = zpn.iter().map(|&m| e / (zs(c) + loop_z(m)).norm()).collect();
            let k = (0..3)
                .reduce(|a, b| {
                    let better = if case == FaultCase::Max { ik[b] > ik[a] } else { ik[b] < ik[a] };
                    if better { b } else { a }
                })
                .unwrap();
            (ik[k], k)
        };
        // Phase to neutral: the loop out on the phase, back on the neutral.
        let t = lv(None).short_circuit(&options).unwrap();
        let k = t.row(2, FaultKind::PhaseNeutral).unwrap();
        let (want, phase) = pick(&|m| zpp - 2.0 * m + znn);
        close(t.ik[k], want, 1e-9);
        assert_eq!(t.terminals[k].to_string(), names[phase]);
        // At node 1 the neutral is solidly earthed: phase to neutral is phase to earth.
        let (pn, pe) = (t.row(1, FaultKind::PhaseNeutral).unwrap(), t.row(1, FaultKind::PhaseEarth).unwrap());
        close(t.ik[pn], t.ik[pe], 1e-12);
        // Phase to earth without an earthing at the fault: no neutral current.
        let k = t.row(2, FaultKind::PhaseEarth).unwrap();
        close(t.ik[k], e / (zs(c) + zpp).norm(), 1e-9);
        // With an earthing R_E at node 2 the neutral carries `−Z_pn·I/(Z_nn + R_E)`.
        let re = 2.0;
        let t = lv(Some(re)).short_circuit(&options).unwrap();
        let k = t.row(2, FaultKind::PhaseEarth).unwrap();
        close(t.ik[k], pick(&|m| zpp - m * m / (znn + re)).0, 1e-9);
    }
}

#[test]
fn the_worst_phase_is_reported() {
    // Phase b of the cable has the largest self impedance: the smallest current for the
    // minimum, phase a or c for the maximum.
    let grid = Grid::from_json(
        r#"{"nodes": [{"id": 1, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {"n": {}}},
                     {"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}],
        "sources": [{"id": 9, "node": 1, "sk_va": 1e9}],
        "lines": [{"id": 10, "from": 1, "to": 2, "matrix": {"conductors": ["a", "b", "c", "n"],
          "r_ohm": [[0.2, 0, 0, 0], [0, 0.4, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 0.2]],
          "x_ohm": [[0.08, 0, 0, 0], [0, 0.08, 0, 0], [0, 0, 0.08, 0], [0, 0, 0, 0.08]]}}]}"#,
    )
    .unwrap();
    let kinds = vec![FaultKind::PhaseNeutral];
    let min = grid
        .short_circuit(&ShortCircuitOptions {
            case: FaultCase::Min,
            kinds: kinds.clone(),
            ..Default::default()
        })
        .unwrap();
    let max = grid.short_circuit(&ShortCircuitOptions { kinds, ..Default::default() }).unwrap();
    let at =
        |t: &gridflow::ShortCircuitTable| t.terminals[t.row(2, FaultKind::PhaseNeutral).unwrap()].to_string();
    assert_eq!(at(&min), "bn");
    assert_eq!(at(&max), "cn");
}

#[test]
fn node_selection_and_validation() {
    let grid = mv();
    let t = grid.short_circuit(&ShortCircuitOptions { nodes: Some(vec![3]), ..Default::default() }).unwrap();
    assert!(t.node.iter().all(|&n| n == 3));
    assert_eq!(t.len(), 4);
    assert!(t.ik.iter().chain(&t.ip).chain(&t.ith).all(|x| x.is_finite() && *x > 0.0));

    let bad = ShortCircuitOptions {
        fault_r_ohm: -1.0,
        duration_s: 0.0,
        nodes: Some(vec![99]),
        ..Default::default()
    };
    let err = grid.short_circuit(&bad).unwrap_err();
    let fields: Vec<_> = err.problems().iter().map(|p| (p.field, p.rule)).collect();
    assert_eq!(err.problems().len(), 3, "{err}");
    assert!(fields.contains(&(Some("fault_r_ohm"), "out_of_range")));
    assert!(fields.contains(&(Some("duration_s"), "out_of_range")));
    assert!(fields.contains(&(None, "unknown_node")));

    let err =
        grid.fault(&Fault::new(2, FaultKind::PhaseNeutral), &ShortCircuitOptions::default()).unwrap_err();
    assert_eq!(err.problems()[0].rule, "missing_terminal", "{err}");
    let err =
        grid.fault(&Fault::between(2, &[Terminal::A], false), &ShortCircuitOptions::default()).unwrap_err();
    assert_eq!(err.problems()[0].rule, "no_fault_loop", "{err}");
}

#[test]
fn a_transformer_carries_the_correction_factor() {
    let grid = Grid::from_json(
        r#"{"nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {"n": {}}}],
        "sources": [{"id": 9, "node": 1, "sk_va": 1e8, "rx_ratio": 0.1}],
        "transformers": [{"id": 5, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 630000,
          "uk": 0.06, "pk_w": 6500, "winding_from": "d", "winding_to": "yn", "clock": 5}]}"#,
    )
    .unwrap();
    let zb = 400.0 * 400.0 / 630e3;
    let (rt, xt) = (6500.0 / 630e3, (0.06f64.powi(2) - (6500.0f64 / 630e3).powi(2)).sqrt());
    let three = |options: &ShortCircuitOptions| {
        let t = grid.short_circuit(options).unwrap();
        t.ik[t.row(2, FaultKind::ThreePhase).unwrap()]
    };
    let zq = {
        let z = 1.1 * 400.0 * 400.0 / 1e8;
        let x = z / 1.01f64.sqrt();
        C::new(0.1 * x, x)
    };
    let kt = 0.95 * 1.1 / (1.0 + 0.6 * xt);
    let e = 1.1 * 400.0 / 3f64.sqrt();
    close(three(&ShortCircuitOptions::default()), e / (zq + C::new(rt, xt) * zb * kt).norm(), 1e-9);
    let off = ShortCircuitOptions { transformer_correction: false, ..Default::default() };
    close(three(&off), e / (zq + C::new(rt, xt) * zb).norm(), 1e-9);
}

#[test]
fn one_fault_in_detail() {
    let grid = mv();
    let options = ShortCircuitOptions::default();
    let t = grid.short_circuit(&options).unwrap();
    let f = grid.fault(&Fault::new(2, FaultKind::ThreePhase), &options).unwrap();
    close(f.ik(), t.ik[t.row(2, FaultKind::ThreePhase).unwrap()], 1e-12);
    let b = f.solution().branches();
    let row = |id| (0..b.len()).find(|&k| b.id[k] == id).unwrap();
    close(b.i_from[row(10)], f.ik(), 1e-9);
    assert!(b.i_from[row(11)] < 1e-9 * f.ik());
    let n = f.solution().nodes();
    for k in (0..n.len()).filter(|&k| n.node[k] == 2) {
        assert!(n.voltage[k].norm() < 1e-9 * 10e3, "{}", n.voltage[k]);
    }

    // A fault resistance lowers the current; the faulted conductors sit at Z_f·I.
    let rf = ShortCircuitOptions { fault_r_ohm: 2.0, ..Default::default() };
    let g = grid.fault(&Fault::new(2, FaultKind::PhaseEarth), &rf).unwrap();
    let plain = grid.fault(&Fault::new(2, FaultKind::PhaseEarth), &options).unwrap();
    assert!(g.ik() < plain.ik());
    let (terminal, current) = g.currents()[0];
    assert_eq!(terminal, Terminal::A);
    let n = g.solution().nodes();
    let k = (0..n.len()).find(|&k| n.node[k] == 2 && n.terminal[k] == Terminal::A).unwrap();
    assert!((n.voltage[k] - current * 2.0).norm() < 1e-9 * 10e3, "{} {}", n.voltage[k], current * 2.0);
}

#[test]
fn a_fault_without_a_current_path_is_an_error_naming_the_node() {
    // Node 1's neutral is solidly earthed: earthing it again closes no loop, the fault system is
    // singular, and the result is an error, not a NaN.
    let err = lv(None)
        .fault(&Fault::between(1, &[Terminal::N], true), &ShortCircuitOptions::default())
        .unwrap_err();
    let p = &err.problems()[0];
    assert_eq!((p.rule, p.id), ("no_fault_path", Some(1)), "{err}");
}

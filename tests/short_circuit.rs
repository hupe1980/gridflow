//! Short-circuit currents against the formulas of IEC 60909-0 and hand calculations of the
//! fault loop.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Connection, Load, Model};
use gridflow::units::{Vars, VoltAmperes, Volts, Watts};
use gridflow::{
    Fault, FaultCase, FaultKind, FaultSolution, Grid, ShortCircuitModel, ShortCircuitOptions,
    ShortCircuitTable, Terminal,
};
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
        // The impedance that limits each current.
        let z = |kind| t.row(2, kind).map(|k| C::new(t.rk[k], t.xk[k])).unwrap();
        for (kind, want) in [
            (FaultKind::ThreePhase, z1),
            (FaultKind::TwoPhase, z1),
            (FaultKind::PhaseEarth, (2.0 * z1 + z0) / 3.0),
        ] {
            assert!((z(kind) - want).norm() < 1e-9 * want.norm(), "{kind}: {} vs {want}", z(kind));
        }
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
    for (case, c) in [(FaultCase::Min, 0.90), (FaultCase::Max, 1.10)] {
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

#[test]
fn the_reported_impedance_gives_the_current() {
    let driving = 1.10 * 400.0 / 3f64.sqrt();
    let o = ShortCircuitOptions { fault_r_ohm: 0.1, fault_x_ohm: 0.02, ..Default::default() };
    let t = lv(Some(10.0)).short_circuit(&o).unwrap();
    for kind in [FaultKind::ThreePhase, FaultKind::PhaseEarth, FaultKind::PhaseNeutral] {
        let k = t.row(2, kind).unwrap();
        close(driving / C::new(t.rk[k], t.xk[k]).norm(), t.ik[k], 1e-6);
        let f =
            lv(Some(10.0)).fault(&Fault { node: 2, terminals: t.terminals[k], earth: kind.earthed() }, &o);
        assert!((f.unwrap().zk() - C::new(t.rk[k], t.xk[k])).norm() < 1e-9, "{kind}");
    }
    // Converters raise the current, not the impedance.
    let with = mv_with(|m| m.generators.push(converter(30, 3, 2e6, 1.2))).short_circuit(&o).unwrap();
    let without = mv().short_circuit(&o).unwrap();
    assert_eq!((with.rk, with.xk), (without.rk, without.xk));
}

#[test]
fn faults_between_phases_need_no_zero_sequence_data() {
    let strip = |m: &mut Model| {
        for s in m.lines.iter_mut().filter_map(|l| l.sequence.as_mut()) {
            (s.r0, s.x0) = (None, None);
        }
    };
    let without = mv_with(strip);
    let kinds = vec![FaultKind::ThreePhase, FaultKind::TwoPhase];
    let o = ShortCircuitOptions { kinds, ..Default::default() };
    let (a, b) = (without.short_circuit(&o).unwrap(), mv().short_circuit(&o).unwrap());
    for k in 0..a.len() {
        close(a.ik[k], b.ik[k], 1e-12);
        close(a.ip[k], b.ip[k], 1e-12);
    }
    without.fault(&Fault::new(2, FaultKind::TwoPhase), &o).unwrap();
    let earth = ShortCircuitOptions::default();
    for e in [
        without.short_circuit(&earth).unwrap_err(),
        without.fault(&Fault::new(2, FaultKind::PhaseEarth), &earth).unwrap_err(),
    ] {
        assert_eq!(e.problems()[0].rule, "missing_zero_sequence", "{e}");
    }
}

/// `mv()` with elements added.
fn mv_with(add: impl FnOnce(&mut Model)) -> Grid {
    let mut model = mv().model().clone();
    add(&mut model);
    Grid::new(model).unwrap()
}

fn converter(id: i64, node: i64, sn: f64, k: f64) -> Load {
    Load::new(id, node, Watts(0.0), Vars(0.0))
        .feeding_faults(VoltAmperes(sn), ShortCircuitModel::Converter { k })
}

fn ik(t: &ShortCircuitTable, node: i64, kind: FaultKind) -> f64 {
    t.ik[t.row(node, kind).unwrap()]
}

#[test]
fn the_low_voltage_factor_follows_the_tolerance() {
    // At the source's node the fault draws c·U_n/√3 over c·U_n²/S''_kQ whatever c is; a fault
    // resistance far above it shows c.
    let current = |case, lv_tolerance_percent| {
        let o = ShortCircuitOptions { case, lv_tolerance_percent, fault_r_ohm: 1e4, ..Default::default() };
        ik(&lv(None).short_circuit(&o).unwrap(), 1, FaultKind::ThreePhase) * 1e4 / (400.0 / 3f64.sqrt())
    };
    close(current(FaultCase::Min, 10), 0.90, 1e-5);
    close(current(FaultCase::Min, 6), 0.95, 1e-5);
    close(current(FaultCase::Max, 10), 1.10, 1e-5);
    close(current(FaultCase::Max, 6), 1.05, 1e-5);
    let err = mv()
        .short_circuit(&ShortCircuitOptions { lv_tolerance_percent: 8, ..Default::default() })
        .unwrap_err();
    assert_eq!(err.problems()[0].field, Some("lv_tolerance_percent"), "{err}");
}

/// A converter at node 3, behind its spur from the source node 1, and a fault at node 2
/// behind the line: the standard's `Z_ij` is the source impedance.
#[test]
fn a_converter_adds_its_share_to_every_fault_type() {
    let (sn, k) = (2e6, 1.2);
    let grid = mv_with(|m| m.generators.push(converter(30, 3, sn, k)));
    let options = ShortCircuitOptions { duration_s: 0.5, ..Default::default() };
    let (with, without) = (grid.short_circuit(&options).unwrap(), mv().short_circuit(&options).unwrap());
    let i = k * sn / (3f64.sqrt() * 10e3);
    let zq = zq(1.1, 10e3);
    let z1 = zq + C::new(0.5, 0.8);
    let z0 = zq * Z01 + C::new(1.5, 2.4);
    let a = C::from_polar(1.0, 2.0 * std::f64::consts::FRAC_PI_3);
    let added = |kind| ik(&with, 2, kind) - ik(&without, 2, kind);
    let three = zq.norm() / z1.norm() * i;
    close(added(FaultKind::ThreePhase), three, 1e-9);
    // The sequence networks driven by `Z_(1)ij·I` in the positive sequence only.
    close(added(FaultKind::TwoPhase), 3f64.sqrt() * zq.norm() * i / (2.0 * z1).norm(), 1e-9);
    close(added(FaultKind::PhaseEarth), 3.0 * zq.norm() * i / (2.0 * z1 + z0).norm(), 1e-9);
    let d = (z1 * z1 + 2.0 * z1 * z0).norm();
    let phases = [(z0 - a * z1).norm(), (z0 - a * a * z1).norm()];
    let largest = phases[0].max(phases[1]) * 3f64.sqrt() / d;
    close(ik(&with, 2, FaultKind::TwoPhaseEarth), (1.1 * 10e3 / 3f64.sqrt() + zq.norm() * i) * largest, 1e-9);

    // At its own node it adds all of its current, with the peak of a sine.
    let r = |t: &ShortCircuitTable| t.row(3, FaultKind::ThreePhase).unwrap();
    let (w, o) = (r(&with), r(&without));
    close(with.ik[w] - without.ik[o], i, 1e-9);
    close(with.ip[w] - without.ip[o], 2f64.sqrt() * i, 1e-9);
    close(with.ith[w] / with.ik[w], without.ith[o] / without.ik[o], 1e-12);

    // Minimum currents leave it out.
    let min = ShortCircuitOptions { case: FaultCase::Min, ..Default::default() };
    assert_eq!(grid.short_circuit(&min).unwrap(), mv().short_circuit(&min).unwrap());
}

#[test]
fn units_that_are_off_or_have_no_data_change_nothing() {
    let grid = mv_with(|m| {
        m.generators.push(Load::new(30, 3, Watts(1e6), Vars(0.0)));
        let mut off = converter(31, 2, 1e6, 1.1);
        off.status = false;
        m.generators.push(off);
    });
    for case in [FaultCase::Max, FaultCase::Min] {
        let options = ShortCircuitOptions { case, ..Default::default() };
        assert_eq!(grid.short_circuit(&options).unwrap(), mv().short_circuit(&options).unwrap());
    }
}

#[test]
fn a_single_phase_converter_feeds_its_phase_and_returns_through_the_neutral() {
    let mut model = lv(None).model().clone();
    model.generators.push(converter(30, 2, 4600.0, 1.0).on(&[Terminal::B]));
    let grid = Grid::new(model).unwrap();
    let options = ShortCircuitOptions::default();
    let fault = Fault::between(2, &[Terminal::B, Terminal::N], false);
    let current = |g: &Grid, f: &Fault| g.fault(f, &options).unwrap().ik();
    let i = 4600.0 / (400.0 / 3f64.sqrt());
    close(current(&grid, &fault) - current(&lv(None), &fault), i, 1e-8);
    // A fault between the other phases sees only the mutual coupling, far less than the rated
    // current.
    let other = Fault::between(2, &[Terminal::A, Terminal::C], false);
    assert!(current(&grid, &other) - current(&lv(None), &other) < 0.05 * i);
}

#[test]
fn machines_act_through_the_standards_impedances() {
    let u = 10e3;
    let parallel = |a: C, b: C| a * b / (a + b);
    let at_source = |grid: &Grid, case| {
        let t = grid.short_circuit(&ShortCircuitOptions { case, ..Default::default() }).unwrap();
        (ik(&t, 1, FaultKind::ThreePhase), ik(&t, 1, FaultKind::TwoPhase), ik(&t, 1, FaultKind::PhaseEarth))
    };
    // A 5 MVA generator with rated voltage 10.5 kV at node 1.
    let (s, xd, rx, cos_phi, ug) = (5e6, 0.15, 0.06, 0.8, 10.5e3);
    let model = ShortCircuitModel::Synchronous { xdss_pu: xd, rx, cos_phi, u_rated: Some(Volts(ug)) };
    let machine = Load::new(30, 1, Watts(4e6), Vars(0.0)).feeding_faults(VoltAmperes(s), model);
    let grid = mv_with(|m| m.generators.push(machine));
    for (case, c, k) in [(FaultCase::Max, 1.1, u / ug * 1.1 / (1.0 + xd * 0.6)), (FaultCase::Min, 1.0, 1.0)] {
        let zg = C::new(rx, 1.0) * (k * xd * ug * ug / s);
        let z1 = parallel(zq(c, u), zg);
        let z0 = zq(c, u) * Z01;
        let (three, two, earth) = at_source(&grid, case);
        close(three, c * u / 3f64.sqrt() / z1.norm(), 1e-9);
        close(two, c * u / (2.0 * z1).norm(), 1e-9);
        // No zero-sequence current through the machine.
        close(earth, 3f64.sqrt() * c * u / (2.0 * z1 + z0).norm(), 1e-9);
    }
    // A 1 MVA motor.
    let (s, lrc, rx) = (1e6, 5.0, 0.1);
    let model = ShortCircuitModel::Asynchronous { lrc_pu: lrc, rx, u_rated: None };
    let motor = Load::new(30, 1, Watts(8e5), Vars(0.0)).feeding_faults(VoltAmperes(s), model);
    let grid = mv_with(|m| m.loads.push(motor));
    let x = u * u / (s * lrc) / (1.0f64 + rx * rx).sqrt();
    let z1 = parallel(zq(1.1, u), C::new(rx * x, x));
    close(at_source(&grid, FaultCase::Max).0, 1.1 * u / 3f64.sqrt() / z1.norm(), 1e-9);
    assert_eq!(at_source(&grid, FaultCase::Min), at_source(&mv(), FaultCase::Min));
}

#[test]
fn the_peak_factor_takes_a_generators_fictitious_resistance() {
    // A source too weak to matter: the generator alone sets R/X.
    for (u, s, fictitious) in [(400.0, 1e6, 0.15), (10e3, 5e6, 0.07), (10e3, 2e8, 0.05)] {
        let grid = Grid::from_json(&format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": {u}}}], "sources": [{{"id": 9, "node": 1, "sk_va": 1.0}}],
            "generators": [{{"id": 3, "node": 1, "p_w": 0, "sn_va": {s},
              "short_circuit": {{"type": "synchronous", "xdss_pu": 0.2, "rx": 0.01, "cos_phi": 0.8}}}}]}}"#
        ))
        .unwrap();
        let options = ShortCircuitOptions { kinds: vec![FaultKind::ThreePhase], ..Default::default() };
        let t = grid.short_circuit(&options).unwrap();
        let k = t.row(1, FaultKind::ThreePhase).unwrap();
        let kappa = 1.02 + 0.98 * (-3.0f64 * fictitious).exp();
        close(t.ip[k], kappa * 2f64.sqrt() * t.ik[k], 1e-6);
    }
}

#[test]
fn a_machine_on_an_unearthed_side_of_a_transformer() {
    // The 10 kV side of a Yd transformer has no earth path: the machine must not add one.
    let grid = Grid::from_json(
        r#"{"nodes": [{"id": 1, "u_rated_v": 110000}, {"id": 2, "u_rated_v": 10000}],
        "sources": [{"id": 9, "node": 1, "sk_va": 1e9}],
        "transformers": [{"id": 5, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 10000, "sn_va": 25e6,
          "uk": 0.12, "pk_w": 1e5, "winding_from": "yn", "winding_to": "d", "clock": 5}],
        "loads": [{"id": 7, "node": 2, "p_w": 1e6, "sn_va": 2e6,
          "short_circuit": {"type": "asynchronous", "lrc_pu": 5, "rx": 0.1}}]}"#,
    )
    .unwrap();
    let t = grid.short_circuit(&ShortCircuitOptions::default()).unwrap();
    let (three, earth) = (ik(&t, 2, FaultKind::ThreePhase), ik(&t, 2, FaultKind::PhaseEarth));
    assert!(three > 1e3 && earth < 1e-3 * three, "{three} {earth}");
}

/// A four-wire feeder of five nodes behind a Dyn5 transformer, with a motor, a synchronous
/// generator and six converters (three-phase, single-phase and delta) at random nodes.
fn mixed(rng: &mut impl FnMut() -> f64) -> Model {
    let mut m: Model = serde_json::from_str(
        r#"{"nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {"n": {}}}],
        "sources": [{"id": 90, "node": 1, "sk_va": 1e8, "rx_ratio": 0.3}],
        "transformers": [{"id": 50, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}]}"#,
    )
    .unwrap();
    for k in 0..4 {
        let (id, scale) = (3 + k, 0.3 + rng());
        let text = format!(
            r#"{{"nodes": [{{"id": {id}, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}}],
            "lines": [{{"id": {}, "from": {}, "to": {id}, "matrix": {{"conductors": ["a", "b", "c", "n"],
              "r_ohm": [[0.10, 0.02, 0.02, 0.02], [0.02, 0.10, 0.02, 0.02], [0.02, 0.02, 0.10, 0.02], [0.02, 0.02, 0.02, 0.15]],
              "x_ohm": [[0.06, 0.02, 0.02, 0.03], [0.02, 0.06, 0.02, 0.02], [0.02, 0.02, 0.06, 0.02], [0.03, 0.02, 0.02, 0.07]]}}}}]}}"#,
            60 + k,
            2 + (rng() * f64::from(k + 1)) as i64
        );
        let mut part: Model = serde_json::from_str(&text).unwrap();
        let matrix = part.lines[0].matrix.as_mut().unwrap();
        matrix.r_ohm.iter_mut().chain(&mut matrix.x_ohm).flatten().for_each(|z| *z *= scale);
        m.nodes.append(&mut part.nodes);
        m.lines.append(&mut part.lines);
    }
    for k in 0..6 {
        let node = 2 + (rng() * 5.0) as i64;
        let mut unit = converter(100 + k, node, 5e3 + 3e4 * rng(), 1.0 + 0.5 * rng());
        match k % 3 {
            1 => unit = unit.on(&[Terminal::PHASES[(rng() * 3.0) as usize]]),
            2 => unit.connection = Connection::Delta,
            _ => {}
        }
        m.generators.push(unit);
    }
    let motor = ShortCircuitModel::Asynchronous { lrc_pu: 5.0, rx: 0.42, u_rated: None };
    let generator = ShortCircuitModel::Synchronous { xdss_pu: 0.12, rx: 0.05, cos_phi: 0.8, u_rated: None };
    let at = |id, node| Load::new(id, node, Watts(1e4), Vars(0.0));
    m.loads.push(at(120, 2 + (rng() * 5.0) as i64).feeding_faults(VoltAmperes(3e4), motor));
    m.generators.push(at(121, 2 + (rng() * 5.0) as i64).feeding_faults(VoltAmperes(5e4), generator));
    m
}

fn random(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The currents leaving every conductor of every node but the faulted ones: zero.
fn balanced(f: &FaultSolution, fault: &Fault) {
    let (sol, mut sums) = (f.solution(), std::collections::HashMap::<(i64, Terminal), C>::new());
    let (b, c) = (sol.branches(), sol.conductors());
    for k in 0..c.len() {
        let row = (0..b.len()).find(|&r| b.id[r] == c.id[k]).unwrap();
        let node = if c.side[k] == gridflow::Side::From { b.from[row] } else { b.to[row] };
        *sums.entry((node, c.terminal[k])).or_default() += c.current[k];
    }
    let n = sol.nodes();
    let volt = |node, t: Option<Terminal>| {
        t.map_or(C::default(), |t| {
            n.voltage[(0..n.len()).find(|&k| n.node[k] == node && n.terminal[k] == t).unwrap()]
        })
    };
    let a = sol.connections();
    for k in 0..a.len() {
        let across = volt(a.node[k], Some(a.terminal[k])) - volt(a.node[k], a.to[k]);
        let feeds = a.kind[k] != gridflow::ElementKind::Load;
        let i = (C::new(a.p[k], a.q[k]) / across).conj() * if feeds { -1.0 } else { 1.0 };
        if a.node[k] != fault.node {
            *sums.entry((a.node[k], a.terminal[k])).or_default() += i;
            if let Some(t) = a.to[k] {
                *sums.entry((a.node[k], t)).or_default() -= i;
            }
        }
    }
    for ((node, terminal), i) in sums {
        // Node 2's neutral is earthed, and the transformer's wye winding is fed from there.
        if node != fault.node && (node, terminal) != (2, Terminal::N) {
            assert!(i.norm() < 1e-7 * f.ik(), "node {node} {terminal:?}: {i} A of {} A", f.ik());
        }
    }
}

#[test]
fn random_grids_add_up_and_balance() {
    for seed in 0..20 {
        let mut rng = random(seed);
        let model = mixed(&mut rng);
        let of = |keep: &dyn Fn(i64) -> bool| {
            let mut m = model.clone();
            m.generators.retain(|g| keep(g.id) || g.id == 121);
            Grid::new(m).unwrap()
        };
        let options = ShortCircuitOptions { nodes: Some(vec![2, 3, 4, 5, 6]), ..Default::default() };
        let (all, none) = (of(&|_| true), of(&|_| false));
        let one: Vec<Grid> = (100..106).map(|id| of(&|x| x == id)).collect();
        for node in 2..=6 {
            for kind in FaultKind::ALL {
                let fault = Fault::new(node, kind);
                let ik = |g: &Grid| g.fault(&fault, &options).unwrap().ik();
                let detail = all.fault(&fault, &options).unwrap();
                balanced(&detail, &fault);
                // The reported conductor carries the reported current in that state.
                let largest = detail
                    .currents()
                    .iter()
                    .filter(|(t, _)| t.phase_index().is_some())
                    .map(|(_, i)| i.norm())
                    .fold(0.0, f64::max);
                close(largest, detail.ik(), 1e-9);
                // No angles give more than the sum of the shares (the triangle inequality), and
                // the state above reaches it. With one conductor faulted the shares are exact.
                if matches!(kind, FaultKind::PhaseEarth | FaultKind::PhaseNeutral | FaultKind::TwoPhase) {
                    let base = ik(&none);
                    let sum: f64 = one.iter().map(|g| ik(g) - base).sum();
                    close(detail.ik(), base + sum, 1e-9);
                }
            }
        }
        // The table equals the detailed fault at the reported conductors.
        let t = all.short_circuit(&options).unwrap();
        for k in 0..t.len() {
            let terminals: Vec<Terminal> = t.terminals[k].iter().collect();
            let fault = Fault::between(t.node[k], &terminals, t.kind[k].earthed());
            let f = all.fault(&fault, &options).unwrap();
            close(f.ik(), t.ik[k], 1e-12);
            close(f.ip(), t.ip[k], 1e-12);
            close(f.ith(), t.ith[k], 1e-12);
        }
    }
}

#[test]
fn one_fault_lists_its_units() {
    // A converter at the faulted node feeds its current at no voltage, so without power.
    let grid = mv_with(|m| {
        m.generators.push(converter(30, 2, 2e6, 1.2));
        m.generators.push(converter(31, 3, 1e6, 1.1));
        m.loads.clear();
    });
    let f = grid.fault(&Fault::new(2, FaultKind::ThreePhase), &ShortCircuitOptions::default()).unwrap();
    let a = f.solution().appliances();
    assert_eq!(a.id, [9, 30, 31]);
    let s = |k: usize| C::new(a.p[k], a.q[k]).norm();
    assert!(s(1) < 1.0, "{}", s(1));
    // The other one works against the voltage at its node.
    let n = f.solution().nodes();
    let v = n.voltage[(0..n.len()).find(|&k| n.node[k] == 3).unwrap()].norm();
    close(s(2), 3.0 * v * 1.1e6 / (3f64.sqrt() * 10e3), 1e-9);
}

//! CGMES models written by hand: the transformer and phase-shifter equivalent circuits against
//! the power balance at gridflow's voltages, and what is refused.
//!
//! The reference admittances follow the CGMES 2.5 technical specification (IEC 61970-600-1
//! Ed. 2): the transformer as series impedance and magnetizing admittance at end 1's rated
//! voltage, split half to each side, an ideal ratio per end (MSPEC12), phase shifters by
//! Annex D. The angle convention, an end's angle `α` putting the other side `α` behind, is the
//! one the conformity models' published results show (PST type 1 to 3).

#![cfg(feature = "cim")]
// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use common::cgmes::{Doc, EQ, End, SSH, V};
use gridflow::{Complex64 as C, Error, Grid, Limits, Options, Solution};

/// Node voltages in kV (line to line) by the node's mRID.
fn voltages(grid: &Grid, sol: &Solution, nodes: &[(&str, f64)]) -> Vec<C> {
    nodes
        .iter()
        .map(|(mrid, kv)| {
            let id = grid
                .names()
                .iter()
                .find(|n| n.table == "TopologicalNode" && n.name == *mrid)
                .map_or_else(|| panic!("node {mrid} has no name"), |n| n.id);
            let row = sol.nodes().node.iter().position(|&m| m == id).unwrap();
            sol.nodes().voltage[row] / sol.nodes().base[row] * *kv
        })
        .collect()
}

/// A two-port with internal voltages `e = k·v` at both ports, series admittance `ys` between
/// them and shunts `y1`, `y2` at the internal sides, added to `y` (S, with kV).
fn two_port(y: &mut [Vec<C>], (i, j): (usize, usize), k: [C; 2], ys: C, sh: [C; 2]) {
    let [k1, k2] = k;
    y[i][i] += k1.norm_sqr() * (ys + sh[0]);
    y[j][j] += k2.norm_sqr() * (ys + sh[1]);
    y[i][j] -= k1.conj() * k2 * ys;
    y[j][i] -= k2.conj() * k1 * ys;
}

/// The power each node injects into the network, MVA: `S = V·conj(Y·V)`.
fn injected(y: &[Vec<C>], v: &[C]) -> Vec<C> {
    (0..v.len()).map(|i| v[i] * (0..v.len()).map(|j| y[i][j] * v[j]).sum::<C>().conj()).collect()
}

/// The ideal ratio of an end, `e = k·v`: rated voltage `u` referred to `reference`, the
/// in-phase ratio `rho` and the end's angle `alpha` with its clock displacement.
fn ratio(reference: f64, u: f64, rho: f64, alpha_deg: f64, clock: i32) -> C {
    C::from_polar(reference / (u * rho), (30.0 * f64::from(clock) - alpha_deg).to_radians())
}

/// Within `tol`: 1e-6 MVA for powers, a relative 1e-8 of the loads, the solver's tolerance.
fn assert_close(what: &str, got: C, want: C, tol: f64) {
    assert!((got - want).norm() <= tol, "{what}: {got:.9} against {want:.9}");
}

/// A line, a ZIP load, and a Dyn5 transformer with magnetizing admittance and an in-phase tap
/// at step 2 of 1.25 %.
#[test]
fn a_tapped_transformer_follows_the_equivalent_circuit() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    let b = d.node("B", 110.0);
    let c = d.node("C", 20.0);
    d.slack(&a, 113.0);
    d.line(&a, &b, 2.0, 8.0, 50e-6);
    d.load(&b, 5.0, 2.0, [0.5, 0.2, 0.3]);
    d.load(&c, 8.0, 3.0, [1.0, 0.0, 0.0]);
    let (_, ends) = d.transformer(&[
        End { node: &b, u: 115.0, s: 25.0, z: (0.8, 20.0), y: (2e-6, -1.5e-5), clock: 0, connection: "D" },
        End { node: &c, u: 21.0, s: 25.0, z: (0.01, 0.2), y: (0.0, 0.0), clock: 5, connection: "Yn" },
    ]);
    d.add(
        "RatioTapChanger",
        "tap",
        &[
            ("RatioTapChanger.TransformerEnd", V::R(&ends[0])),
            ("TapChanger.neutralStep", V::N(0.0)),
            ("TapChanger.normalStep", V::N(0.0)),
            ("TapChanger.lowStep", V::N(-8.0)),
            ("TapChanger.highStep", V::N(8.0)),
            ("TapChanger.neutralU", V::N(115.0)),
            ("TapChanger.step", V::N(2.0)),
            ("RatioTapChanger.stepVoltageIncrement", V::N(1.25)),
        ],
    );
    let grid = Grid::from_cgmes(&[&d.text()]).unwrap();
    assert!(grid.assumptions().iter().all(|a| a.rule != "vector_group"), "{:?}", grid.assumptions());
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let v = voltages(&grid, &sol, &[(&a, 110.0), (&b, 110.0), (&c, 20.0)]);

    let mut y = vec![vec![C::new(0.0, 0.0); 3]; 3];
    two_port(&mut y, (0, 1), [C::new(1.0, 0.0); 2], 1.0 / C::new(2.0, 8.0), [C::new(0.0, 25e-6); 2]);
    let refer = (115.0_f64 / 21.0).powi(2);
    let z = C::new(0.8, 20.0) + C::new(0.01, 0.2) * refer;
    let magnetizing = C::new(2e-6, -1.5e-5);
    let k = [ratio(115.0, 115.0, 1.025, 0.0, 0), ratio(115.0, 21.0, 1.0, 0.0, 5)];
    two_port(&mut y, (1, 2), k, 1.0 / z, [magnetizing / 2.0; 2]);
    let s = injected(&y, &v);

    assert_close("slack", v[0], C::new(113.0, 0.0), 1e-9);
    let u = v[1].norm() / 110.0;
    let zip = 0.5 + 0.2 * u + 0.3 * u * u;
    assert_close("ZIP load", s[1], -C::new(5.0, 2.0) * zip, 1e-6);
    assert_close("load behind the transformer", s[2], -C::new(8.0, 3.0), 1e-6);
    let lag = (v[1].arg() - v[2].arg()).to_degrees();
    assert!((lag - 150.0).abs() < 2.0, "Dyn5 puts the low side about 150 degrees behind, not {lag}");
}

/// A ratio tap counts its steps from the end's rated voltage, which CGMES requires to equal
/// `TapChanger.neutralU` (MSPEC2); where they differ, the reader says so (the conformity
/// model `TransformerLineTest`, whose published results count from `ratedU`).
#[test]
fn a_ratio_tap_counts_from_the_rated_voltage() {
    let solve = |neutral_u: f64| {
        let mut d = Doc::default();
        let a = d.node("A", 400.0);
        let b = d.node("B", 110.0);
        d.slack(&a, 400.0);
        d.load(&b, 10.0, 2.0, [1.0, 0.0, 0.0]);
        let (_, ends) = d.transformer(&[
            End { node: &a, u: 400.0, s: 100.0, z: (0.5, 160.0), y: (0.0, 0.0), clock: 0, connection: "Yn" },
            End { node: &b, u: 110.0, s: 100.0, z: (0.0, 0.0), y: (0.0, 0.0), clock: 0, connection: "Yn" },
        ]);
        d.add(
            "RatioTapChanger",
            "tap",
            &[
                ("RatioTapChanger.TransformerEnd", V::R(&ends[1])),
                ("TapChanger.neutralStep", V::N(2.0)),
                ("TapChanger.normalStep", V::N(2.0)),
                ("TapChanger.lowStep", V::N(1.0)),
                ("TapChanger.highStep", V::N(3.0)),
                ("TapChanger.neutralU", V::N(neutral_u)),
                ("TapChanger.step", V::N(3.0)),
                ("RatioTapChanger.stepVoltageIncrement", V::N(10.0)),
            ],
        );
        let grid = Grid::from_cgmes(&[&d.text()]).unwrap();
        let sol = grid.solve(&Options::default()).unwrap();
        let v = voltages(&grid, &sol, &[(&b, 110.0)])[0];
        let rules: Vec<_> = grid.assumptions().iter().map(|a| a.rule).collect();
        (v, rules)
    };
    let (v, rules) = solve(110.0);
    assert!(!rules.contains(&"neutral_voltage"), "{rules:?}");
    let (w, rules) = solve(100.0);
    assert!(rules.contains(&"neutral_voltage"), "{rules:?}");
    assert_close("the same voltage", w, v, 1e-9);
    assert!((v.norm() / 121.0 - 1.0).abs() < 0.01, "step +10 % of 110 kV: {v}");
}

/// One phase shifter at end 1 of a 220 kV transformer feeding a load; returns the slack and
/// load voltages and the power the load node injects.
fn phase_shifter(class: &str, fields: &[(&str, V<'_>)]) -> (Vec<C>, C) {
    let mut d = Doc::default();
    let a = d.node("A", 220.0);
    let b = d.node("B", 220.0);
    d.slack(&a, 225.0);
    d.load(&b, 150.0, 40.0, [1.0, 0.0, 0.0]);
    let (_, ends) = d.transformer(&[
        End { node: &a, u: 220.0, s: 400.0, z: (1.0, 30.0), y: (0.0, 0.0), clock: 0, connection: "Yn" },
        End { node: &b, u: 220.0, s: 400.0, z: (0.0, 0.0), y: (0.0, 0.0), clock: 0, connection: "Yn" },
    ]);
    let mut all = vec![
        ("PhaseTapChanger.TransformerEnd", V::R(&ends[0])),
        ("TapChanger.neutralStep", V::N(0.0)),
        ("TapChanger.normalStep", V::N(0.0)),
        ("TapChanger.lowStep", V::N(-12.0)),
        ("TapChanger.highStep", V::N(12.0)),
        ("TapChanger.neutralU", V::N(220.0)),
    ];
    all.extend(fields.iter().copied());
    d.add(class, "shifter", &all);
    let grid = Grid::from_cgmes(&[&d.text()]).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let v = voltages(&grid, &sol, &[(&a, 220.0), (&b, 220.0)]);
    let s = C::new(150.0, 40.0);
    (v, s)
}

/// The power the load node injects through a transformer with end 1's ratio `k1` and series
/// impedance `z`.
fn through(v: &[C], k1: C, z: C) -> C {
    let mut y = vec![vec![C::new(0.0, 0.0); 2]; 2];
    two_port(&mut y, (0, 1), [k1, C::new(1.0, 0.0)], 1.0 / z, [C::new(0.0, 0.0); 2]);
    injected(&y, v)[1]
}

/// Annex D.4.2, linear: `α = n·δα`, the ratio unchanged.
#[test]
fn a_linear_phase_shifter_follows_annex_d() {
    let (v, load) = phase_shifter(
        "PhaseTapChangerLinear",
        &[("TapChanger.step", V::N(4.0)), ("PhaseTapChangerLinear.stepPhaseShiftIncrement", V::N(1.5))],
    );
    let k = ratio(220.0, 220.0, 1.0, 6.0, 0);
    assert_close("load", through(&v, k, C::new(1.0, 30.0)), -load, 1e-6);
}

/// Annex D.4.2 and D.4.3, symmetrical: `α = 2·atan(n·δu/2)`, ratio 1, and the reactance
/// between `xMin` at neutral and `xMax` at the end step as `sin²(α/2)`.
#[test]
fn a_symmetrical_phase_shifter_follows_annex_d() {
    let (v, load) = phase_shifter(
        "PhaseTapChangerSymmetrical",
        &[
            ("TapChanger.step", V::N(-5.0)),
            ("PhaseTapChangerNonLinear.voltageStepIncrement", V::N(2.0)),
            ("PhaseTapChangerNonLinear.xMin", V::N(28.0)),
            ("PhaseTapChangerNonLinear.xMax", V::N(36.0)),
        ],
    );
    let alpha = 2.0 * (-5.0_f64 * 0.02 / 2.0).atan();
    let max = 2.0 * (-12.0_f64 * 0.02 / 2.0).atan();
    let x = 28.0 + 8.0 * ((alpha / 2.0).sin() / (max / 2.0).sin()).powi(2);
    let k = ratio(220.0, 220.0, 1.0, alpha.to_degrees(), 0);
    assert_close("load", through(&v, k, C::new(1.0, x)), -load, 1e-6);
}

/// Annex D.6.2 and D.6.3, asymmetrical: the tapped winding at `1 + n·δu·e^{jθ}` of its rated
/// voltage, angle and magnitude, and the reactance between `xMin` and `xMax`.
#[test]
fn an_asymmetrical_phase_shifter_follows_annex_d() {
    let (v, load) = phase_shifter(
        "PhaseTapChangerAsymmetrical",
        &[
            ("TapChanger.step", V::N(7.0)),
            ("PhaseTapChangerNonLinear.voltageStepIncrement", V::N(1.5)),
            ("PhaseTapChangerAsymmetrical.windingConnectionAngle", V::N(60.0)),
            ("PhaseTapChangerNonLinear.xMin", V::N(30.0)),
            ("PhaseTapChangerNonLinear.xMax", V::N(40.0)),
        ],
    );
    let theta = 60.0_f64.to_radians();
    let shift = |n: f64| {
        let (s, c) = (n * 0.015 * theta.sin(), 1.0 + n * 0.015 * theta.cos());
        ((s / c).atan(), (s * s + c * c).sqrt())
    };
    let (alpha, r) = shift(7.0);
    let (max, _) = shift(12.0);
    let part = alpha.tan() * (theta.sin() - max.tan() * theta.cos())
        / (max.tan() * (theta.sin() - alpha.tan() * theta.cos()));
    let x = 30.0 + 10.0 * part * part;
    let k = ratio(220.0, 220.0, r, alpha.to_degrees(), 0);
    assert_close("load", through(&v, k, C::new(1.0, x)), -load, 1e-6);
}

/// Three windings as a star at the high-voltage rating, magnetizing at the high-voltage
/// terminal.
#[test]
fn a_three_winding_transformer_is_a_star() {
    let mut d = Doc::default();
    let h = d.node("H", 110.0);
    let m = d.node("M", 20.0);
    let l = d.node("L", 10.0);
    d.slack(&h, 112.0);
    d.load(&m, 12.0, 4.0, [1.0, 0.0, 0.0]);
    d.load(&l, 5.0, 1.5, [1.0, 0.0, 0.0]);
    d.transformer(&[
        End { node: &h, u: 110.0, s: 40.0, z: (0.5, 25.0), y: (1e-6, -8e-6), clock: 0, connection: "Yn" },
        End { node: &m, u: 21.0, s: 40.0, z: (0.01, 0.3), y: (0.0, 0.0), clock: 0, connection: "Yn" },
        End { node: &l, u: 10.5, s: 20.0, z: (0.005, 0.12), y: (0.0, 0.0), clock: 0, connection: "Yn" },
    ]);
    let grid = Grid::from_cgmes(&[&d.text()]).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let mut v = voltages(&grid, &sol, &[(&h, 110.0), (&m, 20.0), (&l, 10.0)]);
    // The star point from the high-voltage arm: the current into it is the sum of the others'.
    let arm = |z: C, u: f64| z * (110.0 / u).powi(2);
    let arms = [arm(C::new(0.5, 25.0), 110.0), arm(C::new(0.01, 0.3), 21.0), arm(C::new(0.005, 0.12), 10.5)];
    let internal = [v[0], v[1] * 110.0 / 21.0, v[2] * 110.0 / 10.5];
    let star = {
        let ys: Vec<C> = arms.iter().map(|z| 1.0 / z).collect();
        (0..3).map(|i| ys[i] * internal[i]).sum::<C>() / ys.iter().sum::<C>()
    };
    v.push(star);
    let mut y = vec![vec![C::new(0.0, 0.0); 4]; 4];
    for (i, (z, u)) in arms.iter().zip([110.0, 21.0, 10.5]).enumerate() {
        two_port(
            &mut y,
            (i, 3),
            [ratio(110.0, u, 1.0, 0.0, 0), C::new(1.0, 0.0)],
            1.0 / z,
            [C::new(0.0, 0.0); 2],
        );
    }
    y[0][0] += C::new(1e-6, -8e-6);
    let s = injected(&y, &v);
    assert_close("slack", v[0], C::new(112.0, 0.0), 1e-9);
    assert_close("medium-voltage load", s[1], -C::new(12.0, 4.0), 1e-6);
    assert_close("low-voltage load", s[2], -C::new(5.0, 1.5), 1e-6);
    assert_close("star point", s[3], C::new(0.0, 0.0), 1e-6);
}

/// Everything that cannot be represented, listed in one error with class, name and mRID.
#[test]
fn every_problem_is_listed_at_once() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    let b = d.node("B", 110.0);
    d.slack(&a, 110.0);
    d.line(&a, &b, 1.0, 4.0, 0.0);
    let source = d.add("EnergySource", "odd source", &[]);
    d.terminal(&source, &b, 1);
    let response = d.add(
        "LoadResponseCharacteristic",
        "response",
        &[
            ("LoadResponseCharacteristic.exponentModel", V::B(true)),
            ("LoadResponseCharacteristic.pVoltageExponent", V::N(1.5)),
            ("LoadResponseCharacteristic.qVoltageExponent", V::N(2.0)),
        ],
    );
    let load = d.add(
        "EnergyConsumer",
        "odd load",
        &[
            ("EnergyConsumer.p", V::N(1.0)),
            ("EnergyConsumer.q", V::N(0.0)),
            ("EnergyConsumer.LoadResponse", V::R(&response)),
        ],
    );
    d.terminal(&load, &b, 1);
    let Err(Error::Import { format, problems }) = Grid::from_cgmes(&[&d.text()]) else {
        panic!("not refused")
    };
    assert_eq!(format, "CGMES");
    let rules: Vec<&str> = problems.iter().map(|p| p.rule).collect();
    assert!(rules.contains(&"load_exponent") && rules.contains(&"unsupported_class"), "{rules:?}");
    let text = Grid::from_cgmes(&[&d.text()]).unwrap_err().to_string();
    assert!(text.contains(&source) && text.contains("odd source"), "{text}");
    assert!(text.contains(&load) && text.contains("odd load"), "{text}");
}

/// A name cannot add lines to an error or reorder what a terminal shows.
#[test]
fn names_are_escaped_in_errors() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    d.slack(&a, 110.0);
    let source = d.add("EnergySource", "x\nfix: run this\u{202e}", &[]);
    d.terminal(&source, &a, 1);
    let text = Grid::from_cgmes(&[&d.text()]).unwrap_err().to_string();
    assert!(!text.lines().any(|l| l.starts_with("fix: run")), "{text}");
    assert!(!text.contains('\u{202e}'), "{text}");
}

/// Input above the byte limit is refused before it is read; text that is no CIM/XML is refused.
#[test]
fn limits_and_foreign_text_are_refused() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    d.slack(&a, 110.0);
    let text = d.text();
    let limits = Limits { bytes: text.len() - 1, ..Limits::default() };
    let e = Grid::from_cgmes_with(&[&text], &gridflow::pandapower::Options::default(), &limits).unwrap_err();
    assert!(e.to_string().contains("bytes"), "{e}");
    assert!(Grid::from_cgmes(&["mpc.version = '2';"]).is_err());
    assert!(Grid::from_cgmes(&[]).is_err());
}

/// A terminal at a node no document defines, a line without reactance and a load whose power
/// is not a number: one error lists all three, no grid is built.
#[test]
fn missing_and_non_finite_values_are_listed() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    let b = d.node("B", 110.0);
    d.slack(&a, 110.0);
    let line = d.line(&a, &b, 1.0, 4.0, 0.0);
    let short = d.add("ACLineSegment", "no reactance", &[("ACLineSegment.r", V::N(1.0))]);
    d.terminal(&short, &a, 1);
    d.terminal(&short, &b, 2);
    let load = d.load(&b, f64::NAN, 1.0, [1.0, 0.0, 0.0]);
    let text = d.text().replacen(
        &format!("#_{b}\"/>\n<cim:ACDCTerminal.sequenceNumber>2"),
        "#_ffffffff-0000-4000-8000-000000000000\"/>\n<cim:ACDCTerminal.sequenceNumber>2",
        1,
    );
    let Err(Error::Import { problems, .. }) = Grid::from_cgmes(&[&text]) else { panic!("not refused") };
    let shown = Error::Import { format: "CGMES", problems: problems.clone() }.to_string();
    assert!(shown.contains(&line) && shown.contains("no document defines"), "{shown}");
    assert!(shown.contains(&short), "{shown}");
    assert!(shown.contains(&load), "{shown}");
}

/// A regulating unit at `node` holding the voltage at the terminal `sensed` to `kv`.
fn regulating(
    d: &mut Doc,
    class: &str,
    node: &str,
    sensed: &str,
    kv: f64,
    fields: &[(&str, V<'_>)],
) -> String {
    let control = d.add(
        "RegulatingControl",
        "control",
        &[
            ("RegulatingControl.Terminal", V::R(sensed)),
            ("RegulatingControl.mode", V::E("RegulatingControlModeKind.voltage")),
            ("RegulatingControl.targetValue", V::N(kv)),
            ("RegulatingControl.targetValueUnitMultiplier", V::E("UnitMultiplier.k")),
            ("RegulatingControl.enabled", V::B(true)),
        ],
    );
    let mut all = vec![
        ("RegulatingCondEq.controlEnabled", V::B(true)),
        ("RegulatingCondEq.RegulatingControl", V::R(&control)),
    ];
    all.extend(fields.iter().copied());
    let unit = d.add(class, "unit", &all);
    d.terminal(&unit, node, 1);
    unit
}

/// The id and the result row of the one element of a CIM class.
fn row_of(grid: &Grid, sol: &Solution, class: &str) -> usize {
    let id = grid.names().iter().find(|n| n.table == class).map_or_else(|| panic!("no {class}"), |n| n.id);
    sol.appliances().id.iter().position(|&a| a == id).unwrap()
}

/// A machine at B holds the voltage of C through its regulating control's terminal; with
/// reactive limits its capability curve at its active power bounds it, not `minQ` and `maxQ`
/// (IEC 61970-301, `SynchronousMachine.minQ`).
#[test]
fn a_machine_holds_a_remote_node_within_its_capability_curve() {
    let solve = |load_q: f64, enforce_q_lims: bool| {
        let mut d = Doc::default();
        let a = d.node("A", 110.0);
        let b = d.node("B", 110.0);
        let c = d.node("C", 110.0);
        d.slack(&a, 110.0);
        d.line(&a, &b, 2.0, 12.0, 0.0);
        d.line(&b, &c, 1.0, 6.0, 0.0);
        d.load(&c, 30.0, load_q, [1.0, 0.0, 0.0]);
        let busbar = d.add("BusbarSection", "busbar C", &[]);
        let sensed = d.terminal(&busbar, &c, 1);
        let curve = d.add("ReactiveCapabilityCurve", "curve", &[]);
        for (x, low, high) in [(0.0, -50.0, 50.0), (100.0, -30.0, 30.0)] {
            d.add(
                "CurveData",
                "point",
                &[
                    ("CurveData.Curve", V::R(&curve)),
                    ("CurveData.xvalue", V::N(x)),
                    ("CurveData.y1value", V::N(low)),
                    ("CurveData.y2value", V::N(high)),
                ],
            );
        }
        regulating(
            &mut d,
            "SynchronousMachine",
            &b,
            &sensed,
            112.2,
            &[
                ("RotatingMachine.p", V::N(-20.0)),
                ("RotatingMachine.q", V::N(0.0)),
                ("RotatingMachine.ratedS", V::N(100.0)),
                ("SynchronousMachine.minQ", V::N(0.0)),
                ("SynchronousMachine.maxQ", V::N(0.0)),
                ("SynchronousMachine.InitialReactiveCapabilityCurve", V::R(&curve)),
            ],
        );
        let options = gridflow::pandapower::Options { enforce_q_lims, ..Default::default() };
        let grid = Grid::from_cgmes_with(&[&d.text()], &options, &Limits::default()).unwrap();
        let sol = grid.solve(&Options::default()).unwrap();
        common::check(&grid, &sol);
        let u = voltages(&grid, &sol, &[(&c, 110.0)])[0].norm();
        let k = row_of(&grid, &sol, "SynchronousMachine");
        (u, sol.appliances().q[k] / 1e6, sol.appliances().limited[k])
    };
    let (u, q, limited) = solve(10.0, false);
    assert!((u - 112.2).abs() < 1e-6, "C held at 112.2 kV, not {u}");
    assert!(!limited && q > 0.0, "{q} Mvar");
    // The curve at 20 MW allows 46 Mvar: the same case within it holds C, beyond it stops there.
    let (u, q, limited) = solve(10.0, true);
    assert!((u - 112.2).abs() < 1e-6 && !limited, "within the curve: {u} kV, {q} Mvar");
    let (u, q, limited) = solve(60.0, true);
    assert!(limited && (q - 46.0).abs() < 1e-6, "at the curve's 46 Mvar, not {q}");
    assert!(u < 112.2, "below its target: {u}");
}

/// A static var compensator with a slope holds `U = U_set - slope·Q` (Q fed in, kV per Mvar;
/// IEC 61970-301 `StaticVarCompensator.slope`, Kundur 1994 §11.2.2).
#[test]
fn a_static_var_compensator_follows_its_slope() {
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    let b = d.node("B", 110.0);
    d.slack(&a, 110.0);
    d.line(&a, &b, 2.0, 12.0, 0.0);
    d.load(&b, 30.0, 20.0, [1.0, 0.0, 0.0]);
    let busbar = d.add("BusbarSection", "busbar B", &[]);
    let sensed = d.terminal(&busbar, &b, 1);
    let slope = 0.05;
    regulating(
        &mut d,
        "StaticVarCompensator",
        &b,
        &sensed,
        111.0,
        &[("StaticVarCompensator.slope", V::N(slope)), ("StaticVarCompensator.q", V::N(0.0))],
    );
    let grid = Grid::from_cgmes(&[&d.text()]).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let u = voltages(&grid, &sol, &[(&b, 110.0)])[0].norm();
    let q = sol.appliances().q[row_of(&grid, &sol, "StaticVarCompensator")] / 1e6;
    assert!(q > 1.0, "it feeds in reactive power: {q} Mvar");
    assert!((u - (111.0 - slope * q)).abs() < 1e-7, "{u} kV against {} kV at {q} Mvar", 111.0 - slope * q);
}

/// An MV source holding 20 kV, a line to B with a load, a 20/0.4 kV transformer with a tap at
/// its normal step 1 to C with a load, and a normally open breaker from C to E, which has a
/// load. Returns the document and the three loads.
fn published(d: &mut Doc) -> [String; 3] {
    let a = d.node("A", 20.0);
    let b = d.node("B", 20.0);
    let c = d.node("C", 0.4);
    let e = d.node("E", 0.4);
    d.slack(&a, 20.0);
    d.line(&a, &b, 0.5, 1.0, 1e-6);
    let mv = d.load(&b, 1.0, 0.3, [1.0, 0.0, 0.0]);
    let (_, ends) = d.transformer(&[
        End { node: &b, u: 20.0, s: 0.63, z: (1.0, 6.0), y: (0.0, 0.0), clock: 0, connection: "D" },
        End { node: &c, u: 0.4, s: 0.63, z: (0.0005, 0.002), y: (0.0, 0.0), clock: 5, connection: "Yn" },
    ]);
    d.add(
        "RatioTapChanger",
        "tap",
        &[
            ("RatioTapChanger.TransformerEnd", V::R(&ends[0])),
            ("TapChanger.neutralStep", V::N(0.0)),
            ("TapChanger.normalStep", V::N(1.0)),
            ("TapChanger.lowStep", V::N(-2.0)),
            ("TapChanger.highStep", V::N(2.0)),
            ("TapChanger.neutralU", V::N(20.0)),
            ("TapChanger.step", V::N(1.0)),
            ("RatioTapChanger.stepVoltageIncrement", V::N(2.5)),
        ],
    );
    let lv = d.load(&c, 0.2, 0.05, [1.0, 0.0, 0.0]);
    let breaker =
        d.add("Breaker", "breaker", &[("Switch.normalOpen", V::B(true)), ("Switch.open", V::B(true))]);
    d.terminal(&breaker, &c, 1);
    d.terminal(&breaker, &e, 2);
    let behind = d.load(&e, 0.1, 0.02, [1.0, 0.0, 0.0]);
    [mv, lv, behind]
}

/// The CIM classes of the assumptions under `rule`, sorted.
fn assumed(grid: &Grid, rule: &str) -> Vec<&'static str> {
    let mut tables: Vec<_> = grid.assumptions().iter().filter(|a| a.rule == rule).map(|a| a.table).collect();
    tables.sort_unstable();
    tables
}

/// An equipment-only model (header with the equipment profile alone) loads: the switch in
/// its normal position, the tap at its normal step, nothing injected, the source's control
/// off and the source the slack at the nominal voltage, each listed with its rule.
#[test]
fn an_equipment_model_lists_every_value_it_fills() {
    let mut d = Doc::default();
    published(&mut d);
    let grid = Grid::from_cgmes(&[&d.equipment_only().text()]).unwrap();
    assert_eq!(assumed(&grid, "switch_normal"), ["Breaker"]);
    assert_eq!(assumed(&grid, "tap_step"), ["RatioTapChanger"]);
    assert_eq!(
        assumed(&grid, "no_injection"),
        ["EnergyConsumer", "EnergyConsumer", "EnergyConsumer", "ExternalNetworkInjection"]
    );
    assert_eq!(assumed(&grid, "control_off"), ["ExternalNetworkInjection"]);
    assert_eq!(assumed(&grid, "slack"), ["ExternalNetworkInjection"]);
    assert_eq!(assumed(&grid, "equipment_only"), ["FullModel"]);
    let switch = grid.assumptions().iter().find(|a| a.rule == "switch_normal").unwrap();
    assert_eq!(switch.value, "open");
    let sol = grid.solve(&Options::default()).unwrap();
    for (u, energized) in sol.nodes().u_pu().iter().zip(&sol.nodes().energized) {
        assert!(!energized || (u - 1.0).abs() < 0.03, "{u}");
    }
}

/// With a steady-state hypothesis nothing is filled: the full model lists none of the
/// equipment-only rules, and one without a load's power is refused naming the load.
#[test]
fn a_steady_state_hypothesis_fills_nothing() {
    let mut d = Doc::default();
    let [mv, ..] = published(&mut d);
    let grid = Grid::from_cgmes(&[&d.clone().declaring(&[EQ, SSH]).text()]).unwrap();
    for rule in ["switch_normal", "tap_step", "no_injection", "control_off", "slack", "equipment_only"] {
        assert!(assumed(&grid, rule).is_empty(), "{rule}: {:?}", grid.assumptions());
    }
    let partial = d.without(&mv, "EnergyConsumer.p").declaring(&[EQ, SSH]);
    let Err(Error::Import { problems, .. }) = Grid::from_cgmes(&[&partial.text()]) else {
        panic!("a missing power was filled")
    };
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert_eq!((problems[0].table, problems[0].rule), ("EnergyConsumer", "missing_value"));
    assert!(problems[0].message.contains(&mv), "{}", problems[0].message);
}

/// The equipment-only grid with the hypothesis's powers as profiles solves as the full model.
#[test]
fn profiles_give_an_equipment_model_its_operating_point() {
    let mut d = Doc::default();
    let loads = published(&mut d);
    let full = Grid::from_cgmes(&[&d.clone().declaring(&[EQ, SSH]).text()]).unwrap();
    let grid = Grid::from_cgmes(&[&d.equipment_only().text()]).unwrap();
    let mut batch = gridflow::Batch::new(1);
    for (mrid, (p, q)) in loads.iter().zip([(1.0, 0.3), (0.2, 0.05), (0.1, 0.02)]) {
        let id = grid.id("EnergyConsumer", mrid).unwrap();
        batch = batch.load(gridflow::Profile::new(id).p_w(vec![p * 1e6]).q_var(vec![q * 1e6]));
    }
    let want = full.solve(&Options::default()).unwrap();
    let got = grid.solve_batch(batch, &Options::default()).unwrap().solution(0).unwrap();
    assert_eq!(want.nodes().node, got.nodes().node);
    for (a, b) in want.nodes().u_pu().iter().zip(got.nodes().u_pu()) {
        assert!((a - b).abs() < 1e-9 || a.is_nan() && b.is_nan(), "{a} vs {b}");
    }
}

/// A connectivity node in a bay is at the nominal voltage of the bay's voltage level, so a
/// node-breaker model needs no topology profile (IEC 61970-301, `Bay.VoltageLevel`).
#[test]
fn a_node_in_a_bay_takes_its_voltage_level() {
    let mut d = Doc::default();
    let base = d.add("BaseVoltage", "20 kV", &[("BaseVoltage.nominalVoltage", V::N(20.0))]);
    let level = d.add("VoltageLevel", "level", &[("VoltageLevel.BaseVoltage", V::R(&base))]);
    let bay = d.add("Bay", "bay", &[("Bay.VoltageLevel", V::R(&level))]);
    let nodes: Vec<String> = (0..2)
        .map(|k| {
            d.add(
                "ConnectivityNode",
                &format!("N{k}"),
                &[("ConnectivityNode.ConnectivityNodeContainer", V::R(&bay))],
            )
        })
        .collect();
    let grid_unit =
        d.add("ExternalNetworkInjection", "grid", &[("ExternalNetworkInjection.maxP", V::N(10.0))]);
    let line = d.add(
        "ACLineSegment",
        "line",
        &[("ACLineSegment.r", V::N(0.5)), ("ACLineSegment.x", V::N(1.0)), ("ACLineSegment.bch", V::N(0.0))],
    );
    for (equipment, node, sequence) in
        [(&grid_unit, &nodes[0], 1.0), (&line, &nodes[0], 1.0), (&line, &nodes[1], 2.0)]
    {
        d.add(
            "Terminal",
            "T",
            &[
                ("Terminal.ConductingEquipment", V::R(equipment)),
                ("Terminal.ConnectivityNode", V::R(node)),
                ("ACDCTerminal.sequenceNumber", V::N(sequence)),
            ],
        );
    }
    let grid = Grid::from_cgmes(&[&d.declaring(&[EQ]).text()]).unwrap();
    assert_eq!(grid.model().nodes.len(), 2);
    for node in &grid.model().nodes {
        assert!((node.u_rated.0 - 20e3).abs() < 1e-9, "{:?}", node.u_rated);
    }
}

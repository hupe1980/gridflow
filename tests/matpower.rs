//! MATPOWER case files: the branch model against MATPOWER's equations, and what is refused.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::{Complex64 as C, Error, Grid, Limits, Options, Terminal, pandapower};

/// Three buses at 110 and 20 kV: a line with charging, a transformer with an off-nominal tap,
/// a phase shift and charging, a PV generator, a load and a shunt. Comments, a continuation and
/// `Inf` as MATPOWER files write them.
const THREE: &str = "function mpc = three
% a hand-written case
mpc.version = '2';
mpc.baseMVA = 100;
%% bus data
mpc.bus = [
\t1\t3\t0\t0\t0\t0\t1\t1.0\t0\t110\t1\t1.1\t0.9;
\t2\t2\t20\t5\t0\t0\t1\t1.0\t0\t110\t1\t1.1\t0.9;
\t3\t1\t60\t25\t0\t12\t1\t1.0\t0\t20\t1\t1.1\t0.9;  % capacitor bank
];
mpc.gen = [
\t1\t0\t0\tInf\t-Inf\t1.03\t100\t1\t300\t0;
\t2\t40\t0\t50\t-50\t1.01\t100\t1\t300\t0;
];
mpc.branch = [
\t1\t2\t0.02\t0.08\t0.06\t120\t120\t120\t0\t0\t1\t-360\t360;
\t2\t3\t0.005\t0.12\t0.04\t80\t80\t80\t0.975\t-4.5 ...
\t1\t-360\t360;
];
mpc.gencost = [2 0 0 3 0.1 5 0; 2 0 0 3 0.1 5 0];
";

/// MATPOWER's bus admittance matrix (User's Manual 8.0, §3.2, eqs. 3.2–3.4): per branch
/// `y_s = 1/(r + jx)`, tap `τ·e^{jθ}` at the from bus, charging `b` split at both ends.
fn ybus(
    branches: &[(usize, usize, f64, f64, f64, f64, f64)],
    shunts: &[(usize, C)],
    n: usize,
) -> Vec<Vec<C>> {
    let mut y = vec![vec![C::new(0.0, 0.0); n]; n];
    for &(f, t, r, x, b, tap, shift) in branches {
        let ys = C::new(1.0, 0.0) / C::new(r, x);
        let tau = if tap == 0.0 { 1.0 } else { tap };
        let a = C::from_polar(tau, shift.to_radians());
        let ytt = ys + C::new(0.0, b / 2.0);
        y[f][f] += ytt / (a * a.conj());
        y[f][t] += -ys / a.conj();
        y[t][f] += -ys / a;
        y[t][t] += ytt;
    }
    for &(k, s) in shunts {
        y[k][k] += s;
    }
    y
}

#[test]
fn the_branch_model_is_matpowers() {
    let grid = Grid::from_matpower(THREE).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let v: Vec<C> = [1, 2, 3]
        .map(|n| {
            let row = sol.nodes().node.iter().position(|&m| m == n).unwrap();
            sol.nodes().voltage[row] / sol.nodes().base[row]
        })
        .to_vec();
    let y = ybus(
        &[(0, 1, 0.02, 0.08, 0.06, 0.0, 0.0), (1, 2, 0.005, 0.12, 0.04, 0.975, -4.5)],
        &[(2, C::new(0.0, 0.12))],
        3,
    );
    // S = V·conj(Y·V) per unit of 100 MVA: what each bus injects.
    let s: Vec<C> = (0..3).map(|i| v[i] * (0..3).map(|j| y[i][j] * v[j]).sum::<C>().conj()).collect();
    assert!((v[0] - C::new(1.03, 0.0)).norm() < 1e-12, "slack {:?}", v[0]);
    assert!((v[1].norm() - 1.01).abs() < 1e-9, "PV magnitude {}", v[1].norm());
    assert!((s[1].re - (0.40 - 0.20)).abs() < 1e-9, "PV bus P {}", s[1].re);
    assert!((s[2] - C::new(-0.60, -0.25)).norm() < 1e-9, "PQ bus {:?}", s[2]);
}

#[test]
fn rows_are_named_and_assumptions_listed() {
    let text = THREE.replace("\t3\t1\t60\t25\t0\t12\t1\t1.0\t0\t20", "\t3\t1\t60\t25\t0\t12\t1\t1.0\t0\t0");
    let text = text.replace("0.06\t120", "-0.06\t120");
    let grid = Grid::from_matpower(&text).unwrap();
    assert!(grid.id("branch", "1").is_some() && grid.id("branch", "2").is_some());
    assert!(grid.id("gen", "2").is_some());
    assert!(grid.id("load", "3").is_some());
    let rules: Vec<(&str, &str)> = grid.assumptions().iter().map(|a| (a.table, a.rule)).collect();
    assert!(rules.contains(&("bus", "base_voltage")), "{rules:?}");
    assert!(rules.contains(&("branch", "negative_charging")), "{rules:?}");
    assert!(
        grid.assumptions()
            .iter()
            .all(|a| !a.message.starts_with("trafo") && !a.message.starts_with("ext_grid"))
    );
    // MATPOWER's results are per unit: the base voltage taken changes none of them.
    let a = Grid::from_matpower(THREE).unwrap().solve(&Options::default()).unwrap();
    let b = Grid::from_matpower(&THREE.replace("0\t20\t1", "0\t0\t1"))
        .unwrap()
        .solve(&Options::default())
        .unwrap();
    for n in [1, 2, 3] {
        assert!((a.u_pu(n, Terminal::A).unwrap() - b.u_pu(n, Terminal::A).unwrap()).abs() < 1e-9);
    }
}

#[test]
fn reactive_limits_apply_on_request() {
    let options = pandapower::Options { enforce_q_lims: true, ..Default::default() };
    let tight = THREE.replace("50\t-50\t1.01", "0\t0\t1.01");
    let free = Grid::from_matpower(&tight).unwrap().solve(&Options::default()).unwrap();
    let limited = Grid::from_matpower_with(&tight, &options, &Limits::default()).unwrap();
    let limited = limited.solve(&Options::default()).unwrap();
    assert!((free.u_pu(2, Terminal::A).unwrap() - 1.01).abs() < 1e-9);
    assert!((limited.u_pu(2, Terminal::A).unwrap() - 1.01).abs() > 1e-4);
}

#[test]
fn every_problem_of_a_case_is_listed() {
    let text = THREE
        .replace(
            "\t2\t2\t20\t5\t0\t0\t1\t1.0\t0\t110\t1\t1.1\t0.9;",
            "\t2\t2\t20\t5\t0\t0\t1\t1.0\t0\t110\t1\t1.1\t0.9;\n\t4\t1\t0;",
        )
        .replace("\t1\t2\t0.02\t0.08", "\t1\t2\t0.02\tNaN")
        .replace("mpc.branch = [\n", "mpc.branch = [\n\t3\t99\t0.01\t0.1\t0\t0\t0\t0\t0\t0\t1\t-360\t360;\n");
    let Err(Error::Import { format, problems }) = Grid::from_matpower(&text) else { panic!() };
    assert_eq!(format, "MATPOWER");
    let found: Vec<(&str, &str)> = problems.iter().map(|p| (p.table, p.rule)).collect();
    for expected in [("bus", "short_row"), ("branch", "not_finite"), ("branch", "unknown_bus")] {
        assert!(found.contains(&expected), "{expected:?} not in {found:?}");
    }
    let transformer = THREE.replace("0.12\t0.04\t80", "-0.12\t0.04\t80");
    let Err(Error::Import { problems, .. }) = Grid::from_matpower(&transformer) else { panic!() };
    assert_eq!(problems[0].rule, "negative");
    // A line may have a negative reactance: series compensation.
    assert!(Grid::from_matpower(&THREE.replace("0.02\t0.08", "0.02\t-0.01")).is_ok());
}

#[test]
fn text_that_is_no_case_is_refused() {
    for (text, expected) in [
        ("mpc.bus = [];", "mpc.baseMVA"),
        ("mpc.version = '3'; mpc.baseMVA = 100;", "version 3"),
        ("mpc.baseMVA = 100; mpc.bus = [1 3 x\u{1b}[2J];\nmpc.gen = [];\nmpc.branch = [];", "\\u{1b}"),
    ] {
        let Err(e @ Error::Parse { .. }) = Grid::from_matpower(text) else { panic!("{text}") };
        let shown = e.to_string();
        assert!(shown.contains(expected), "{shown}");
        assert!(!shown.contains('\u{1b}'), "{shown}");
    }
}

#[test]
fn the_limits_bound_a_case() {
    let small = Limits { bytes: 64, ..Limits::default() };
    assert!(matches!(
        Grid::from_matpower_with(THREE, &pandapower::Options::default(), &small),
        Err(Error::Limit { what: "bytes", .. })
    ));
    let few = Limits { elements: 4, ..Limits::default() };
    assert!(matches!(
        Grid::from_matpower_with(THREE, &pandapower::Options::default(), &few),
        Err(Error::Limit { what: "elements", .. })
    ));
}

//! Sensitivities agree with central differences of the power flow: phase voltages and
//! branch loadings, per watt and per var, three-phase and single-phase, symmetric and
//! asymmetric, with inverter controls.

use gridflow::model::{Load, LoadModel, PowerSpec};
use gridflow::{Error, Grid, Id, Options, SensitivityOptions, Symmetry, Terminal};

fn grid(path: &str) -> Grid {
    let text = std::fs::read_to_string(path).unwrap();
    if path.contains("oracle/") && path.ends_with(".input.json") {
        Grid::from_pgm_json(&text).unwrap()
    } else {
        Grid::from_json(&text).unwrap()
    }
}

/// Phase voltages (to the neutral where there is one) and loadings with `s` (W, var)
/// consumed at `node`.
fn state(grid: &Grid, node: Id, phase: Option<Terminal>, s: (f64, f64), o: &Options) -> (Vec<f64>, Vec<f64>) {
    let mut model = grid.model().clone();
    model.loads.push(Load {
        id: 999_999,
        node,
        status: true,
        connection: gridflow::model::Connection::default(),
        phases: phase.map(|p| vec![p]),
        p: PowerSpec::Total(s.0),
        q: PowerSpec::Total(s.1),
        model: LoadModel::Power,
        sn: None,
        control: None,
        short_circuit: None,
        storage: None,
    });
    let sol = Grid::new(model).unwrap().solve(o).unwrap();
    let nodes = sol.nodes();
    let u = (0..nodes.len())
        .filter(|&r| nodes.energized[r] && nodes.terminal[r] != Terminal::N)
        .map(|r| {
            let n = sol.voltage(nodes.node[r], Terminal::N).unwrap_or_default();
            (nodes.voltage[r] - n).norm()
        })
        .collect();
    let l = sol.branches().loading.iter().map(|l| l.unwrap_or(f64::NAN)).collect();
    (u, l)
}

fn agree(what: &str, analytic: &[f64], fd: &[f64]) {
    let scale = fd.iter().filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(scale > 0.0 || analytic.iter().all(|a| a.is_nan() || *a == 0.0), "{what}: all zero");
    for (r, (a, f)) in analytic.iter().zip(fd).enumerate() {
        if f.is_nan() {
            assert!(a.is_nan(), "{what} row {r}: {a} vs NaN");
            continue;
        }
        assert!((a - f).abs() <= 1e-5 * scale + 1e-12, "{what} row {r}: {a} vs {f} (scale {scale})");
    }
}

/// Analytic columns against central differences at three sites of each grid.
fn check(path: &str, phase: Option<Terminal>, symmetry: Symmetry) {
    let grid = grid(path);
    let solve = Options { tolerance: 1e-12, ..Options::default() }.symmetry(symmetry);
    let o = SensitivityOptions { phase, solve, ..SensitivityOptions::default() };
    let s = grid.sensitivities(&o).unwrap();
    assert!(!s.site.is_empty(), "{path}");
    let fd_solve = if phase.is_some() && symmetry == Symmetry::Auto {
        solve.symmetry(Symmetry::Asymmetric)
    } else {
        solve
    };
    let picks = [0, s.site.len() / 2, s.site.len() - 1];
    for &c in &picks {
        let site = s.site[c];
        let u_n = grid.model().nodes.iter().find(|n| n.id == site).unwrap().u_rated.0;
        let h = 10.0 * u_n / 400.0;
        let (rows, branches) = (s.rows(), s.branches());
        for (k, (du, dl)) in [(&s.du_dp, &s.dloading_dp), (&s.du_dq, &s.dloading_dq)].into_iter().enumerate()
        {
            let step = |x: f64| if k == 0 { (x, 0.0) } else { (0.0, x) };
            let (u1, l1) = state(&grid, site, phase, step(h), &fd_solve);
            let (u0, l0) = state(&grid, site, phase, step(-h), &fd_solve);
            let fd_u: Vec<f64> = u1.iter().zip(&u0).map(|(a, b)| (a - b) / (2.0 * h)).collect();
            let fd_l: Vec<f64> = l1.iter().zip(&l0).map(|(a, b)| (a - b) / (2.0 * h)).collect();
            let what = format!("{path} {phase:?} site {site} {}", if k == 0 { "P" } else { "Q" });
            agree(&format!("{what} voltage"), &du[c * rows..(c + 1) * rows], &fd_u);
            // The loading is the largest conductor current: where conductors tie (a balanced
            // branch) it has a kink, and the derivative is the forward one.
            let (_, lf) = state(&grid, site, phase, step(h / 100.0), &fd_solve);
            let base = state(&grid, site, phase, (0.0, 0.0), &fd_solve);
            let fwd: Vec<f64> = lf.iter().zip(&base.1).map(|(a, b)| (a - b) / (h / 100.0)).collect();
            let dl = &dl[c * branches..(c + 1) * branches];
            let scale = fd_l.iter().chain(&fwd).filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
            for r in 0..branches {
                let (a, f, w) = (dl[r], fd_l[r], fwd[r]);
                assert!(
                    f.is_nan() && a.is_nan()
                        || (a - f).abs() <= 1e-5 * scale + 1e-12
                        || (a - w).abs() <= 1e-3 * scale + 1e-12,
                    "{what} loading row {r}: {a} vs central {f}, forward {w}"
                );
            }
        }
    }
}

#[test]
fn symmetric_feeder_agrees_with_differences() {
    check("examples/feeder.json", None, Symmetry::Auto);
}

#[test]
fn unbalanced_grids_agree_with_differences() {
    for path in [
        "tests/data/oracle/mv_lv_unbalanced.input.json",
        "tests/data/oracle/mv_mesh.input.json",
        "tests/data/oracle/four_wire_multi_earthed.gridflow.json",
    ] {
        check(path, None, Symmetry::Asymmetric);
    }
}

#[test]
fn single_phase_sites_agree_with_differences() {
    check("tests/data/oracle/four_wire_radial.gridflow.json", Some(Terminal::B), Symmetry::Auto);
    check("examples/feeder.json", Some(Terminal::A), Symmetry::Auto);
}

#[test]
fn inverter_controls_respond_in_the_sensitivities() {
    check("tests/data/oracle/controls_feeder.gridflow.json", None, Symmetry::Auto);
}

#[test]
fn held_voltages_respond_in_the_sensitivities() {
    check("tests/data/oracle/regulated_free.input.json", None, Symmetry::Symmetric);
    check("tests/data/oracle/regulated_free.input.json", None, Symmetry::Asymmetric);
    check("tests/data/oracle/regulated_limited.input.json", None, Symmetry::Symmetric);
}

/// A watt of load lowers the voltage at its own node, and the operating point is the power flow.
#[test]
fn load_lowers_its_own_voltage_and_the_operating_point_is_the_power_flow() {
    let grid = grid("examples/feeder.json");
    let s = grid.sensitivities(&SensitivityOptions::default()).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    assert_eq!(s.solution.nodes(), sol.nodes());
    for (c, &site) in s.site.iter().enumerate() {
        let r = s.row(site, Terminal::A).unwrap();
        assert!(s.du_dp[c * s.rows() + r] < 0.0, "site {site}");
    }
}

#[test]
fn invalid_options_are_reported_together() {
    let grid = grid("examples/feeder.json");
    let o = SensitivityOptions {
        nodes: Some(vec![12345]),
        phase: Some(Terminal::B),
        solve: Options::default().symmetry(Symmetry::Symmetric),
    };
    let Err(Error::Invalid(p)) = grid.sensitivities(&o) else { panic!("invalid options accepted") };
    assert_eq!(p.len(), 2, "{p:?}");
}

/// A star of medium-voltage nodes: `count` nodes off one source node.
fn star(count: usize) -> Grid {
    let nodes: Vec<String> =
        (1..=count + 1).map(|i| format!(r#"{{"id": {i}, "u_rated_v": 10000}}"#)).collect();
    let lines: Vec<String> = (2..=count + 1)
        .map(|i| {
            format!(
                r#"{{"id": {}, "from": 1, "to": {i}, "sequence": {{"r1_ohm": 0.1, "x1_ohm": 0.1}}}}"#,
                100_000 + i
            )
        })
        .collect();
    let text = format!(
        r#"{{"nodes": [{}], "sources": [{{"id": 99999, "node": 1, "sk_va": 2e8}}], "lines": [{}]}}"#,
        nodes.join(","),
        lines.join(",")
    );
    Grid::from_json(&text).unwrap()
}

/// A site that is not energized has a zero column, and every entry is finite.
#[test]
fn a_dead_site_has_a_zero_column_and_every_entry_is_finite() {
    let mut model = grid("examples/feeder.json").model().clone();
    let line = model.lines.iter_mut().find(|l| l.to == 3).unwrap();
    line.to_status = false;
    let grid = Grid::new(model).unwrap();
    let s =
        grid.sensitivities(&SensitivityOptions { nodes: Some(vec![2, 3]), ..Default::default() }).unwrap();
    let dead = s.column(3).unwrap();
    for m in [&s.du_dp, &s.du_dq] {
        assert!(m.iter().all(|x| x.is_finite()));
        assert!(m[dead * s.rows()..(dead + 1) * s.rows()].iter().all(|&x| x == 0.0));
    }
    for (r, l) in s.loading.iter().enumerate() {
        for m in [&s.dloading_dp, &s.dloading_dq] {
            assert_eq!(m[dead * s.branches() + r].is_nan(), l.is_nan());
        }
    }
}

/// Matrices beyond the entry limit are refused before they are allocated; fewer sites pass.
#[test]
fn oversized_matrices_are_refused_and_fewer_sites_pass() {
    let grid = star(10_000);
    let Err(Error::Limit { what, .. }) = grid.sensitivities(&SensitivityOptions::default()) else {
        panic!("the entry limit did not apply")
    };
    assert_eq!(what, "sensitivity entries");
    let few =
        grid.sensitivities(&SensitivityOptions { nodes: Some(vec![2, 3]), ..Default::default() }).unwrap();
    assert_eq!(few.site, vec![2, 3]);
}

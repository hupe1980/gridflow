//! Sensitivities agree with central differences of the power flow: phase voltages and
//! branch loadings, per watt and per var, three-phase and single-phase, symmetric and
//! asymmetric, with inverter controls.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Load, LoadModel, PowerSpec};
use gridflow::units::Volts;
use gridflow::{Error, Grid, Id, Options, SensitivityOptions, SitePhase, Symmetry, Taps, Terminal};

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

/// `floor`: the rounding of the differences, for rows that hardly respond.
fn agree(what: &str, analytic: &[f64], fd: &[f64], floor: f64) {
    let scale = fd.iter().filter(|x| x.is_finite()).fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(scale > 0.0 || analytic.iter().all(|a| a.is_nan() || *a == 0.0), "{what}: all zero");
    for (r, (a, f)) in analytic.iter().zip(fd).enumerate() {
        if f.is_nan() {
            assert!(a.is_nan(), "{what} row {r}: {a} vs NaN");
            continue;
        }
        assert!((a - f).abs() <= 1e-5 * scale + floor, "{what} row {r}: {a} vs {f} (scale {scale})");
    }
}

/// Analytic columns against central differences at three sites of each grid.
fn check(path: &str, phase: Option<Terminal>, symmetry: Symmetry) {
    let grid = grid(path);
    let solve = Options { tolerance: 1e-12, ..Options::default() }.symmetry(symmetry);
    let site_phase = phase.map_or(SitePhase::Spread, SitePhase::One);
    let o = SensitivityOptions { phase: site_phase, solve, ..SensitivityOptions::default() };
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
            agree(&format!("{what} voltage"), &du[c * rows..(c + 1) * rows], &fd_u, 1e-12);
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
        phase: SitePhase::One(Terminal::B),
        transformers: Some(vec![20, 20, 54321]),
        solve: Options::default().symmetry(Symmetry::Symmetric),
    };
    let Err(Error::Invalid(p)) = grid.sensitivities(&o) else { panic!("invalid options accepted") };
    let rules: Vec<_> = p.iter().map(|p| p.rule).collect();
    let expected = ["unknown_node", "missing_tap", "duplicate", "unknown_transformer", "needs_asymmetric"];
    assert_eq!(rules, expected);
}

/// A star of medium-voltage nodes: `count` nodes off one source node.
fn star(count: usize) -> Grid {
    let nodes: Vec<String> =
        (1..=count + 1).map(|i| format!(r#"{{"id": {i}, "u_rated_v": 10000}}"#)).collect();
    let lines: Vec<String> = (2..=count + 1)
        .map(|i| {
            format!(
                r#"{{"id": {}, "from": 1, "to": {i}, "sequence": {{"r1_ohm": 0.1, "x1_ohm": 0.1,
                    "r0_ohm": 0.4, "x0_ohm": 0.4}}}}"#,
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
    let dead = s.column(3, None).unwrap();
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

/// Each phase of every site in one call gives the columns of the calls for one phase.
#[test]
fn each_phase_in_one_call_equals_the_calls_for_one_phase() {
    for path in [
        "tests/data/oracle/mv_lv_unbalanced.input.json",
        "tests/data/oracle/four_wire_radial.gridflow.json",
        "tests/data/oracle/controls_feeder.gridflow.json",
    ] {
        let grid = grid(path);
        let each =
            grid.sensitivities(&SensitivityOptions { phase: SitePhase::Each, ..Default::default() }).unwrap();
        let mut columns = 0;
        for p in Terminal::PHASES {
            let one = grid
                .sensitivities(&SensitivityOptions { phase: SitePhase::One(p), ..Default::default() })
                .unwrap();
            assert!(one.site_phase.iter().all(|&q| q == Some(p)));
            assert_eq!((&one.du_dtap, &one.u), (&each.du_dtap, &each.u), "{path}");
            for (c, &site) in one.site.iter().enumerate() {
                let e = each.column(site, Some(p)).unwrap();
                for (a, b, rows) in [
                    (&one.du_dp, &each.du_dp, one.rows()),
                    (&one.du_dq, &each.du_dq, one.rows()),
                    (&one.dloading_dp, &each.dloading_dp, one.branches()),
                    (&one.dloading_dq, &each.dloading_dq, one.branches()),
                ] {
                    let bits = |m: &[f64], c: usize| -> Vec<u64> {
                        m[c * rows..(c + 1) * rows].iter().map(|x| x.to_bits()).collect()
                    };
                    assert_eq!(bits(a, c), bits(b, e), "{path} site {site} {p}");
                }
                columns += 1;
            }
        }
        assert_eq!(columns, each.site.len(), "{path}");
    }
}

/// A node that lacks a phase has no column for it.
#[test]
fn each_phase_leaves_out_the_phases_a_node_lacks() {
    let mut model = grid("tests/data/oracle/four_wire_radial.gridflow.json").model().clone();
    let mut stub = model.nodes.last().unwrap().clone();
    (stub.id, stub.terminals) = (777, vec![Terminal::B, Terminal::N]);
    model.nodes.push(stub);
    let grid = Grid::new(model).unwrap();
    let o = SensitivityOptions { nodes: Some(vec![777]), phase: SitePhase::Each, ..Default::default() };
    let s = grid.sensitivities(&o).unwrap();
    assert_eq!((s.site, s.site_phase), (vec![777], vec![Some(Terminal::B)]));
}

/// Two transformers in series with a load on every side, the upper tapped on `sides.0`, the
/// lower on `sides.1`.
fn tapped(sides: (&str, &str), angles: (f64, f64), balanced: bool) -> Grid {
    let p = if balanced { "90000" } else { "[50000, 10000, 30000]" };
    let tap = |side: &str, size: f64, angle: f64| {
        format!(
            r#"{{"side": "{side}", "pos": 2, "min": -8, "max": 8, "size_v": {size}, "angle_deg": {angle}}}"#
        )
    };
    let upper = tap(sides.0, if sides.0 == "from" { 1650.0 } else { 150.0 }, angles.0);
    let lower = tap(sides.1, if sides.1 == "from" { 250.0 } else { 10.0 }, angles.1);
    Grid::from_json(&format!(
        r#"{{
        "nodes": [{{"id": 1, "u_rated_v": 110000}}, {{"id": 2, "u_rated_v": 10000}},
                  {{"id": 3, "u_rated_v": 10000}}, {{"id": 4, "u_rated_v": 400}}],
        "sources": [{{"id": 10, "node": 1, "sk_va": 1e9}}],
        "transformers": [
            {{"id": 20, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 10000, "sn_va": 1e6, "uk": 0.1,
              "pk_w": 8000, "i0": 0.005, "p0_w": 900, "winding_from": "yn", "winding_to": "d", "clock": 5,
              "tap": {upper}}},
            {{"id": 21, "from": 3, "to": 4, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
              "pk_w": 4600, "i0": 0.005, "p0_w": 600, "winding_from": "d", "winding_to": "yn", "clock": 5,
              "tap": {lower}}}],
        "lines": [{{"id": 30, "from": 2, "to": 3, "i_rated_a": 200, "sequence": {{"r1_ohm": 0.5,
              "x1_ohm": 0.4, "r0_ohm": 2.0, "x0_ohm": 1.6, "c1_f": 3e-7, "c0_f": 2e-7}}}}],
        "loads": [{{"id": 40, "node": 4, "p_w": {p}, "q_var": 20000}},
                  {{"id": 41, "node": 3, "connection": "delta", "p_w": 200000}}]}}"#
    ))
    .unwrap()
}

/// Voltages and loadings with a transformer `by` positions away from its own.
fn moved(grid: &Grid, transformer: Id, by: f64, o: &Options) -> (Vec<f64>, Vec<f64>) {
    let mut model = grid.model().clone();
    let t = model.transformers.iter_mut().find(|t| t.id == transformer).unwrap();
    let tap = t.tap.as_mut().unwrap();
    let per_position = tap.shift_at(tap.nom + 1);
    let shift = tap.shift() + by * per_position;
    tap.size = Volts(shift.abs());
    (tap.pos, tap.nom, tap.min, tap.max) = if shift < 0.0 { (1, 0, 1, 0) } else { (1, 0, 0, 1) };
    let node = model.nodes[0].id;
    state(&Grid::new(model).unwrap(), node, None, (0.0, 0.0), o)
}

/// The tap columns against central differences of power flows a fraction of a position apart.
fn check_taps(what: &str, grid: &Grid, symmetry: Symmetry) {
    let solve = Options { tolerance: 1e-12, ..Options::default() }.symmetry(symmetry).taps(Taps::Hold);
    let s = grid.sensitivities(&SensitivityOptions { solve, ..Default::default() }).unwrap();
    let tapped: Vec<Id> =
        grid.model().transformers.iter().filter(|t| t.tap.is_some()).map(|t| t.id).collect();
    assert_eq!(s.transformer, tapped, "{what}");
    let h = 1e-2;
    let slope =
        |a: &[f64], b: &[f64], h: f64| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| (a - b) / h).collect() };
    for (c, &t) in tapped.iter().enumerate() {
        assert_eq!(s.tap_column(t), Some(c));
        let (up, down) = (moved(grid, t, h, &solve), moved(grid, t, -h, &solve));
        let what = format!("{what} {symmetry:?} tap of {t}");
        let (rows, branches) = (s.rows(), s.branches());
        let du = &s.du_dtap[c * rows..(c + 1) * rows];
        agree(&format!("{what} voltage"), du, &slope(&up.0, &down.0, 2.0 * h), 1e-7);
        let dl = &s.dloading_dtap[c * branches..(c + 1) * branches];
        agree(&format!("{what} loading"), dl, &slope(&up.1, &down.1, 2.0 * h), 1e-9);
    }
}

/// Ratio taps and taps at an angle, on either side, balanced and unbalanced.
#[test]
fn tap_columns_agree_with_differences() {
    for sides in [("from", "to"), ("to", "from")] {
        for angles in [(0.0, 0.0), (90.0, 0.0), (0.0, 90.0), (60.0, -30.0)] {
            let what = format!("{sides:?} {angles:?}");
            check_taps(&what, &tapped(sides, angles, true), Symmetry::Symmetric);
            check_taps(&what, &tapped(sides, angles, false), Symmetry::Asymmetric);
        }
    }
    for name in ["taps_cascade", "taps_reversed", "taps_single"] {
        let grid = grid(&format!("tests/data/oracle/{name}.input.json"));
        check_taps(name, &grid, Symmetry::Symmetric);
    }
}

/// A regulated transformer's column belongs to the position its regulator chose.
#[test]
fn tap_columns_belong_to_the_position_of_the_regulator() {
    let regulated = grid("tests/data/oracle/taps_cascade.input.json");
    let o = SensitivityOptions::default();
    let s = regulated.sensitivities(&o).unwrap();
    let mut model = regulated.model().clone();
    assert!(model.transformers.iter().zip(&s.position).any(|(t, &p)| t.tap.unwrap().pos != p));
    for (t, &p) in model.transformers.iter_mut().zip(&s.position) {
        t.tap.as_mut().unwrap().pos = p;
    }
    model.regulators.clear();
    let fixed = Grid::new(model).unwrap().sensitivities(&o).unwrap();
    assert_eq!(fixed.position, s.position);
    for (a, b) in [(&s.du_dtap, &fixed.du_dtap), (&s.dloading_dtap, &fixed.dloading_dtap)] {
        agree("regulated", a, b, 1e-12);
    }
}

/// Chosen transformers give their columns in the order asked for, or none.
#[test]
fn chosen_transformers_give_their_columns() {
    let grid = tapped(("from", "to"), (0.0, 0.0), true);
    let all = grid.sensitivities(&SensitivityOptions::default()).unwrap();
    let o = |ids: &[Id]| SensitivityOptions { transformers: Some(ids.to_vec()), ..Default::default() };
    let s = grid.sensitivities(&o(&[21, 20])).unwrap();
    assert_eq!(s.transformer, [21, 20]);
    let rows = s.rows();
    assert_eq!((&s.du_dtap[..rows], &s.du_dtap[rows..]), (&all.du_dtap[rows..], &all.du_dtap[..rows]));
    let none = grid.sensitivities(&o(&[])).unwrap();
    assert!(none.du_dtap.is_empty() && none.dloading_dtap.is_empty());
    assert_eq!(none.du_dp, all.du_dp);
}

/// An open transformer and one without supply have zero columns.
#[test]
fn a_tap_without_effect_has_a_zero_column() {
    let base = tapped(("from", "to"), (0.0, 0.0), true);
    for upstream in [false, true] {
        let mut model = base.model().clone();
        if upstream {
            model.lines[0].to_status = false;
        } else {
            (model.transformers[1].from_status, model.transformers[1].to_status) = (false, false);
        }
        let s = Grid::new(model).unwrap().sensitivities(&SensitivityOptions::default()).unwrap();
        let (c, rows) = (s.tap_column(21).unwrap(), s.rows());
        assert!(s.du_dtap[c * rows..(c + 1) * rows].iter().all(|&x| x == 0.0));
        let rows = s.branches();
        assert!(s.dloading_dtap[c * rows..(c + 1) * rows].iter().all(|&x| x == 0.0 || x.is_nan()));
        assert!(s.du_dtap[..s.rows()].iter().any(|&x| x != 0.0));
    }
}

/// The limit counts each phase of every site: this grid is below it with the power spread.
#[test]
fn the_entry_limit_counts_each_phase() {
    let o = SensitivityOptions { phase: SitePhase::Each, ..Default::default() };
    let error = star(4_200).sensitivities(&o).unwrap_err();
    let Error::Limit { actual, limit, .. } = error else { panic!("{error}") };
    let (rows, sites) = (3 * 4_201 + 4_200, 4_201);
    assert_eq!(actual, rows * 3 * sites);
    assert!(rows * sites < limit);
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

//! Operating envelopes: every envelope is feasible in an independent power flow of its
//! scenario, and a little more violates the reported limit.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Load, LoadModel, Model, PowerSpec};
use gridflow::{
    Batch, Direction, EnvelopeOptions, EnvelopeTable, Grid, HostingOptions, Id, Limit, Options, Profile,
    Terminal,
};

/// A 10 kV source, a 400 kVA Dyn5 transformer and a four-wire 400 V feeder with a branch;
/// load 40 at node 4, a single-phase load 41 at node 6.
fn feeder_json() -> String {
    let line = |id: u32, from: u32, to: u32, km: f64| {
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "i_rated_a": 270, "matrix": {{"conductors": ["a", "b", "c", "n"],
              "r_ohm": [[{r}, {m}, {m}, {m}], [{m}, {r}, {m}, {m}], [{m}, {m}, {r}, {m}], [{m}, {m}, {m}, {rn}]],
              "x_ohm": [[{x}, {xm}, {xm}, {xm}], [{xm}, {x}, {xm}, {xm}], [{xm}, {xm}, {x}, {xm}], [{xm}, {xm}, {xm}, {x}]]}}}}"#,
            r = 0.206 * km,
            m = 0.05 * km,
            rn = 0.3 * km,
            x = 0.08 * km,
            xm = 0.03 * km
        )
    };
    let lv = |id: u32| format!(r#"{{"id": {id}, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}}"#);
    format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}},
          {{"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {{"n": {{}}}}}},
          {n3}, {n4}, {n5}, {n6}],
        "sources": [{{"id": 10, "node": 1, "sk_va": 2e8}}],
        "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
        "lines": [{l1}, {l2}, {l3}, {l4}],
        "loads": [{{"id": 40, "node": 4, "p_w": 30000, "q_var": 5000}},
                  {{"id": 41, "node": 6, "p_w": 5000, "phases": ["b"]}}]}}"#,
        n3 = lv(3),
        n4 = lv(4),
        n5 = lv(5),
        n6 = lv(6),
        l1 = line(30, 2, 3, 0.15),
        l2 = line(31, 3, 4, 0.20),
        l3 = line(32, 4, 5, 0.25),
        l4 = line(33, 3, 6, 0.30),
    )
}

fn feeder() -> Grid {
    Grid::from_json(&feeder_json()).unwrap()
}

/// A forecast of load 40 (W per step).
fn forecast(p: &[f64]) -> Batch {
    Batch::new(p.len()).load(Profile::new(40).p_w(p.to_vec()))
}

/// The limits violated in scenario `p40` (load 40) with `p_w` drawn (`sign` 1) or fed in
/// (`sign` -1) at each of `nodes`, judged from an independent power flow; `None` when it
/// fails.
fn violations(
    model: &Model,
    o: &EnvelopeOptions,
    p40: f64,
    nodes: &[Id],
    sign: f64,
    p_w: f64,
) -> Option<Vec<(Limit, Option<Id>)>> {
    let mut model = model.clone();
    model.loads.iter_mut().filter(|l| l.id == 40).for_each(|l| l.p = PowerSpec::Total(p40));
    let tan = (1.0 - o.cos_phi * o.cos_phi).sqrt() / o.cos_phi;
    model.loads.extend(nodes.iter().enumerate().map(|(k, &node)| Load {
        id: 9000 + k as Id,
        node,
        status: true,
        connection: gridflow::model::Connection::default(),
        phases: None,
        p: PowerSpec::Total(sign * p_w),
        q: PowerSpec::Total(p_w * tan),
        model: LoadModel::Power,
        sn: None,
        control: None,
        short_circuit: None,
        storage: None,
    }));
    let sol = Grid::new(model).unwrap().solve(&o.solve).ok()?;
    let nodes = sol.nodes();
    let mut out = Vec::new();
    for (r, ((&n, &t), &energized)) in
        nodes.node.iter().zip(&nodes.terminal).zip(&nodes.energized).enumerate()
    {
        if t == Terminal::N || !energized {
            continue;
        }
        let vn = sol.voltage(n, Terminal::N).unwrap_or_default();
        let u = (nodes.voltage[r] - vn).norm() / nodes.base[r];
        if u > o.u_max_pu {
            out.push((Limit::VoltageHigh, Some(n)));
        }
        if u < o.u_min_pu {
            out.push((Limit::VoltageLow, Some(n)));
        }
    }
    let b = sol.branches();
    for (&id, l) in b.id.iter().zip(&b.loading) {
        if l.is_some_and(|l| l > o.max_loading) {
            out.push((Limit::Loading, Some(id)));
        }
    }
    Some(out)
}

/// Every envelope holds every limit in its scenario, and a little more violates the reported
/// one.
fn check(grid: &Grid, o: &EnvelopeOptions, p40: &[f64], nodes: &[Id], t: &EnvelopeTable) {
    assert_eq!(t.len(), p40.len());
    for (k, &p40) in p40.iter().enumerate() {
        let sides = [
            (1.0, t.import_w[k], t.import_limit[k], t.import_element[k]),
            (-1.0, t.export_w[k], t.export_limit[k], t.export_element[k]),
        ];
        for (sign, p, limit, element) in sides {
            if matches!(limit, Limit::BaseCase | Limit::NotConverged) && p == 0.0 {
                continue;
            }
            let at = violations(grid.model(), o, p40, nodes, sign, p).expect("the envelope converges");
            assert!(at.is_empty(), "step {k}, sign {sign}: {p} W violates {at:?}");
            if limit == Limit::MaxPower {
                continue;
            }
            let beyond = violations(grid.model(), o, p40, nodes, sign, p * (1.0 + 2.0 * o.tolerance) + 1.0);
            match (limit, beyond) {
                (Limit::NotConverged, None) => {}
                (limit, Some(v)) => {
                    assert!(
                        v.contains(&(limit, element)),
                        "step {k}, sign {sign}: {limit:?} at {element:?} not in {v:?}"
                    );
                }
                (limit, None) => panic!("step {k}: {limit:?} reported but the power flow fails beyond"),
            }
        }
    }
}

const LV: [Id; 4] = [3, 4, 5, 6];

#[test]
fn envelopes_of_a_forecast_are_feasible_and_tight() {
    let grid = feeder();
    let p40 = [5e3, 30e3, 80e3, 150e3];
    let o = EnvelopeOptions { nodes: Some(LV.to_vec()), ..Default::default() };
    let t = grid.envelopes(Some(&forecast(&p40)), &o).unwrap();
    check(&grid, &o, &p40, &LV, &t);
    // More forecast load: less import, more export.
    assert!(t.import_w.windows(2).all(|w| w[0] > w[1]), "{t:?}");
    assert!(t.export_w.windows(2).all(|w| w[0] < w[1]), "{t:?}");
    // A power factor and another band are honoured.
    let o = EnvelopeOptions { cos_phi: 0.95, u_min_pu: 0.94, u_max_pu: 1.05, max_loading: 0.8, ..o };
    let t = grid.envelopes(Some(&forecast(&p40)), &o).unwrap();
    check(&grid, &o, &p40, &LV, &t);
    // Without the cables' ratings, the voltage band binds: low on import, high on export.
    let o = EnvelopeOptions { max_loading: 10.0, u_min_pu: 0.9, u_max_pu: 1.1, ..o };
    let t = grid.envelopes(Some(&forecast(&p40)), &o).unwrap();
    check(&grid, &o, &p40, &LV, &t);
    assert!(t.import_limit.iter().all(|&l| l == Limit::VoltageLow), "{t:?}");
    assert!(t.export_limit.iter().all(|&l| l == Limit::VoltageHigh), "{t:?}");
    assert!(t.import_terminal.iter().chain(&t.export_terminal).all(Option::is_some), "{t:?}");
}

#[test]
fn the_default_connections_are_the_nodes_with_loads() {
    let grid = feeder();
    let o = EnvelopeOptions::default();
    let t = grid.envelopes(None, &o).unwrap();
    assert_eq!(t.len(), 1);
    check(&grid, &o, &[30e3], &[4, 6], &t);
}

#[test]
fn the_grid_as_given_equals_hosting_capacity_together() {
    let grid = feeder();
    let o = EnvelopeOptions { nodes: Some(LV.to_vec()), ..Default::default() };
    let t = grid.envelopes(None, &o).unwrap();
    for (direction, p, limit) in [
        (Direction::Load, t.import_w[0], t.import_limit[0]),
        (Direction::Generation, t.export_w[0], t.export_limit[0]),
    ] {
        let h = grid
            .hosting_capacity(&HostingOptions {
                direction,
                nodes: Some(LV.to_vec()),
                together: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(h.limit[0], limit, "{direction:?}");
        assert!((h.p_w[0] - p).abs() <= 2e-3 * p, "{direction:?}: {} vs {p}", h.p_w[0]);
    }
}

#[test]
fn a_broken_or_failed_step_is_zero_and_the_others_unaffected() {
    let grid = feeder();
    let o = EnvelopeOptions { nodes: Some(LV.to_vec()), ..Default::default() };
    // 200 kW at node 4 pulls the feeder below 0.9 pu; 2 MW does not converge.
    let p40 = [30e3, 200e3, 2e6, 80e3];
    let t = grid.envelopes(Some(&forecast(&p40)), &o).unwrap();
    assert_eq!(
        (t.import_w[1], t.import_limit[1], t.export_w[1], t.export_limit[1]),
        (0.0, Limit::BaseCase, 0.0, Limit::BaseCase)
    );
    assert!(t.import_element[1].is_some(), "the broken limit is named");
    assert_eq!(
        (t.import_w[2], t.import_limit[2], t.export_limit[2]),
        (0.0, Limit::NotConverged, Limit::NotConverged)
    );
    let good = grid.envelopes(Some(&forecast(&[30e3, 80e3])), &o).unwrap();
    for (k, g) in [(0, 0), (3, 1)] {
        assert_eq!((t.import_limit[k], t.export_limit[k]), (good.import_limit[g], good.export_limit[g]));
        assert!((t.import_w[k] - good.import_w[g]).abs() <= 2e-3 * good.import_w[g]);
        assert!((t.export_w[k] - good.export_w[g]).abs() <= 2e-3 * good.export_w[g]);
    }
    check(&grid, &o, &p40, &LV, &t);
}

#[test]
fn a_long_forecast_in_parts_equals_its_steps_and_any_thread_count() {
    let grid = feeder();
    let o = EnvelopeOptions { nodes: Some(LV.to_vec()), ..Default::default() };
    let pattern = [5e3, 30e3, 80e3];
    let p40: Vec<f64> = (0..1100).map(|k| pattern[k % 3]).collect();
    let t = grid.envelopes(Some(&forecast(&p40)), &o).unwrap();
    let alone = grid.envelopes(Some(&forecast(&pattern)), &o).unwrap();
    for k in 0..p40.len() {
        let g = k % 3;
        assert_eq!(
            (t.import_limit[k], t.export_limit[k]),
            (alone.import_limit[g], alone.export_limit[g]),
            "step {k}"
        );
        assert!((t.import_w[k] - alone.import_w[g]).abs() <= 2e-3 * alone.import_w[g], "step {k}");
        assert!((t.export_w[k] - alone.export_w[g]).abs() <= 2e-3 * alone.export_w[g], "step {k}");
    }
    let one = EnvelopeOptions { solve: Options { threads: Some(1), ..Default::default() }, ..o.clone() };
    let four = EnvelopeOptions { solve: Options { threads: Some(4), ..Default::default() }, ..o };
    let batch = forecast(&p40[..40]);
    assert_eq!(grid.envelopes(Some(&batch), &one).unwrap(), grid.envelopes(Some(&batch), &four).unwrap());
}

#[test]
fn options_are_validated_at_once() {
    let grid = feeder();
    let o =
        EnvelopeOptions { nodes: Some(vec![99, 3, 3]), u_max_pu: 0.95, tolerance: 0.0, ..Default::default() };
    let err = grid.envelopes(None, &o).unwrap_err();
    let rules: Vec<_> = err.problems().iter().map(|p| (p.field, p.rule)).collect();
    assert_eq!(err.problems().len(), 4, "{err}");
    for want in [
        (Some("u_max_pu"), "out_of_range"),
        (Some("tolerance"), "out_of_range"),
        (None, "unknown_node"),
        (None, "duplicate"),
    ] {
        assert!(rules.contains(&want), "{want:?} in {rules:?}");
    }
    let mut bare = grid.model().clone();
    bare.loads.clear();
    let err = Grid::new(bare).unwrap().envelopes(None, &EnvelopeOptions::default()).unwrap_err();
    assert_eq!((err.problems()[0].field, err.problems()[0].rule), (Some("nodes"), "empty"), "{err}");
    // An invalid forecast is the batch's error.
    let bad = Batch::new(2).load(Profile::new(40).p_w(vec![1.0]));
    assert!(matches!(
        grid.envelopes(Some(&bad), &EnvelopeOptions::default()),
        Err(gridflow::Error::Invalid(_))
    ));
}

#[test]
fn switched_supply_is_checked_for_the_entire_selection() {
    use gridflow::BranchProfile;
    let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
    for n in [511, 512, 513] {
        let closed: Vec<_> = (0..n).map(|k| k % 2 == 0).collect();
        let forecast = Batch::new(n).branch(BranchProfile::new(30).to_status(closed.clone()));
        for threads in [1, 4] {
            let options = EnvelopeOptions {
                nodes: Some(vec![3, 2]),
                max_power_w: 1.0,
                solve: Options { threads: Some(threads), ..Default::default() },
                ..Default::default()
            };
            let t = grid.envelopes(Some(&forecast), &options).unwrap();
            for (k, &on) in closed.iter().enumerate() {
                let expected = if on { (1.0, "max_power", None) } else { (0.0, "unsupplied", Some(3)) };
                assert_eq!((t.import_w[k], t.import_limit[k].as_str(), t.import_element[k]), expected);
                assert_eq!((t.export_w[k], t.export_limit[k].as_str(), t.export_element[k]), expected);
                assert_eq!((t.import_terminal[k], t.export_terminal[k]), (None, None));
            }
        }
    }
}

#[test]
fn probes_are_private() {
    let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
    let f = Batch::new(1).load(Profile::new(41).p_w(vec![2e6]));
    let e = grid.envelopes(Some(&f), &EnvelopeOptions::default()).unwrap_err();
    assert_eq!(e.problems()[0].rule, "unknown_element");
    assert!(matches!(
        grid.envelopes(Some(&Batch::new(1_000_001)), &EnvelopeOptions::default()),
        Err(gridflow::Error::Limit { .. })
    ));
}

#[test]
fn probe_ids_cannot_overflow() {
    for id in [i64::MAX, i64::MAX - 1] {
        let mut model = feeder().model().clone();
        model.loads[0].id = id;
        let grid = Grid::new(model).unwrap();
        assert!(grid.envelopes(None, &EnvelopeOptions::default()).unwrap_err().to_string().contains("probe"));
        assert!(grid.hosting_capacity(&HostingOptions::default()).unwrap_err().to_string().contains("probe"));
    }
}

#[test]
fn missing_supply_precedes_other_violations_only_on_a_solved_step() {
    use gridflow::BranchProfile;
    let grid = feeder();
    let f = forecast(&[200e3, 2e6, 30e3]).branch(BranchProfile::new(33).status(vec![false; 3]));
    let opts = EnvelopeOptions { nodes: Some(vec![6, 4]), max_power_w: 1.0, ..Default::default() };
    let t = grid.envelopes(Some(&f), &opts).unwrap();
    assert_eq!(t.import_limit, [Limit::Unsupplied, Limit::NotConverged, Limit::Unsupplied]);
    let other = grid.envelopes(Some(&f), &EnvelopeOptions { nodes: Some(vec![4]), ..opts.clone() }).unwrap();
    assert_eq!(other.export_limit, [Limit::BaseCase, Limit::NotConverged, Limit::MaxPower]);
    let outage = Batch::new(1).branch(BranchProfile::new(30).status(vec![false]));
    assert_eq!(grid.envelopes(Some(&outage), &opts).unwrap().import_element, [Some(4)]);
    let mut m = grid.model().clone();
    let mut backup = m.lines[0].clone();
    backup.id = 100;
    backup.from_status = false;
    m.lines.push(backup);
    let restored = outage.branch(BranchProfile::new(100).status(vec![true]));
    assert_eq!(
        Grid::new(m).unwrap().envelopes(Some(&restored), &opts).unwrap().import_limit,
        [Limit::MaxPower]
    );
}

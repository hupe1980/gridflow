//! Hosting capacity: every reported capacity is feasible in an independent power flow, and a
//! little more violates the reported limit.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Load, LoadModel, PowerSpec};
use gridflow::{Direction, Grid, HostingOptions, HostingTable, Id, Limit, Options, Terminal};

/// A 10 kV source, a 400 kVA Dyn5 transformer and a four-wire 400 V feeder with a branch.
fn feeder() -> Grid {
    Grid::from_json(&feeder_json(false)).unwrap()
}

/// The feeder as JSON, optionally with a single-phase spur (node 7 on phase b) off node 6.
fn feeder_json(spur: bool) -> String {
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
    let (n7, l5) = if spur {
        (
            r#", {"id": 7, "u_rated_v": 400, "terminals": ["b", "n"]}"#,
            r#", {"id": 34, "from": 6, "to": 7, "i_rated_a": 100, "matrix": {"conductors": ["b", "n"],
               "r_ohm": [[0.03, 0.005], [0.005, 0.03]], "x_ohm": [[0.01, 0.004], [0.004, 0.01]]}}"#,
        )
    } else {
        ("", "")
    };
    format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}},
          {{"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {{"n": {{}}}}}},
          {n3}, {n4}, {n5}, {n6}{n7}],
        "sources": [{{"id": 10, "node": 1, "sk_va": 2e8}}],
        "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
        "lines": [{l1}, {l2}, {l3}, {l4}{l5}],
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

/// The limits violated with `p_w` added at each of `nodes` (generation or load), judged from
/// an independent power flow: phase-to-neutral voltages and branch loadings.
fn violations(grid: &Grid, o: &HostingOptions, nodes: &[Id], p_w: f64) -> Option<Vec<(Limit, Option<Id>)>> {
    let mut model = grid.model().clone();
    let tan = (1.0 - o.cos_phi * o.cos_phi).sqrt() / o.cos_phi;
    let sign = if o.direction == Direction::Generation { -1.0 } else { 1.0 };
    model.loads.extend(nodes.iter().enumerate().map(|(k, &node)| Load {
        id: 9000 + k as Id,
        node,
        status: true,
        connection: gridflow::model::Connection::default(),
        phases: o.phase.map(|p| vec![p]),
        p: PowerSpec::Total(sign * p_w),
        q: PowerSpec::Total(p_w * tan),
        model: LoadModel::Power,
        sn: None,
        control: None,
        short_circuit: None,
        storage: None,
    }));
    let base = grid.solve(&o.solve).unwrap();
    let Ok(sol) = Grid::new(model).unwrap().solve(&o.solve) else { return None };
    let phase = |s: &gridflow::Solution, n: Id, t: Terminal| {
        let v = s.voltage(n, t)?;
        let vn = s.voltage(n, Terminal::N).unwrap_or_default();
        Some((v - vn).norm() / (s.nodes().base[s.nodes().node.iter().position(|&x| x == n)?]))
    };
    let mut out = Vec::new();
    let nodes = sol.nodes();
    for ((&n, &t), &energized) in nodes.node.iter().zip(&nodes.terminal).zip(&nodes.energized) {
        if t == Terminal::N || !energized {
            continue;
        }
        let (u, u0) = (phase(&sol, n, t).unwrap(), phase(&base, n, t).unwrap());
        if u > o.u_max_pu {
            out.push((Limit::VoltageHigh, Some(n)));
        }
        if u < o.u_min_pu {
            out.push((Limit::VoltageLow, Some(n)));
        }
        let change = if o.direction == Direction::Generation { u - u0 } else { u0 - u };
        if o.max_change_pu.is_some_and(|m| change > m) {
            out.push((Limit::VoltageChange, Some(n)));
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

/// Every capacity holds every limit, and a little more violates the reported one.
fn check(grid: &Grid, o: &HostingOptions, t: &HostingTable) {
    for r in 0..t.len() {
        let (node, p) = (t.node[r], t.p_w[r]);
        let at_nodes = if o.together { t.node.clone() } else { vec![node] };
        if t.limit[r] == Limit::BaseCase {
            continue;
        }
        let at = violations(grid, o, &at_nodes, p).expect("the capacity converges");
        assert!(at.is_empty(), "node {node}: {p} W violates {at:?}");
        if t.limit[r] == Limit::MaxPower {
            continue;
        }
        let beyond = violations(grid, o, &at_nodes, p * (1.0 + 2.0 * o.tolerance) + 1.0);
        match (t.limit[r], beyond) {
            (Limit::NotConverged, None) => {}
            (limit, Some(v)) => {
                assert!(
                    v.contains(&(limit, t.element[r])),
                    "node {node}: {limit:?} at {:?} not violated: {v:?}",
                    t.element[r]
                );
            }
            (limit, None) => panic!("node {node}: {limit:?} reported but the power flow fails beyond"),
        }
    }
}

#[test]
fn generation_capacity_is_feasible_and_tight() {
    let grid = feeder();
    let o = HostingOptions::default();
    let t = grid.hosting_capacity(&o).unwrap();
    assert_eq!(t.len(), 6);
    check(&grid, &o, &t);
    // The far end is limited before the transformer busbar.
    assert!(t.p_w[t.row(5).unwrap()] < t.p_w[t.row(2).unwrap()]);
    // Power at the MV busbar flows straight into the stiff source: the cap binds first.
    let o = HostingOptions { max_power_w: 1e5, nodes: Some(vec![1]), ..Default::default() };
    let t = grid.hosting_capacity(&o).unwrap();
    assert_eq!((t.limit[0], t.p_w[0]), (Limit::MaxPower, 1e5));
}

#[test]
fn a_voltage_change_limit_binds_first() {
    let grid = feeder();
    let o = HostingOptions { max_change_pu: Some(0.03), nodes: Some(vec![3, 4, 5, 6]), ..Default::default() };
    let t = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &t);
    assert!(t.limit.iter().all(|&l| l == Limit::VoltageChange || l == Limit::Loading), "{t:?}");
}

#[test]
fn load_capacity_is_feasible_and_tight() {
    let grid = feeder();
    let o =
        HostingOptions { direction: Direction::Load, nodes: Some(vec![2, 3, 4, 5, 6]), ..Default::default() };
    let t = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &t);
    assert!(t.limit.iter().all(|l| matches!(l, Limit::VoltageLow | Limit::Loading)), "{t:?}");
}

#[test]
fn load_up_to_voltage_collapse_stays_converged() {
    let grid = feeder();
    let o = HostingOptions {
        direction: Direction::Load,
        u_min_pu: 0.01,
        max_loading: 1e6,
        nodes: Some(vec![5]),
        ..Default::default()
    };
    let t = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &t);
    assert!(matches!(t.limit[0], Limit::NotConverged | Limit::VoltageLow), "{t:?}");
    assert!(t.p_w[0].is_finite() && t.p_w[0] > 0.0);
}

#[test]
fn single_phase_and_power_factor() {
    let grid = feeder();
    let nodes = Some(vec![5]);
    let three =
        grid.hosting_capacity(&HostingOptions { nodes: nodes.clone(), ..Default::default() }).unwrap();
    let o = HostingOptions { phase: Some(Terminal::B), nodes: nodes.clone(), ..Default::default() };
    let one = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &one);
    assert!(one.p_w[0] < three.p_w[0] / 3.0, "{} vs {}", one.p_w[0], three.p_w[0]);
    // Absorbing reactive power lowers the voltage rise; with loading out of the way it hosts more.
    let o = HostingOptions { cos_phi: 0.95, nodes: nodes.clone(), ..Default::default() };
    let pf = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &pf);
    let o = HostingOptions { max_loading: 10.0, nodes, ..Default::default() };
    let unity = grid.hosting_capacity(&o).unwrap();
    let o = HostingOptions { cos_phi: 0.95, ..o };
    let absorbing = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &absorbing);
    assert_eq!((unity.limit[0], absorbing.limit[0]), (Limit::VoltageHigh, Limit::VoltageHigh));
    assert!(absorbing.p_w[0] > unity.p_w[0], "{} vs {}", absorbing.p_w[0], unity.p_w[0]);
}

#[test]
fn a_violated_base_case_gives_zero() {
    let grid = feeder();
    let o = HostingOptions { u_min_pu: 0.9999, ..Default::default() };
    let base = grid.solve(&Options::default()).unwrap();
    let lowest = base.nodes().u_pu().into_iter().fold(f64::INFINITY, f64::min);
    assert!(lowest < 0.9999, "the test needs a base case below the limit");
    let t = grid.hosting_capacity(&o).unwrap();
    assert!(t.limit.iter().all(|&l| l == Limit::BaseCase) && t.p_w.iter().all(|&p| p == 0.0), "{t:?}");
}

#[test]
fn options_are_validated() {
    let grid = feeder();
    let o = HostingOptions { u_min_pu: 1.2, tolerance: 0.0, nodes: Some(vec![99]), ..Default::default() };
    let err = grid.hosting_capacity(&o).unwrap_err();
    let fields: Vec<_> = err.problems().iter().map(|p| (p.field, p.rule)).collect();
    assert_eq!(err.problems().len(), 3, "{err}");
    assert!(fields.contains(&(Some("u_min_pu"), "out_of_range")));
    assert!(fields.contains(&(Some("tolerance"), "out_of_range")));
    assert!(fields.contains(&(None, "unknown_node")));
    let spur = Grid::from_json(&feeder_json(true)).unwrap();
    let o = HostingOptions { phase: Some(Terminal::C), nodes: Some(vec![7]), ..Default::default() };
    let err = spur.hosting_capacity(&o).unwrap_err();
    assert_eq!((err.problems()[0].id, err.problems()[0].rule), (Some(7), "missing_terminal"), "{err}");
    let o = HostingOptions { phase: Some(Terminal::N), ..Default::default() };
    assert_eq!(spur.hosting_capacity(&o).unwrap_err().problems()[0].field, Some("phase"));
}

#[test]
fn a_single_phase_spur_is_skipped_or_served_on_its_phase() {
    let grid = Grid::from_json(&feeder_json(true)).unwrap();
    // Phase c: the spur on phase b is no candidate.
    let o = HostingOptions { phase: Some(Terminal::C), ..Default::default() };
    let t = grid.hosting_capacity(&o).unwrap();
    assert!(t.row(7).is_none() && t.len() == 7 - 1, "{t:?}");
    // Without a phase the probe takes every phase the node has: phase b at the spur.
    let o = HostingOptions::default();
    let t = grid.hosting_capacity(&o).unwrap();
    check(&grid, &o, &t);
    let o = HostingOptions { phase: Some(Terminal::B), nodes: Some(vec![7]), ..Default::default() };
    let b = grid.hosting_capacity(&o).unwrap();
    let r = t.row(7).unwrap();
    assert!((t.p_w[r] - b.p_w[0]).abs() <= 1e-2 * b.p_w[0], "{} vs {}", t.p_w[r], b.p_w[0]);
}

#[test]
fn controls_act_in_the_search_and_dead_nodes_get_no_row() {
    // A Q(U) generator at node 4 and line 33 open at node 3: node 6 is not energized.
    let q_u = r#"{"mode": "q_u", "points": [[0.93, 0.436], [0.97, 0], [1.03, 0], [1.07, -0.436]]}"#;
    let text = feeder_json(false).replace(
        r#""loads": ["#,
        &format!(r#""generators": [{{"id": 50, "node": 4, "p_w": 20000, "sn_va": 40000, "control": {q_u}}}], "loads": ["#),
    );
    let mut model = Grid::from_json(&text).unwrap().model().clone();
    model.lines.iter_mut().filter(|l| l.id == 33).for_each(|l| l.from_status = false);
    let grid = Grid::new(model.clone()).unwrap();
    let o = HostingOptions::default();
    let t = grid.hosting_capacity(&o).unwrap();
    assert!(t.row(6).is_none() && t.len() == 5, "{t:?}");
    // Feasible and tight against independent solves, in which the control acts as well.
    check(&grid, &o, &t);
    // The control absorbs reactive power as the voltage rises, so node 5 hosts more with it.
    model.generators[0].control = None;
    let fixed = Grid::new(model).unwrap().hosting_capacity(&o).unwrap();
    let r = t.row(5).unwrap();
    assert_eq!(t.limit[r], Limit::VoltageHigh);
    assert!(t.p_w[r] > fixed.p_w[fixed.row(5).unwrap()] * 1.001, "{t:?} vs {fixed:?}");
}

#[test]
fn a_whole_feeder_together_is_feasible_tight_and_below_every_node() {
    let grid = feeder();
    let lv = Some(vec![3, 4, 5, 6]);
    for direction in [Direction::Generation, Direction::Load] {
        let o = HostingOptions { direction, nodes: lv.clone(), together: true, ..Default::default() };
        let t = grid.hosting_capacity(&o).unwrap();
        assert_eq!(t.node, vec![3, 4, 5, 6]);
        assert!(
            t.p_w.windows(2).all(|w| w[0].to_bits() == w[1].to_bits())
                && t.limit.windows(2).all(|w| w[0] == w[1]),
            "{t:?}"
        );
        check(&grid, &o, &t);
        let each = grid.hosting_capacity(&HostingOptions { together: false, ..o }).unwrap();
        let smallest = each.p_w.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(t.p_w[0] <= smallest, "{direction:?}: {} together vs {smallest} alone", t.p_w[0]);
    }
}

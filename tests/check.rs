//! The island table of every solution and the check of voltages computed elsewhere.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::{
    Complex64, ElementKind, Error, Grid, Id, Options, Solution, SolveMethod, Symmetry, Terminal, examples,
};

fn grid(text: &str) -> Grid {
    Grid::from_json(text).unwrap()
}

/// Two supplied islands (a 10/0.4 kV feeder each) and an unsupplied node with a load.
const TWO_ISLANDS: &str = r#"{
  "nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}, {"id": 3, "u_rated_v": 400},
            {"id": 11, "u_rated_v": 10000}, {"id": 12, "u_rated_v": 400}, {"id": 20, "u_rated_v": 400}],
  "sources": [{"id": 100, "node": 1}, {"id": 101, "node": 11}],
  "transformers": [
    {"id": 200, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000, "uk": 0.04, "pk_w": 4600,
     "winding_from": "d", "winding_to": "yn", "clock": 5},
    {"id": 201, "from": 11, "to": 12, "u1_v": 10000, "u2_v": 400, "sn_va": 250000, "uk": 0.04, "pk_w": 3250,
     "winding_from": "d", "winding_to": "yn", "clock": 5}],
  "lines": [
    {"id": 300, "from": 2, "to": 3, "length_m": 300, "i_rated_a": 270,
     "sequence": {"r1_ohm": 0.0627, "x1_ohm": 0.0242, "r0_ohm": 0.25, "x0_ohm": 0.097}},
    {"id": 301, "from": 3, "to": 20, "to_status": false, "length_m": 100, "i_rated_a": 270,
     "sequence": {"r1_ohm": 0.0627, "x1_ohm": 0.0242, "r0_ohm": 0.25, "x0_ohm": 0.097}}],
  "loads": [{"id": 400, "node": 3, "p_w": 90000, "q_var": 20000},
            {"id": 401, "node": 12, "p_w": [30000, 10000, 20000], "q_var": 5000},
            {"id": 402, "node": 20, "p_w": 10000}]
}"#;

/// A feeder whose transformer has an unearthed star on its high-voltage side: the star point is
/// an internal pin.
const UNEARTHED_STAR: &str = r#"{
  "nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}, {"id": 3, "u_rated_v": 400}],
  "sources": [{"id": 10, "node": 1}],
  "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
     "uk": 0.04, "pk_w": 4600, "i0": 0.01, "winding_from": "y", "winding_to": "d", "clock": 1}],
  "lines": [{"id": 30, "from": 2, "to": 3, "length_m": 300, "i_rated_a": 270,
     "sequence": {"r1_ohm": 0.0627, "x1_ohm": 0.0242, "r0_ohm": 0.25, "x0_ohm": 0.097}}],
  "loads": [{"id": 40, "node": 3, "p_w": [40000, 20000, 30000], "q_var": 10000, "connection": "delta"}]
}"#;

/// A 20 kV ring with a generator holding the voltage at node 4.
const HELD: &str = r#"{
  "nodes": [{"id": 1, "u_rated_v": 20000}, {"id": 2, "u_rated_v": 20000}, {"id": 3, "u_rated_v": 20000},
            {"id": 4, "u_rated_v": 20000}],
  "sources": [{"id": 10, "node": 1}],
  "lines": [
    {"id": 30, "from": 1, "to": 2, "sequence": {"r1_ohm": 1.2, "x1_ohm": 1.5, "r0_ohm": 3.6, "x0_ohm": 4.5}},
    {"id": 31, "from": 2, "to": 3, "sequence": {"r1_ohm": 1.2, "x1_ohm": 1.5, "r0_ohm": 3.6, "x0_ohm": 4.5}},
    {"id": 32, "from": 3, "to": 4, "sequence": {"r1_ohm": 1.2, "x1_ohm": 1.5, "r0_ohm": 3.6, "x0_ohm": 4.5}},
    {"id": 33, "from": 4, "to": 1, "sequence": {"r1_ohm": 1.2, "x1_ohm": 1.5, "r0_ohm": 3.6, "x0_ohm": 4.5}}],
  "loads": [{"id": 40, "node": 2, "p_w": 3e6, "q_var": 1e6}, {"id": 41, "node": 3, "p_w": 2e6, "q_var": 5e5}],
  "generators": [{"id": 50, "node": 4, "p_w": 1e6, "control": {"mode": "voltage", "u_pu": 1.01}}]
}"#;

fn rows(sol: &Solution) -> Vec<(Id, Terminal, Complex64)> {
    sol.nodes().voltages().collect()
}

/// Relative difference of two branch tables' flows, against the largest flow.
fn flow_gap(a: &Solution, b: &Solution) -> f64 {
    let (a, b) = (a.branches(), b.branches());
    assert_eq!(a.id, b.id);
    let scale = a.p_from.iter().chain(&a.q_from).map(|x| x.abs()).fold(1.0, f64::max);
    let mut gap: f64 = 0.0;
    for k in 0..a.len() {
        for (x, y) in [(a.p_from[k], b.p_from[k]), (a.q_from[k], b.q_from[k]), (a.p_to[k], b.p_to[k])] {
            gap = gap.max((x - y).abs() / scale);
        }
    }
    gap
}

#[test]
fn built_in_grids_balance_on_every_island() {
    for (text, symmetry) in [
        (examples::FEEDER, Symmetry::Symmetric),
        (examples::FEEDER, Symmetry::Asymmetric),
        (examples::SUBSTATION, Symmetry::Auto),
    ] {
        let g = grid(text);
        let sol = g.solve(&Options { symmetry, ..Options::default() }).unwrap();
        common::check(&g, &sol);
        let islands = sol.islands();
        assert_eq!(islands.len(), 1);
        assert_eq!(islands.island[0], 1);
        assert_eq!(islands.sources[0], 1);
        assert_eq!(islands.unchecked[0], 0);
        assert!(islands.worst() < 1e-9, "{islands:?}");
    }
    let estimate = grid(examples::MEASURED).estimate(&Options::default()).unwrap();
    assert_eq!(estimate.solution().islands().len(), 1);
    assert!(estimate.solution().islands().worst() < 1e-6, "{:?}", estimate.solution().islands());
}

#[test]
fn every_supplied_island_has_a_row_and_unsupplied_nodes_none() {
    let g = grid(TWO_ISLANDS);
    for symmetry in [Symmetry::Auto, Symmetry::Asymmetric] {
        let sol = g.solve(&Options { symmetry, ..Options::default() }).unwrap();
        common::check(&g, &sol);
        let islands = sol.islands();
        assert_eq!(islands.island, vec![1, 11]);
        assert_eq!(islands.nodes, vec![3, 2]);
        assert_eq!(islands.sources, vec![1, 1]);
        assert!(islands.mismatch.iter().all(|&m| m.is_finite() && m >= 0.0));
    }
}

#[test]
fn a_fault_has_no_island_table() {
    let g = grid(examples::FEEDER);
    let fault = g
        .fault(
            &gridflow::Fault::new(3, gridflow::FaultKind::ThreePhase),
            &gridflow::ShortCircuitOptions::default(),
        )
        .unwrap();
    assert!(fault.solution().islands().is_empty());
}

#[test]
fn checking_a_solution_reproduces_it() {
    for (text, symmetry) in [
        (examples::FEEDER, Symmetry::Symmetric),
        (examples::FEEDER, Symmetry::Asymmetric),
        (TWO_ISLANDS, Symmetry::Asymmetric),
        (UNEARTHED_STAR, Symmetry::Asymmetric),
    ] {
        let g = grid(text);
        let sol = g.solve(&Options { symmetry, ..Options::default() }).unwrap();
        let checked = g.check(rows(&sol), symmetry).unwrap();
        assert_eq!(checked.method(), SolveMethod::Given);
        assert_eq!(checked.iterations(), 0);
        assert!(flow_gap(&sol, &checked) < 1e-9, "{text}: {}", flow_gap(&sol, &checked));
        assert_eq!(checked.islands().island, sol.islands().island);
        assert!(checked.islands().worst() < 1e-6, "{:?}", checked.islands());
        assert!((checked.losses() - sol.losses()).abs() <= 1e-9 * sol.losses().abs().max(1.0));
    }
}

#[test]
fn the_unearthed_star_point_follows_from_its_transformer() {
    let g = grid(UNEARTHED_STAR);
    let sol = g.solve(&Options::default()).unwrap();
    common::check(&g, &sol);
    let checked = g.check(rows(&sol), Symmetry::Auto).unwrap();
    assert!(checked.islands().worst() < 1e-6, "{:?}", checked.islands());
}

#[test]
fn a_wrong_voltage_shows_where_it_is() {
    let g = grid(examples::FEEDER);
    let sol = g.solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() }).unwrap();
    let mut voltages = rows(&sol);
    for row in &mut voltages {
        if row.0 == 3 && row.1 == Terminal::B {
            row.2 *= 1.01;
        }
    }
    let checked = g.check(voltages, Symmetry::Asymmetric).unwrap();
    let islands = checked.islands();
    assert!(islands.relative[0] > 1e-3, "{islands:?}");
    assert_eq!(islands.kind[0], ElementKind::Node);
    assert!(islands.id[0] == 3 || islands.id[0] == 2, "{islands:?}");
    assert!(islands.mismatch[0] > 1.0, "{islands:?}");
}

#[test]
fn invalid_voltages_are_all_listed_before_anything_is_computed() {
    let g = grid(examples::FEEDER);
    let sol = g.solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() }).unwrap();
    let mut voltages = rows(&sol);
    let dropped = voltages.iter().position(|r| r.0 == 3 && r.1 == Terminal::C).unwrap();
    voltages.remove(dropped);
    let first = voltages[0];
    voltages.push(first);
    voltages.push((99, Terminal::A, Complex64::new(230.0, 0.0)));
    voltages.push((1, Terminal::N, Complex64::new(0.0, 0.0)));
    for row in &mut voltages {
        if row.0 == 2 && row.1 == Terminal::A {
            row.2 = Complex64::new(f64::NAN, 0.0);
        }
    }
    let Err(Error::Invalid(problems)) = g.check(voltages, Symmetry::Asymmetric) else { panic!() };
    let rules: Vec<&str> = problems.iter().map(|p| p.rule).collect();
    for rule in ["missing", "duplicate", "unknown_node", "unknown_terminal", "not_finite"] {
        assert!(rules.contains(&rule), "{rule} not in {rules:?}");
    }
}

#[test]
fn symmetric_checks_need_balanced_phases() {
    let g = grid(examples::FEEDER);
    let sol = g.solve(&Options { symmetry: Symmetry::Symmetric, ..Options::default() }).unwrap();
    // Phase a alone is enough.
    let a: Vec<_> = rows(&sol).into_iter().filter(|r| r.1 == Terminal::A).collect();
    assert!(g.check(a, Symmetry::Symmetric).unwrap().islands().worst() < 1e-6);
    // All three phases, from the asymmetric solve of the balanced feeder, are accepted.
    let three = g.solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() }).unwrap();
    let phases: Vec<_> = rows(&three).into_iter().filter(|r| r.1 != Terminal::N).collect();
    assert!(g.check(phases.clone(), Symmetry::Symmetric).unwrap().islands().worst() < 1e-6);
    let mut voltages = phases;
    for row in &mut voltages {
        if row.0 == 3 && row.1 == Terminal::C {
            row.2 *= 0.98;
        }
    }
    let Err(Error::Invalid(problems)) = g.check(voltages, Symmetry::Symmetric) else { panic!() };
    assert_eq!(problems[0].rule, "unbalanced");
}

#[test]
fn a_held_voltage_leaves_its_node_unchecked() {
    let g = grid(HELD);
    let sol = g.solve(&Options::default()).unwrap();
    common::check(&g, &sol);
    assert_eq!(sol.islands().unchecked, vec![0]);
    let checked = g.check(rows(&sol), Symmetry::Auto).unwrap();
    assert!(checked.islands().unchecked[0] >= 1, "{:?}", checked.islands());
    assert!(checked.islands().worst() < 1e-6, "{:?}", checked.islands());
    assert_ne!(checked.islands().id[0], 4);
}

#[test]
fn batch_scenarios_and_simulation_steps_carry_islands() {
    let g = grid(examples::SUBSTATION);
    let mut sim = g.simulation(&Options::default()).unwrap();
    let step = sim.step(60.0, &gridflow::Batch::new(1)).unwrap();
    assert_eq!(step.solution.islands().len(), 1);
    assert!(step.solution.islands().worst() < 1e-6);
    let batch = g.solve_batch(gridflow::Batch::new(2), &Options::default()).unwrap();
    let scenario = batch.solution(1).unwrap();
    assert_eq!(scenario.islands().len(), 1);
    assert!(scenario.islands().worst() < 1e-6);
}

#[test]
fn a_source_behind_a_closed_switch_is_the_slack_of_the_merged_node() {
    // Node 1 holds the source; the switch merges it into node 0, which feeds the transformer.
    // Every voltage is given, so only the slack exemption keeps the source's current out.
    let g = grid(
        r#"{
      "nodes": [{"id": 0, "u_rated_v": 10000}, {"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}],
      "sources": [{"id": 10, "node": 1, "sk_va": 2e8}],
      "links": [{"id": 20, "from": 1, "to": 0}],
      "transformers": [{"id": 30, "from": 0, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
         "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}],
      "loads": [{"id": 40, "node": 2, "p_w": 200000, "q_var": 50000}]
    }"#,
    );
    let sol = g.solve(&Options::default()).unwrap();
    let checked = g.check(sol.nodes().voltages(), Symmetry::Auto).unwrap();
    let t = checked.islands();
    assert_eq!(t.unchecked, [1], "{t:?}");
    assert!(t.worst() < 1e-9, "{t:?}");
}

#[test]
fn a_symmetric_check_refuses_a_phase_given_twice() {
    let g = grid(examples::FEEDER);
    let sol = g.solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() }).unwrap();
    let mut voltages = rows(&sol);
    let b = *voltages.iter().find(|r| r.0 == 3 && r.1 == Terminal::B).unwrap();
    voltages.push(b);
    let Err(Error::Invalid(problems)) = g.check(voltages, Symmetry::Symmetric) else { panic!() };
    assert!(problems.iter().any(|p| p.rule == "duplicate" && p.id == Some(3)), "{problems:?}");
}

#[test]
fn a_flood_of_rows_lists_a_bounded_number_of_problems() {
    // Ten times the grid's conductors, every row wrong: refused, the list capped.
    let g = grid(examples::FEEDER);
    let flood = (0..1000).map(|k| (1000 + k, Terminal::A, Complex64::new(230.0, 0.0)));
    let Err(Error::Invalid(problems)) = g.check(flood, Symmetry::Asymmetric) else { panic!() };
    assert_eq!(problems.len(), 101);
    assert_eq!(problems.last().unwrap().rule, "too_many_problems");
    let sol = g.solve(&Options::default()).unwrap();
    let repeated = std::iter::repeat_n(rows(&sol), 50).flatten();
    let Err(Error::Invalid(problems)) = g.check(repeated, Symmetry::Auto) else { panic!() };
    assert!(
        problems.len() <= 101
            && problems.iter().all(|p| p.rule == "duplicate" || p.rule == "too_many_problems")
    );
}

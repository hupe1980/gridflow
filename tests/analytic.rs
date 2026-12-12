//! Closed-form cases, equivalences and failure reports.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Connection, Impedance, Line, Link, Load, Node, PowerSpec, SequenceParameters, Source};
use gridflow::units::{Vars, Volts, Watts, kv, kvar, kw, ohm};
use gridflow::{Error, Grid, Method, Model, Options, Side, SolveMethod, StopReason, Symmetry, Terminal};

/// Source, one line, one constant-power load: the far voltage solves
/// `|V₂|⁴ + (2(PR + QX) − E²)·|V₂|² + (P² + Q²)(R² + X²) = 0` per phase (Kersting 2017, §2.2).
fn two_bus(p: f64, q: f64) -> Model {
    Model {
        nodes: vec![Node::new(1, kv(10.0)), Node::new(2, kv(10.0))],
        sources: vec![Source { sk: gridflow::units::va(1e30), ..Source::new(10, 1) }],
        lines: vec![Line::with_sequence(
            20,
            1,
            2,
            SequenceParameters {
                r1: ohm(2.0),
                x1: ohm(3.0),
                r0: Some(ohm(6.0)),
                x0: Some(ohm(9.0)),
                ..SequenceParameters::default()
            },
        )],
        loads: vec![Load::new(30, 2, gridflow::units::w(p), gridflow::units::var(q))],
        ..Model::default()
    }
}

#[test]
fn two_bus_matches_the_closed_form() {
    let (p, q) = (1.5e6, 0.5e6);
    let grid = Grid::new(two_bus(p, q)).unwrap();
    let e = 10e3 / 3f64.sqrt();
    let (pp, qp) = (p / 3.0, q / 3.0);
    let (r, x) = (2.0, 3.0);
    let b = 2.0 * (pp * r + qp * x) - e * e;
    let c = (pp * pp + qp * qp) * (r * r + x * x);
    let v2 = f64::midpoint(-b, (b * b - 4.0 * c).sqrt()).sqrt();
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        for method in [Method::FixedPoint, Method::Newton] {
            let sol =
                grid.solve(&Options { symmetry, method, tolerance: 1e-12, ..Options::default() }).unwrap();
            common::check(&grid, &sol);
            let ours = sol.voltage(2, Terminal::A).unwrap().norm();
            assert!((ours - v2).abs() / e < 1e-10, "{symmetry:?} {method:?}: {ours} vs {v2}");
        }
    }
}

#[test]
fn an_overload_reports_every_attempt() {
    let grid = Grid::new(two_bus(60e6, 0.0)).unwrap();
    let error = grid.solve(&Options::default()).unwrap_err();
    let Error::NotConverged(nc) = &error else { panic!("{error}") };
    assert_eq!(nc.attempts.len(), 2);
    assert_eq!(nc.attempts[0].method, SolveMethod::FixedPoint);
    assert_eq!(nc.attempts[1].method, SolveMethod::Newton);
    assert!(nc.attempts.iter().all(|a| a.iterations <= 100 && a.reason != StopReason::Singular));
    assert_eq!(nc.attempts[0].worst, Some((2, Terminal::A)));
    let text = error.to_string();
    assert!(text.contains("fixed_point") && text.contains("newton") && text.contains("node 2"), "{text}");
}

#[test]
fn iteration_limit_is_honoured() {
    let grid = Grid::new(two_bus(1.5e6, 0.5e6)).unwrap();
    let options = Options {
        method: Method::FixedPoint,
        max_iterations: Some(1),
        acceleration: false,
        ..Options::default()
    };
    let Error::NotConverged(nc) = grid.solve(&options).unwrap_err() else { panic!() };
    assert_eq!(nc.attempts[0].iterations, 1);
    assert_eq!(nc.attempts[0].reason, StopReason::IterationLimit);
}

#[test]
fn symmetric_and_asymmetric_agree_on_balanced_grids() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/oracle/mv_lv_radial.input.json"
    ))
    .unwrap();
    let grid = Grid::from_pgm_json(&text).unwrap();
    let sym = grid.solve(&Options::default().symmetry(Symmetry::Symmetric)).unwrap();
    let asym = grid.solve(&Options::default().symmetry(Symmetry::Asymmetric)).unwrap();
    for node in &grid.model().nodes {
        for t in Terminal::PHASES {
            let (a, b) = (sym.voltage(node.id, t).unwrap(), asym.voltage(node.id, t).unwrap());
            assert!((a - b).norm() / node.u_rated.0 < 1e-9, "node {} {t}: {a} vs {b}", node.id);
        }
    }
    assert!((sym.losses() - asym.losses()).abs() < 1e-6 * sym.losses());
}

#[test]
fn gridflow_json_round_trips_power_grid_model_input() {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/oracle/mv_mesh.input.json"))
            .unwrap();
    let grid = Grid::from_pgm_json(&text).unwrap();
    let again = Grid::from_json(&grid.to_json()).unwrap();
    assert_eq!(grid.model(), again.model());
    let (a, b) = (grid.solve(&Options::default()).unwrap(), again.solve(&Options::default()).unwrap());
    assert_eq!(a.nodes(), b.nodes());
}

/// A four-wire feeder: a single-phase load returns through the neutral, which is earthed only
/// at the transformer, so the neutral voltage at the load rises and the neutral carries the
/// phase current back.
#[test]
fn single_phase_load_returns_through_the_neutral() {
    let text = r#"{
      "nodes": [
        {"id": 1, "u_rated_v": 10000},
        {"id": 2, "u_rated_v": 400, "terminals": ["a","b","c","n"], "earthing": {"n": {"r_ohm": 0}}},
        {"id": 3, "u_rated_v": 400, "terminals": ["a","b","c","n"]}
      ],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 250000,
        "uk": 0.04, "pk_w": 3250, "winding_from": "d", "winding_to": "yn", "clock": 5}],
      "lines": [{"id": 30, "from": 2, "to": 3, "matrix": {"conductors": ["a","b","c","n"],
        "r_ohm": [[0.04,0.01,0.01,0.01],[0.01,0.04,0.01,0.01],[0.01,0.01,0.04,0.01],[0.01,0.01,0.01,0.04]],
        "x_ohm": [[0.03,0.012,0.012,0.012],[0.012,0.03,0.012,0.012],[0.012,0.012,0.03,0.012],[0.012,0.012,0.012,0.03]]}}],
      "loads": [{"id": 40, "node": 3, "phases": ["a"], "p_w": 10000, "q_var": 0}]
    }"#;
    let grid = Grid::from_json(text).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    assert_eq!(sol.symmetry(), Symmetry::Asymmetric, "auto picks asymmetric for a neutral");
    common::check(&grid, &sol);
    assert!(sol.voltage(3, Terminal::N).unwrap().norm() > 0.5, "neutral voltage rises at the load");
    assert_eq!(sol.voltage(2, Terminal::N).unwrap().norm(), 0.0, "solidly earthed");
    let c = sol.conductors();
    let current = |t: Terminal| {
        c.current
            [(0..c.len()).find(|&k| c.id[k] == 30 && c.side[k] == Side::To && c.terminal[k] == t).unwrap()]
    };
    let (ia, i_n) = (current(Terminal::A), current(Terminal::N));
    assert!((ia + i_n).norm() < 1e-9 * ia.norm(), "the neutral carries the phase current back: {ia} {i_n}");
    let k = sol.connections();
    let rows: Vec<usize> = (0..k.len()).filter(|&r| k.id[r] == 40).collect();
    assert_eq!(rows.len(), 1, "one phase connection");
    assert_eq!((k.terminal[rows[0]], k.to[rows[0]]), (Terminal::A, Some(Terminal::N)));
    assert!((k.p[rows[0]] - 10_000.0).abs() < 1.0, "constant power at the connection");

    // Against the neutral, as EN 50160 judges: the same in a table and a batch, NaN on the
    // neutral's row, against earth at the medium-voltage node without a neutral.
    let nodes = sol.nodes();
    let against = nodes.u_neutral_pu();
    for r in 0..nodes.len() {
        let n =
            (0..nodes.len()).find(|&m| nodes.node[m] == nodes.node[r] && nodes.terminal[m] == Terminal::N);
        let expected = match n {
            Some(n) if n == r => f64::NAN,
            Some(n) => (nodes.voltage[r] - nodes.voltage[n]).norm() / nodes.base[r],
            None => nodes.u_pu()[r],
        };
        assert!(against[r].to_bits() == expected.to_bits() || (against[r] - expected).abs() < 1e-15);
    }
    let a3 = (0..nodes.len()).find(|&r| nodes.node[r] == 3 && nodes.terminal[r] == Terminal::A).unwrap();
    assert!(against[a3] < nodes.u_pu()[a3], "the risen neutral lowers the loaded phase");
    let batch = grid.solve_batch(gridflow::Batch::new(2), &Options::default()).unwrap();
    let rows = batch.nodes();
    let twice = rows.u_neutral_pu();
    assert_eq!(twice.len(), 2 * rows.rows());
    for (x, y) in twice.iter().zip(against.iter().chain(&against)) {
        assert!(x.to_bits() == y.to_bits(), "{x} {y}");
    }
}

#[test]
fn delta_and_zip_loads_balance() {
    let mut model = two_bus(0.0, 0.0);
    model.loads = vec![
        Load {
            connection: Connection::Delta,
            model: gridflow::model::LoadModel::Impedance,
            ..Load::new(31, 2, kw(300.0), kvar(100.0))
        },
        Load {
            model: gridflow::model::LoadModel::Current,
            ..Load::new(32, 2, kw(200.0), kvar(0.0)).on(&[Terminal::A, Terminal::B])
        },
    ];
    model.generators = vec![Load::new(33, 2, kw(100.0), kvar(0.0)).on(&[Terminal::C])];
    let grid = Grid::new(model).unwrap();
    for method in [Method::FixedPoint, Method::Newton] {
        let sol = grid.solve(&Options::default().method(method)).unwrap();
        assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
        common::check(&grid, &sol);
    }
}

/// The README's Rust example is the crate-level doctest, so `cargo test` runs it.
#[test]
fn readme_rust_example_is_the_doctest() {
    let root = env!("CARGO_MANIFEST_DIR");
    let readme = std::fs::read_to_string(format!("{root}/README.md")).unwrap();
    let block = readme.split("```rust\n").nth(1).unwrap().split("```").next().unwrap();
    let lib = std::fs::read_to_string(format!("{root}/src/lib.rs")).unwrap();
    let doc = lib
        .lines()
        .take_while(|l| l.starts_with("//!"))
        .map(|l| l.trim_start_matches("//!").strip_prefix(' ').unwrap_or(""))
        .skip_while(|l| !l.starts_with("```"))
        .skip(1)
        .take_while(|l| !l.starts_with("```"))
        .filter(|l| !l.starts_with("# "))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(block.trim_end(), doc);
}

#[test]
fn an_earthed_phase_is_solved_asymmetric_and_refused_symmetric() {
    let mut model: gridflow::Model = serde_json::from_str(include_str!("../examples/feeder.json")).unwrap();
    let earthing: gridflow::model::Impedance = serde_json::from_str(r#"{"r_ohm": 50.0}"#).unwrap();
    model.nodes[2].earthing.insert(Terminal::A, earthing);
    let grid = Grid::new(model).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
    common::check(&grid, &sol);
    let error = grid.solve(&Options::default().symmetry(Symmetry::Symmetric)).unwrap_err();
    assert_eq!(error.kind(), "unsupported", "{error}");
}

/// An iterate that overflows stops the method (`non_finite`, or `divergence` for the fixed
/// point); no solution carries
/// a non-finite value.
#[test]
fn a_non_finite_iterate_is_an_error_not_a_solution() {
    for model in [gridflow::model::LoadModel::Power, gridflow::model::LoadModel::Impedance] {
        let mut m = two_bus(1e300, 0.0);
        m.loads[0].model = model;
        let grid = Grid::new(m).unwrap();
        let Error::NotConverged(nc) = grid.solve(&Options::default()).unwrap_err() else { panic!() };
        let stopped =
            |a: &gridflow::Attempt| matches!(a.reason, StopReason::NonFinite | StopReason::Divergence);
        assert!(nc.attempts.iter().all(|a| stopped(a) && a.iterations >= 1), "{nc}");
        assert_eq!(nc.attempts.len(), 2);
        assert!(nc.to_string().contains("non-finite after"), "{nc}");
    }
}

/// A three-wire network between two delta windings (110 kV yn/d, 20 kV, d/yn 0.4 kV) has no earth path:
/// it is referenced weakly, so the line-to-line quantities are exact and the phases sit at
/// 1 pu to earth, as cable capacitance holds them in a real isolated network.
#[test]
fn a_delta_fed_three_wire_network_is_solved() {
    let text = r#"{
      "nodes": [{"id": 1, "u_rated_v": 110000}, {"id": 2, "u_rated_v": 20000},
                {"id": 3, "u_rated_v": 400, "terminals": ["a","b","c","n"], "earthing": {"n": {}}}],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [
        {"id": 20, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 20000, "sn_va": 40e6, "uk": 0.12,
         "pk_w": 150000, "winding_from": "yn", "winding_to": "d", "clock": 5},
        {"id": 21, "from": 2, "to": 3, "u1_v": 20000, "u2_v": 400, "sn_va": 630e3, "uk": 0.06,
         "pk_w": 6000, "winding_from": "d", "winding_to": "yn", "clock": 5}],
      "loads": [{"id": 40, "node": 3, "phases": ["a"], "p_w": 5000}]
    }"#;
    let grid = Grid::from_json(text).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
    common::check(&grid, &sol);
    for t in [Terminal::A, Terminal::B, Terminal::C] {
        let u = sol.u_pu(2, t).unwrap();
        assert!((u - 1.0).abs() < 1e-3, "{t}: {u}");
    }
}

/// A star-star transformer without magnetising branch passes the zero sequence on without
/// earthing it: 220 kV fed through a delta and 380 kV behind a `YNyn0` float together, and both
/// are referenced. The line between them carries no capacitance either, or only one without
/// zero sequence. Balanced, so the symmetric solution holds phase by phase.
#[test]
fn a_network_isolated_across_a_star_star_transformer_is_solved() {
    for (winding, c1) in [("yn", 0.0), ("yn", 9e-7), ("y", 0.0)] {
        let text = format!(
            r#"{{
          "nodes": [{{"id": 1, "u_rated_v": 22000}}, {{"id": 2, "u_rated_v": 220000}},
                    {{"id": 3, "u_rated_v": 380000}}, {{"id": 4, "u_rated_v": 380000}}],
          "sources": [{{"id": 10, "node": 1, "sk_va": 3e9}}],
          "transformers": [
            {{"id": 20, "from": 2, "to": 1, "u1_v": 220000, "u2_v": 22000, "sn_va": 1e9, "uk": 0.13,
             "pk_w": 0, "winding_from": "d", "winding_to": "yn", "clock": 11}},
            {{"id": 21, "from": 3, "to": 2, "u1_v": 380000, "u2_v": 220000, "sn_va": 1e9, "uk": 0.13,
             "pk_w": 0, "winding_from": "yn", "winding_to": "{winding}", "clock": 0}}],
          "lines": [{{"id": 30, "from": 3, "to": 4, "sequence": {{"r1_ohm": 3, "x1_ohm": 30, "c1_f": {c1},
             "r0_ohm": 9, "x0_ohm": 90, "c0_f": 0}}}}],
          "loads": [{{"id": 40, "node": 4, "connection": "delta", "p_w": 3e8, "q_var": 5e7}}]
        }}"#
        );
        let grid = Grid::from_json(&text).unwrap();
        let solve = |symmetry| grid.solve(&Options { symmetry, ..Options::default() }).unwrap();
        let (one, three) = (solve(Symmetry::Symmetric), solve(Symmetry::Asymmetric));
        common::check(&grid, &three);
        for node in 1..=4 {
            let u = one.u_pu(node, Terminal::A).unwrap();
            for t in Terminal::PHASES {
                let v = three.u_pu(node, t).unwrap();
                assert!((u - v).abs() < 1e-5, "{winding} node {node}{t}: {u} {v}");
            }
        }
        let fault = grid.short_circuit(&gridflow::ShortCircuitOptions::default()).unwrap();
        assert!(fault.ik.iter().all(|i| i.is_finite()), "{:?}", fault.ik);
    }
}

/// 100 kVA 20/0.4 kV with a winding group and an earthing of the low-voltage star point,
/// 10 kW from phase a to earth or neutral, and a shunt that gives the low side an earth path.
fn zigzag(group: &str, terminals: &str, earthing: &str) -> Grid {
    let (from, to, clock) = match group {
        "Yzn5" => ("y", "zn", 5),
        "YNzn11" => ("yn", "zn", 11),
        "Dzn0" => ("d", "zn", 0),
        "Yz5" => ("y", "z", 5),
        _ => ("d", "yn", 5),
    };
    Grid::from_json(&format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {{"id": 2, "u_rated_v": 400{terminals}}}],
          "sources": [{{"id": 10, "node": 1, "sk_va": 1e12}}],
          "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 100000,
            "uk": 0.04, "pk_w": 2000, "winding_from": "{from}", "winding_to": "{to}", "clock": {clock}{earthing}}}],
          "shunts": [{{"id": 50, "node": 2, "g1_s": 0.1, "g0_s": 0.1}}],
          "loads": [{{"id": 40, "node": 2, "phases": ["a"], "p_w": 10000, "model": "impedance"}}]}}"#
    ))
    .unwrap()
}

/// Zero sequence of the low side: voltage per phase to earth over current out of the winding.
fn zero_sequence(grid: &Grid) -> (num_complex::Complex64, num_complex::Complex64) {
    let options = Options { tolerance: 1e-12, ..Options::default().symmetry(Symmetry::Asymmetric) };
    let sol = grid.solve(&options).unwrap();
    common::check(grid, &sol);
    let c = sol.conductors();
    let mut out = (num_complex::Complex64::default(), num_complex::Complex64::default());
    for t in Terminal::PHASES {
        let row = (0..c.len()).find(|&k| c.id[k] == 20 && c.side[k] == Side::To && c.terminal[k] == t);
        out.0 += sol.voltage(2, t).unwrap() / 3.0;
        out.1 -= c.current[row.unwrap()] / 3.0;
    }
    out
}

/// A zigzag winding has a tenth of the short-circuit impedance in zero sequence, plus three
/// times the impedance of its star point to earth, whatever the winding opposite.
#[test]
fn zigzag_zero_sequence_impedance() {
    let z =
        num_complex::Complex64::new(0.02, (0.04f64.powi(2) - 0.02f64.powi(2)).sqrt()) * 400.0 * 400.0 / 1e5;
    for group in ["Yzn5", "YNzn11", "Dzn0"] {
        for (earthing, ze) in [("", 0.0), (r#", "earthing_to": {"r_ohm": 0.05}"#, 0.05)] {
            let (v0, i0) = zero_sequence(&zigzag(group, "", earthing));
            let got = -v0 / i0;
            let want = 0.1 * z + 3.0 * ze;
            assert!((got - want).norm() < 1e-6 * want.norm(), "{group} {ze}: {got} vs {want}");
        }
    }
}

#[test]
fn an_unearthed_zigzag_carries_no_zero_sequence_current() {
    let (v0, i0) = zero_sequence(&zigzag("Yz5", "", ""));
    assert!(i0.norm() < 1e-9 && v0.norm() > 1.0, "{v0} {i0}");
}

/// With a neutral conductor at the node, the star point carries the phase load's return.
#[test]
fn a_zigzag_star_point_connects_to_the_neutral() {
    let grid = zigzag("Yzn5", r#", "terminals": ["a","b","c","n"], "earthing": {"n": {"r_ohm": 0.5}}"#, "");
    let sol = grid.solve(&Options::default()).unwrap();
    common::check(&grid, &sol);
    let c = sol.conductors();
    let n = (0..c.len()).find(|&k| c.id[k] == 20 && c.terminal[k] == Terminal::N).unwrap();
    assert!(c.current[n].norm() > 30.0, "{}", c.current[n]);
}

/// Links of no impedance: a tree carries what its nodes draw; a loop splits it so that the
/// currents around it cancel, as equal impedances would.
#[test]
fn link_currents_balance_every_node_of_trees_and_loops() {
    // 1 - 2 - 3 - 4 - 2 is a loop with the tail 1; 4 - 5 twice; 5 - 6 - 7 a tree; 8 apart.
    let ends = [(1, 2), (2, 3), (3, 4), (4, 2), (4, 5), (4, 5), (5, 6), (6, 7)];
    let mut model = Model {
        nodes: (1..=8).map(|i| Node::four_wire(i, Volts(400.0))).collect(),
        links: (20..).zip(ends).map(|(id, (a, b))| Link::new(id, a, b)).collect(),
        sources: vec![Source::new(40, 1)],
        loads: (2..=7)
            .map(|i| {
                let mut load = Load::new(50 + i, i, Watts(1e3 * i as f64), Vars(100.0));
                load.p = PowerSpec::PerPhase(vec![500.0 * i as f64, 0.0, 900.0]);
                load.q = PowerSpec::PerPhase(vec![10.0, -20.0 * i as f64, 0.0]);
                load
            })
            .collect(),
        ..Model::default()
    };
    model.nodes[0] = model.nodes[0].clone().earthed(Terminal::N, Impedance::SOLID);
    let mut balanced = model.clone();
    balanced.nodes = (1..=8).map(|i| Node::new(i, Volts(400.0))).collect();
    for load in &mut balanced.loads {
        load.p = PowerSpec::Total(1e3 * load.node as f64);
        load.q = PowerSpec::Total(100.0);
    }
    for model in [model, balanced] {
        let grid = Grid::new(model).unwrap();
        let sol = grid.solve(&Options::default()).unwrap();
        let (b, c) = (sol.branches(), sol.connections());
        for node in 2..=7 {
            // What the links bring is what the load takes.
            let (mut p, mut q) = (0.0, 0.0);
            for k in 0..b.len() {
                if b.to[k] == node {
                    (p, q) = (p - b.p_to[k], q - b.q_to[k]);
                } else if b.from[k] == node {
                    (p, q) = (p - b.p_from[k], q - b.q_from[k]);
                }
            }
            for k in (0..c.len()).filter(|&k| c.node[k] == node) {
                (p, q) = (p - c.p[k], q - c.q[k]);
            }
            assert!(p.abs() < 1e-6 && q.abs() < 1e-6, "node {node}: {p} W, {q} var");
        }
        let current = |link: i64, terminal: Terminal| {
            let c = sol.conductors();
            let at = (0..c.len())
                .find(|&k| c.id[k] == link && c.side[k] == Side::From && c.terminal[k] == terminal);
            c.current[at.unwrap()]
        };
        let around = current(21, Terminal::A) + current(22, Terminal::A) + current(23, Terminal::A);
        assert!(around.norm() < 1e-9 && current(21, Terminal::A).norm() > 1.0, "{around}");
        assert!((current(24, Terminal::A) - current(25, Terminal::A)).norm() < 1e-9);
    }
}

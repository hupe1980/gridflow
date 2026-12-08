//! Closed-form cases, equivalences and failure reports.

mod common;

use gridflow::model::{Connection, Line, Load, Node, SequenceParameters, Source};
use gridflow::units::{kv, kvar, kw, ohm};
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

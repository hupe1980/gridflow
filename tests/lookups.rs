//! Lookups of one node or conductor: every lookup equals its table row bit for bit, symmetric
//! solutions rotate, and what has no row or no rating has no answer.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::{Impedance, Side, Terminal};
use gridflow::{Fault, FaultKind, FourWire, Grid, Options, ShortCircuitOptions, Solution, Symmetry};
use serde_json::{Value, json};

/// The example feeder with a single-phase load beside its three-phase one, a link to a fourth
/// node, and a line open at its far end to an unenergized fifth node.
fn grid() -> Grid {
    let mut g: Value =
        serde_json::from_str(&std::fs::read_to_string("examples/feeder.json").unwrap()).unwrap();
    g["nodes"]
        .as_array_mut()
        .unwrap()
        .extend([json!({"id": 4, "u_rated_v": 400}), json!({"id": 5, "u_rated_v": 400})]);
    g["links"] = json!([{"id": 50, "from": 3, "to": 4}]);
    let line = g["lines"][0].clone();
    let mut open = line;
    open["id"] = json!(31);
    open["from"] = json!(3);
    open["to"] = json!(5);
    open["to_status"] = json!(false);
    g["lines"].as_array_mut().unwrap().push(open);
    g["loads"].as_array_mut().unwrap().push(json!({"id": 41, "node": 4, "phases": ["a"], "p_w": 20000}));
    Grid::from_json(&g.to_string()).unwrap()
}

fn four_wire() -> Solution {
    grid().four_wire(&FourWire::new(Some(Impedance::ohm(10.0)))).unwrap().solve(&Options::default()).unwrap()
}

fn same(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.to_bits() == b.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

/// Every node and conductor row against its lookup.
fn rows_agree(s: &Solution) {
    let n = s.nodes();
    let (u_pu, u_neutral_pu) = (n.u_pu(), n.u_neutral_pu());
    for r in 0..n.len() {
        let (node, t) = (n.node[r], n.terminal[r]);
        assert_eq!(s.voltage(node, t), Some(n.voltage[r]), "voltage {node} {t:?}");
        assert!(same(s.u_pu(node, t), Some(u_pu[r])), "u_pu {node} {t:?}");
        assert!(same(s.u_neutral_pu(node, t), Some(u_neutral_pu[r])), "u_neutral_pu {node} {t:?}");
    }
    let c = s.conductors();
    assert_eq!(c.loading.len(), c.len());
    for r in 0..c.len() {
        let (id, side, t) = (c.id[r], c.side[r], c.terminal[r]);
        assert_eq!(s.current(id, side, t), Some(c.current[r]), "current {id} {side:?} {t:?}");
        assert!(same(s.loading(id, side, t), c.loading[r]), "loading {id} {side:?} {t:?}");
    }
    // A branch's loading is the largest of its conductors'.
    let b = s.branches();
    for k in 0..b.len() {
        let most = (0..c.len())
            .filter(|&r| c.id[r] == b.id[k])
            .filter_map(|r| c.loading[r])
            .fold(None, |m: Option<f64>, l| Some(m.map_or(l, |m| m.max(l))));
        assert!(same(b.loading[k], most), "branch {} loading", b.id[k]);
    }
}

#[test]
fn four_wire_lookups_equal_their_rows() {
    let s = four_wire();
    assert_eq!(s.symmetry(), Symmetry::Asymmetric);
    let fresh = s.clone();
    rows_agree(&s);
    assert_eq!(s, fresh, "a looked-up solution equals one that was not");

    // The neutral of the cable carries the single-phase load's return; a line rates it like a phase.
    let (ia, i_n) =
        (s.current(30, Side::To, Terminal::A).unwrap(), s.current(30, Side::To, Terminal::N).unwrap());
    assert!(i_n.norm() > 1.0, "neutral current {i_n}");
    assert!((s.loading(30, Side::To, Terminal::N).unwrap() - i_n.norm() / 270.0).abs() < 1e-12);
    assert!((s.loading(30, Side::To, Terminal::A).unwrap() - ia.norm() / 270.0).abs() < 1e-12);
    // A transformer's neutral and a link have no rating.
    assert_eq!(s.loading(20, Side::To, Terminal::N), None);
    assert!(s.loading(20, Side::To, Terminal::A).is_some());
    assert!(s.current(50, Side::From, Terminal::A).unwrap().norm() > 1.0);
    assert_eq!(s.loading(50, Side::From, Terminal::A), None);
    // The open side carries nothing, nor does the unenergized node's line.
    assert_eq!(s.current(31, Side::To, Terminal::A).map(gridflow::Complex64::norm), Some(0.0));
    // Phase to neutral differs from phase to earth where the neutral has risen.
    let (pe, pn) = (s.u_pu(4, Terminal::A).unwrap(), s.u_neutral_pu(4, Terminal::A).unwrap());
    assert!((pe - pn).abs() > 1e-4, "{pe} {pn}");
    assert!(s.u_neutral_pu(4, Terminal::N).unwrap().is_nan());
}

#[test]
fn what_has_no_row_has_no_answer() {
    let s = four_wire();
    assert_eq!(s.current(3, Side::From, Terminal::A), None, "a node id is no branch");
    assert_eq!(s.voltage(30, Terminal::A), None, "a branch id is no node");
    assert_eq!(s.voltage(1, Terminal::N), None, "the medium-voltage node has no neutral");
    assert_eq!(s.u_neutral_pu(1, Terminal::N), None);
    assert_eq!(s.current(20, Side::From, Terminal::N), None, "the delta side has no neutral");
    assert!(s.loading(30, Side::To, Terminal::A).is_some());
    let unrated = grid().solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() }).unwrap();
    assert!(unrated.current(50, Side::To, Terminal::B).is_some());
}

#[test]
fn symmetric_lookups_rotate_and_carry_no_neutral() {
    let s = Grid::from_json(&std::fs::read_to_string("examples/feeder.json").unwrap())
        .unwrap()
        .solve(&Options::default())
        .unwrap();
    assert_eq!(s.symmetry(), Symmetry::Symmetric);
    rows_agree(&s);
    let a = s.current(30, Side::From, Terminal::A).unwrap();
    let rot = |deg: f64| gridflow::Complex64::from_polar(1.0, deg.to_radians());
    assert!((s.current(30, Side::From, Terminal::B).unwrap() - a * rot(-120.0)).norm() < 1e-9 * a.norm());
    assert!((s.current(30, Side::From, Terminal::C).unwrap() - a * rot(120.0)).norm() < 1e-9 * a.norm());
    assert_eq!(s.current(30, Side::From, Terminal::N), Some(gridflow::Complex64::new(0.0, 0.0)));
    assert_eq!(s.loading(30, Side::From, Terminal::C), s.loading(30, Side::From, Terminal::A));
    assert_eq!(s.loading(30, Side::From, Terminal::N), Some(0.0));
    assert_eq!(s.loading(20, Side::To, Terminal::N), None);
    assert_eq!(s.u_neutral_pu(3, Terminal::B), s.u_pu(3, Terminal::B));
    assert!(s.u_neutral_pu(3, Terminal::N).unwrap().is_nan());
}

#[test]
fn fault_solutions_answer_the_same_lookups() {
    let grid = grid().four_wire(&FourWire::new(Some(Impedance::ohm(10.0)))).unwrap();
    let f = grid.fault(&Fault::new(3, FaultKind::PhaseNeutral), &ShortCircuitOptions::default()).unwrap();
    rows_agree(f.solution());
}

/// SC-003: every row of a 10 000-row solution by lookup in well under 10 ms (release build).
#[test]
#[ignore = "timing: run with --release"]
fn lookups_are_constant_time() {
    let mut g = json!({"nodes": [{"id": 1, "u_rated_v": 400}], "sources": [{"id": 0, "node": 1}], "lines": [], "loads": []});
    for k in 2..=3334 {
        g["nodes"].as_array_mut().unwrap().push(json!({"id": k, "u_rated_v": 400}));
        g["lines"].as_array_mut().unwrap().push(json!({"id": 100_000 + k, "from": k - 1, "to": k, "sequence": {"r1_ohm": 1e-4, "x1_ohm": 1e-4, "r0_ohm": 4e-4, "x0_ohm": 4e-4}}));
    }
    let s = Grid::from_json(&g.to_string())
        .unwrap()
        .solve(&Options { symmetry: Symmetry::Asymmetric, ..Options::default() })
        .unwrap();
    let n = s.nodes();
    let start = std::time::Instant::now();
    let mut sum = 0.0;
    for r in 0..n.len() {
        sum += s.u_neutral_pu(n.node[r], n.terminal[r]).unwrap_or(0.0);
    }
    let took = start.elapsed();
    assert!(sum > 0.0);
    assert!(took.as_millis() < 10, "{} rows took {took:?}", n.len());
}

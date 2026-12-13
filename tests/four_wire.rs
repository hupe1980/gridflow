//! Four-wire lines and the four-wire build: Carson's matrices against `OpenDSS`, the positive
//! sequence kept, the build's rules and refusals, and a street of SimBench cable types built
//! four-wire against `OpenDSS`.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Conductor, Impedance, MatrixParameters, Neutral, Terminal, Winding};
use gridflow::units::Meters;
use gridflow::{Batch, Error, FourWire, Grid, LineProfile, Options, Symmetry};
use serde_json::Value;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle")
}

fn read(name: &str) -> String {
    std::fs::read_to_string(dir().join(name)).unwrap()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn street() -> Grid {
    Grid::from_json(&read("four_wire_street.gridflow.json")).unwrap()
}

fn customers(z: f64) -> FourWire {
    FourWire::new(Some(Impedance::ohm(z)))
}

fn problems(e: Error) -> Vec<(Option<i64>, Option<&'static str>, &'static str)> {
    match e {
        Error::Invalid(p) => p.into_iter().map(|p| (p.id, p.field, p.rule)).collect(),
        other => panic!("{other}"),
    }
}

fn terminal(t: &str) -> Terminal {
    match t {
        "a" => Terminal::A,
        "b" => Terminal::B,
        "c" => Terminal::C,
        _ => Terminal::N,
    }
}

/// `OpenDSS`'s Carson matrix (`EarthModel=Carson`) of an LV overhead geometry: every element
/// within 0.1 %.
#[test]
fn geometry_agrees_with_opendss() {
    let case: Value = serde_json::from_str(&read("four_wire_geometry.dss.json")).unwrap();
    let conductors: Vec<Conductor> = case["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| Conductor {
            terminal: terminal(c["terminal"].as_str().unwrap()),
            x: Meters(f(&c["x_m"])),
            y: Meters(f(&c["y_m"])),
            gmr: Meters(f(&c["gmr_m"])),
            r_ohm_per_m: f(&c["r_ohm_per_m"]),
        })
        .collect();
    let m = MatrixParameters::from_geometry(
        &conductors,
        Meters(f(&case["length_m"])),
        f(&case["earth_resistivity_ohm_m"]),
        f(&case["frequency_hz"]),
    )
    .unwrap();
    assert_eq!(m.conductors, [Terminal::A, Terminal::B, Terminal::C, Terminal::N]);
    let mut worst = 0.0f64;
    for (ours, theirs) in [(&m.r_ohm, &case["r_ohm"]), (&m.x_ohm, &case["x_ohm"])] {
        for i in 0..4 {
            for j in 0..4 {
                let t = f(&theirs[i][j]);
                worst = worst.max((ours[i][j] - t).abs() / t.abs());
            }
        }
    }
    println!("geometry: worst relative difference {worst:.2e}");
    assert!(worst < 1e-3, "{worst}");
}

/// What `from_geometry` refuses, every problem at once.
#[test]
fn geometry_refusals() {
    let c = |terminal, x| Conductor {
        terminal,
        x: Meters(x),
        y: Meters(0.0),
        gmr: Meters(0.005),
        r_ohm_per_m: 2e-4,
    };
    let p = problems(
        MatrixParameters::from_geometry(&[c(Terminal::A, 0.0), c(Terminal::A, 0.1)], Meters(0.0), -1.0, 50.0)
            .unwrap_err(),
    );
    let fields: Vec<_> = p.iter().map(|p| p.1.unwrap()).collect();
    assert_eq!(fields, ["length_m", "earth_resistivity_ohm_m", "conductors"], "{p:?}");
    let p = problems(
        MatrixParameters::from_geometry(
            &[c(Terminal::A, 0.0), c(Terminal::B, 0.0)],
            Meters(1.0),
            100.0,
            50.0,
        )
        .unwrap_err(),
    );
    assert_eq!(p.len(), 1, "{p:?}");
}

/// The street built four-wire (solid at the transformer, 10 Ω at each customer) agrees with
/// `OpenDSS`'s four-core cables of the same positive sequence within 1e-6 pu.
#[test]
fn street_agrees_with_opendss() {
    let grid = street().four_wire(&customers(10.0)).unwrap();
    let answer: Value = serde_json::from_str(&read("four_wire_street.dss.json")).unwrap();
    let sol = grid.solve(&Options::default()).unwrap();
    assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
    common::check(&grid, &sol);
    let mut dv = 0.0f64;
    let mut count = 0;
    for (bus, conductors) in answer["nodes"].as_object().unwrap() {
        let node = 100 + bus.strip_prefix('b').unwrap().parse::<i64>().unwrap();
        for (t, v) in conductors.as_object().unwrap() {
            let theirs = gridflow::Complex64::new(f(&v[0]), f(&v[1]));
            let ours = sol.voltage(node, terminal(t)).unwrap();
            dv = dv.max((ours - theirs).norm() / (400.0 / 3f64.sqrt()));
            count += 1;
        }
    }
    println!("street: {count} voltages, dv {dv:.2e} pu");
    assert!(count > 40 && dv < 1e-6, "dv {dv:e} pu");
    // The neutral rises where single-phase loads draw.
    let n = sol.nodes();
    let rise = (0..n.len()).filter(|&r| n.terminal[r] == Terminal::N).map(|r| n.u()[r]).fold(0.0, f64::max);
    assert!(rise > 1.0, "{rise} V");
}

/// The phases keep the positive sequence they came from: a symmetric solve is the three-wire
/// one bit for bit, and balanced loads solved asymmetric differ only by the untransposed cable.
#[test]
fn the_positive_sequence_is_kept() {
    let three = street();
    let mut model = three.model().clone();
    for l in &mut model.loads {
        l.phases = None;
    }
    let three = Grid::new(model).unwrap();
    let four = three.four_wire(&customers(10.0)).unwrap();
    let sym = Options { symmetry: Symmetry::Symmetric, ..Options::default() };
    let (a, b) = (three.solve(&sym).unwrap(), four.solve(&sym).unwrap());
    assert_eq!(a.nodes().voltage, b.nodes().voltage);
    let asym = four.solve(&Options::default()).unwrap();
    let (u3, u4) = (a.nodes(), asym.nodes());
    for r in 0..u3.len() {
        let node = u3.node[r];
        let theirs = asym.u_pu(node, Terminal::A).unwrap();
        assert!((u3.u_pu()[r] - theirs).abs() < 2e-3, "node {node}: {} vs {theirs}", u3.u_pu()[r]);
    }
    assert!(u4.len() > u3.len());
}

/// A line's neutral: four conductors, the neutral's resistance r/k, refused without what its
/// derivation needs.
#[test]
fn a_line_with_its_neutral() {
    let grid = street().four_wire(&customers(10.0).neutral(1001, 95.0 / 150.0)).unwrap();
    let line = grid.model().lines.iter().find(|l| l.id == 1001).unwrap();
    let seq = line.sequence.as_ref().unwrap();
    assert_eq!(seq.neutral, Some(Neutral { ratio: 95.0 / 150.0, earth_resistivity_ohm_m: 100.0 }));
    assert!(seq.r0.is_none() && seq.x0.is_none());
    // The JSON states it in one line.
    assert!(grid.to_json().contains("\"neutral\""));
    let reread = Grid::from_json(&grid.to_json()).unwrap();
    assert_eq!(reread.model(), grid.model());

    let mut model = grid.model().clone();
    let l = model.lines.iter_mut().find(|l| l.id == 1001).unwrap();
    l.length = None;
    let seq = l.sequence.as_mut().unwrap();
    seq.r0 = Some(gridflow::units::Ohms(0.1));
    seq.x0 = Some(gridflow::units::Ohms(0.1));
    let l = model.lines.iter_mut().find(|l| l.id == 1002).unwrap();
    l.sequence.as_mut().unwrap().r1 = gridflow::units::Ohms(0.0);
    let n = model.nodes.iter_mut().find(|n| n.id == 105).unwrap();
    n.terminals.retain(|t| *t != Terminal::N);
    n.earthing.clear();
    let p = problems(Grid::new(model).unwrap_err());
    let rules: Vec<_> = p.iter().map(|p| (p.0, p.2)).collect();
    for want in [
        (Some(1001), "missing_length"),
        (Some(1001), "zero_sequence_with_neutral"),
        (Some(1002), "out_of_range"),
    ] {
        assert!(rules.contains(&want), "{want:?} in {rules:?}");
    }
    assert!(rules.iter().any(|r| r.1 == "neutral_terminal"), "{rules:?}");
}

/// A reactance that drives the derivation out of range is refused when the line is stamped,
/// naming it.
#[test]
fn a_non_finite_derivation_is_refused() {
    let grid = street().four_wire(&customers(10.0)).unwrap();
    let mut model = grid.model().clone();
    model.lines[0].sequence.as_mut().unwrap().x1 = gridflow::units::Ohms(1e300);
    let grid = Grid::new(model).unwrap();
    let e = grid.solve(&Options::default()).unwrap_err();
    assert!(e.to_string().contains("line 1000"), "{e}");
}

/// A cable reinforcement per scenario applies to a line with a neutral; a zero-sequence profile
/// is refused.
#[test]
fn line_profiles_reach_the_neutral_line() {
    let grid = street().four_wire(&customers(10.0)).unwrap();
    let line = grid.model().lines[0].clone();
    let seq = line.sequence.clone().unwrap();
    let thicker = (seq.r1.0 * 0.6, seq.x1.0 * 0.98);
    let batch = Batch::new(2)
        .line(LineProfile::new(line.id).r1_ohm(vec![f64::NAN, thicker.0]).x1_ohm(vec![f64::NAN, thicker.1]));
    let result = grid.solve_batch(batch, &Options::default()).unwrap();
    let mut model = grid.model().clone();
    let s = model.lines[0].sequence.as_mut().unwrap();
    s.r1.0 = thicker.0;
    s.x1.0 = thicker.1;
    let direct = Grid::new(model).unwrap().solve(&Options::default()).unwrap();
    let nodes = result.nodes();
    let rows = nodes.rows();
    let mut worst = 0.0f64;
    for (r, v) in direct.nodes().voltage.iter().enumerate() {
        worst = worst.max((nodes.voltage[rows + r] - v).norm());
    }
    assert!(worst < 1e-6, "{worst} V");
    assert_ne!(nodes.voltage[..rows], nodes.voltage[rows..]);
    let e = grid
        .solve_batch(Batch::new(1).line(LineProfile::new(line.id).r0_ohm(vec![0.1])), &Options::default());
    assert!(e.unwrap_err().to_string().contains("neutral_line"));
}

/// The build's rules: low-voltage nodes get a neutral, earthed at the substation and the
/// customers, a node's own earthing kept, the medium-voltage part untouched.
#[test]
fn the_build_follows_tn_c_s() {
    let three = street();
    let four = three.four_wire(&customers(10.0)).unwrap();
    let m = four.model();
    let loaded: std::collections::HashSet<i64> = m.loads.iter().map(|l| l.node).collect();
    for node in &m.nodes {
        if node.u_rated.0 > 1000.0 {
            assert_eq!(node, three.model().nodes.iter().find(|n| n.id == node.id).unwrap());
            continue;
        }
        assert!(node.has_neutral(), "node {}", node.id);
        let earthing = node.earthing.get(&Terminal::N);
        if node.id == 100 {
            assert_eq!(earthing, Some(&Impedance::SOLID));
        } else if loaded.contains(&node.id) {
            assert_eq!(earthing, Some(&Impedance::ohm(10.0)));
        } else {
            assert_eq!(earthing, None, "joint {}", node.id);
        }
    }
    assert_eq!(m.element_count(), three.model().element_count());
    // No repeated earthing (TN-C) and a substation through 0.5 Ω.
    let tnc = three.four_wire(&FourWire::new(None).substation(Impedance::ohm(0.5))).unwrap();
    let half = Impedance::ohm(0.5);
    for node in tnc.model().nodes.iter().filter(|n| n.u_rated.0 <= 1000.0) {
        let expected = if node.id == 100 { Some(&half) } else { None };
        assert_eq!(node.earthing.get(&Terminal::N), expected, "node {}", node.id);
    }
    tnc.solve(&Options::default()).unwrap();
    // A second build changes nothing.
    let again = four.four_wire(&customers(10.0)).unwrap();
    assert_eq!(again.model(), four.model());
    assert_eq!(again.assumptions(), four.assumptions());
    // A node's own earthing is kept.
    let mut model = three.model().clone();
    let n = model.nodes.iter_mut().find(|n| n.id == 105).unwrap();
    n.terminals.push(Terminal::N);
    n.earthing.insert(Terminal::N, Impedance::ohm(3.0));
    let kept = Grid::new(model).unwrap().four_wire(&customers(10.0)).unwrap();
    let n = kept.model().nodes.iter().find(|n| n.id == 105).unwrap();
    assert_eq!(n.earthing.get(&Terminal::N), Some(&Impedance::ohm(3.0)));
}

/// A source at a low-voltage node makes it a substation.
#[test]
fn a_source_at_low_voltage_is_a_substation() {
    let mut model = street().model().clone();
    model.transformers.clear();
    model.sources[0].node = 100;
    let four = Grid::new(model).unwrap().four_wire(&customers(10.0)).unwrap();
    let n = four.model().nodes.iter().find(|n| n.id == 100).unwrap();
    assert_eq!(n.earthing.get(&Terminal::N), Some(&Impedance::SOLID));
    four.solve(&Options::default()).unwrap();
}

/// One assumption per line whose neutral ratio was taken, after the import's; none when every
/// ratio is stated.
#[test]
fn assumptions_name_the_neutral_taken() {
    let three = street();
    let four = three.four_wire(&customers(10.0)).unwrap();
    let a = four.assumptions();
    assert_eq!(a.len(), three.model().lines.len());
    assert!(a.iter().all(|a| a.rule == "neutral_conductor" && a.table == "lines" && a.value == "1"));
    assert_eq!(a[0].index, Some(1000));
    assert!(a[0].to_string().contains("line 1000"), "{}", a[0]);
    let stated = three.model().lines.iter().fold(customers(10.0), |o, l| o.neutral(l.id, 1.0));
    assert_eq!(three.four_wire(&stated).unwrap().assumptions(), []);
}

/// Everything the build refuses, every problem at once.
#[test]
fn refusals() {
    let three = street();
    // Invalid options.
    let bad = FourWire::new(Some(Impedance::ohm(f64::NAN))).earth_resistivity(-1.0).neutral(1000, 0.0);
    let p = problems(three.four_wire(&bad).unwrap_err());
    let fields: Vec<_> = p.iter().map(|p| p.1.unwrap()).collect();
    assert_eq!(fields, ["customer", "earth_resistivity_ohm_m", "neutral_ratio"], "{p:?}");
    // A delta low-voltage winding and a ratio of a line that is not converted.
    let mut model = three.model().clone();
    model.transformers[0].winding_to = Winding::D;
    model.transformers[0].clock = 0;
    let p = problems(Grid::new(model).unwrap().four_wire(&customers(10.0).neutral(77, 1.0)).unwrap_err());
    assert!(p.contains(&(Some(3), Some("winding_to"), "four_wire_winding")), "{p:?}");
    assert!(p.contains(&(Some(77), Some("neutral_ratio"), "not_converted")), "{p:?}");
    // No low-voltage node.
    let mv =
        Grid::from_json(r#"{"nodes": [{"id": 1, "u_rated_v": 20000}], "sources": [{"id": 2, "node": 1}]}"#)
            .unwrap();
    assert_eq!(
        problems(mv.four_wire(&customers(10.0)).unwrap_err()),
        [(None, Some("nodes"), "no_low_voltage")]
    );
    // A line without length and one without resistance, named at once.
    let mut model = three.model().clone();
    model.lines[2].length = None;
    model.lines[3].sequence.as_mut().unwrap().r1 = gridflow::units::Ohms(0.0);
    let p = problems(Grid::new(model).unwrap().four_wire(&customers(10.0)).unwrap_err());
    assert_eq!(
        p,
        [
            (Some(1002), Some("length_m"), "missing_length"),
            (Some(1003), Some("sequence.r1_ohm"), "out_of_range")
        ]
    );
}

/// The four-wire solve of the street against the three-wire asymmetric one.
#[test]
#[ignore = "timing; run with --release -- --ignored"]
fn timing() {
    let three = street();
    let four = three.four_wire(&customers(10.0)).unwrap();
    let o = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let time = |g: &Grid| {
        let start = std::time::Instant::now();
        for _ in 0..200 {
            g.solve(&o).unwrap();
        }
        start.elapsed().as_secs_f64() / 200.0
    };
    let (t3, t4) = (time(&three), time(&four));
    println!("three-wire {:.1} µs, four-wire {:.1} µs, ratio {:.2}", t3 * 1e6, t4 * 1e6, t4 / t3);
    assert!(t4 < 2.0 * t3);
}

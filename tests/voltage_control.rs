//! Generators that hold a voltage: set points, reactive limits, sharing, and every study on
//! grids that have them.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Control, Model, PowerSpec};
use gridflow::{
    Batch, BranchProfile, ContingencyOptions, Direction, ElementKind, EnvelopeOptions, Error, Grid,
    HostingOptions, Limit, Method, Options, Profile, SensitivityOptions, Solution, SourceProfile, Symmetry,
    Terminal,
};
use serde_json::json;

/// A 20 kV ring of five nodes behind a regulated 110/20 kV transformer, with `generators`.
fn ring(generators: &str) -> Model {
    let line = |id: u32, from: u32, to: u32| {
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "i_rated_a": 300, "sequence":
            {{"r1_ohm": 1.2, "x1_ohm": 1.5, "c1_f": 1e-6, "r0_ohm": 3.6, "x0_ohm": 4.5, "c0_f": 6e-7}}}}"#
        )
    };
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 110000}}, {{"id": 2, "u_rated_v": 20000}}, {{"id": 3, "u_rated_v": 20000}},
          {{"id": 4, "u_rated_v": 20000}}, {{"id": 5, "u_rated_v": 20000}}, {{"id": 6, "u_rated_v": 20000}}],
        "sources": [{{"id": 10, "node": 1, "u_ref_pu": 1.01}}],
        "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 20000, "sn_va": 25e6, "uk": 0.12,
          "pk_w": 100000, "winding_from": "yn", "winding_to": "yn", "clock": 6,
          "tap": {{"side": "from", "pos": 0, "min": -9, "max": 9, "size_v": 1500}}}}],
        "lines": [{}, {}, {}, {}, {}],
        "loads": [{{"id": 40, "node": 4, "p_w": 5e6, "q_var": 1.5e6}}, {{"id": 41, "node": 5, "p_w": 3e6, "q_var": 1e6}},
          {{"id": 42, "node": 6, "p_w": [1.2e6, 0.8e6, 1e6], "q_var": [3e5, 2e5, 2e5]}}],
        "generators": [{generators}]}}"#,
        line(30, 2, 3),
        line(31, 3, 4),
        line(32, 4, 5),
        line(33, 5, 6),
        line(34, 6, 2),
    );
    serde_json::from_str(&text).unwrap()
}

/// A generator at `node` that holds `u` within `limits` (Mvar).
fn plant(id: u32, node: u32, p: f64, u: f64, limits: [Option<f64>; 2]) -> String {
    let limit =
        |name: &str, q: Option<f64>| q.map_or(String::new(), |q| format!(r#", "{name}": {}"#, q * 1e6));
    format!(
        r#"{{"id": {id}, "node": {node}, "p_w": {p}, "control": {{"mode": "voltage", "u_pu": {u}{}{}}}}}"#,
        limit("q_min_var", limits[0]),
        limit("q_max_var", limits[1]),
    )
}

/// Reactive power (var) and whether a limit binds.
fn reactive(sol: &Solution, id: i64) -> (f64, bool) {
    let a = sol.appliances();
    let k = (0..a.len()).find(|&k| a.id[k] == id && a.kind[k] == ElementKind::Generator).unwrap();
    (a.q[k], a.limited[k])
}

/// The voltage a generator at `node` holds: the mean of its phases.
fn held(sol: &Solution, node: i64) -> f64 {
    match sol.symmetry() {
        Symmetry::Symmetric => sol.u_pu(node, Terminal::A).unwrap(),
        _ => {
            [Terminal::A, Terminal::B, Terminal::C].iter().map(|&t| sol.u_pu(node, t).unwrap()).sum::<f64>()
                / 3.0
        }
    }
}

fn solve(model: Model, symmetry: Symmetry) -> Solution {
    let grid = Grid::new(model).unwrap();
    let sol = grid.solve(&Options { tolerance: 1e-10, ..Options::default() }.symmetry(symmetry)).unwrap();
    common::check(&grid, &sol);
    sol
}

const BOTH: [Symmetry; 2] = [Symmetry::Symmetric, Symmetry::Asymmetric];

#[test]
fn a_generator_holds_its_set_point() {
    for symmetry in BOTH {
        let sol = solve(ring(&plant(50, 5, 4e6, 1.03, [None, None])), symmetry);
        assert!((held(&sol, 5) - 1.03).abs() < 1e-9, "{}", held(&sol, 5));
        let (q, limited) = reactive(&sol, 50);
        assert!(q > 1e6 && !limited, "{q} {limited}");
    }
}

/// Four lossless lines in a row, each end held at 1 pu: `P = U²/X·sin δ` turns every line by 60°,
/// so the last node lies 240° behind the first and far from any flat start.
#[test]
fn held_voltages_converge_far_from_the_start() {
    let (u, x, delta) = (110e3_f64, 50.0, 60f64.to_radians());
    let grid = json!({
        "nodes": (1..=5).map(|i| json!({"id": i, "u_rated_v": u})).collect::<Vec<_>>(),
        "sources": [{"id": 10, "node": 1, "sk_va": 1e13}],
        "lines": (1..5).map(|i| json!({"id": 20 + i, "from": i, "to": i + 1,
            "sequence": {"r1_ohm": 0.0, "x1_ohm": x}})).collect::<Vec<_>>(),
        "loads": [{"id": 30, "node": 5, "p_w": u * u / x * delta.sin()}],
        "generators": (2..=5).map(|i| json!({"id": 40 + i, "node": i,
            "control": {"mode": "voltage", "u_pu": 1.0}})).collect::<Vec<_>>(),
    });
    let sol = solve(serde_json::from_value(grid).unwrap(), Symmetry::Symmetric);
    for i in 2..5 {
        let turn = sol.voltage(i, Terminal::A).unwrap() / sol.voltage(i + 1, Terminal::A).unwrap();
        assert!((turn.arg() - delta).abs() < 1e-8, "line {i}: {}°", turn.arg().to_degrees());
    }
}

#[test]
fn a_binding_limit_gives_exactly_the_limit_and_says_so() {
    for symmetry in BOTH {
        let free = reactive(&solve(ring(&plant(50, 5, 4e6, 1.03, [None, None])), symmetry), 50).0 / 1e6;
        let high = solve(ring(&plant(50, 5, 4e6, 1.03, [None, Some(0.5 * free)])), symmetry);
        assert!((reactive(&high, 50).0 - 0.5 * free * 1e6).abs() < 1e-3 && reactive(&high, 50).1);
        assert!(held(&high, 5) < 1.03 - 1e-6);
        let low = solve(ring(&plant(50, 5, 4e6, 1.03, [Some(1.5 * free), None])), symmetry);
        assert!((reactive(&low, 50).0 - 1.5 * free * 1e6).abs() < 1e-3 && reactive(&low, 50).1);
        assert!(held(&low, 5) > 1.03 + 1e-6);
        let fixed = solve(ring(&plant(50, 5, 4e6, 1.03, [Some(1.0), Some(1.0)])), symmetry);
        assert!((reactive(&fixed, 50).0 - 1e6).abs() < 1e-3 && reactive(&fixed, 50).1);
    }
}

#[test]
fn generators_at_one_node_all_at_their_limits_give_their_sum() {
    // The solve without limits, where reactive limits start, needs more than both can give:
    // the shares still add up to it there, and every generator ends at its own limit.
    let total = reactive(&solve(ring(&plant(50, 5, 6e6, 1.03, [None, None])), Symmetry::Symmetric), 50).0;
    let two = [
        plant(50, 5, 2e6, 1.03, [Some(-1.0), Some(0.1 * total / 1e6)]),
        plant(51, 5, 4e6, 1.03, [Some(-1.0), Some(0.3 * total / 1e6)]),
    ];
    let model = ring(&two.join(","));
    let grid = Grid::new(model).unwrap();
    let sol = grid.solve(&Options { tolerance: 1e-10, ..Options::default() }).unwrap();
    common::check(&grid, &sol);
    let q: Vec<_> = (50..52).map(|id| reactive(&sol, id)).collect();
    assert!((q[0].0 - 0.1 * total).abs() < 1.0 && q[0].1, "{q:?}");
    assert!((q[1].0 - 0.3 * total).abs() < 1.0 && q[1].1, "{q:?}");
    assert!(held(&sol, 5) < 1.03 - 1e-6);
}

/// A generator at `node` that holds `held` at `u`.
fn remote(id: u32, node: u32, held: u32, u: f64, q_max: Option<f64>) -> String {
    let limit = q_max.map_or(String::new(), |q| format!(r#", "q_max_var": {}"#, q * 1e6));
    format!(
        r#"{{"id": {id}, "node": {node}, "p_w": 2e6, "control": {{"mode": "voltage", "u_pu": {u}, "node": {held}{limit}}}}}"#
    )
}

#[test]
fn a_generator_holds_the_voltage_of_another_node() {
    for symmetry in BOTH {
        // Node 5 holds node 4, across a line; the transformer's high side across a winding.
        let sol = solve(ring(&remote(50, 5, 4, 1.02, None)), symmetry);
        assert!((held(&sol, 4) - 1.02).abs() < 1e-9, "{}", held(&sol, 4));
        assert!((held(&sol, 5) - 1.02).abs() > 1e-4);
        let free = reactive(&sol, 50).0;
        // At a limit the held node departs from its set point.
        let limited = solve(ring(&remote(50, 5, 4, 1.02, Some(0.5 * free / 1e6))), symmetry);
        assert!(reactive(&limited, 50).1 && held(&limited, 4) < 1.02 - 1e-6);
    }
    let sol = solve(ring(&remote(50, 2, 1, 1.0, None)), Symmetry::Symmetric);
    assert!((held(&sol, 1) - 1.0).abs() < 1e-9);
}

#[test]
fn holding_another_node_is_refused_where_it_cannot_hold() {
    let problems = |generators: &str, cut: bool| {
        let mut model = ring(generators);
        if cut {
            // Node 6 alone, without a source.
            for l in &mut model.lines {
                if l.from == 6 || l.to == 6 {
                    l.from_status = false;
                }
            }
        }
        let e = Grid::new(model).and_then(|g| g.solve(&Options::default())).unwrap_err();
        assert_eq!(e.kind(), "invalid", "{e}");
        e.to_string()
    };
    let shared =
        problems(&[plant(51, 4, 1e6, 1.02, [None, None]), remote(50, 5, 4, 1.02, None)].join(","), false);
    assert!(
        shared.contains("shared_hold") || shared.contains("holds node 4, which generator 51"),
        "{shared}"
    );
    let away = problems(&remote(50, 5, 6, 1.02, None), true);
    assert!(away.contains("holds node 6, which is not energized in its island"), "{away}");
    let unknown = problems(&remote(50, 5, 99, 1.02, None), false);
    assert!(unknown.contains("node 99 does not exist"), "{unknown}");
}

/// A generator with a slope holds `u_pu − slope·Q/U_n` (Kundur 1994, §11.2.2); a negative
/// slope, and two slopes in one hold, are refused by name.
#[test]
fn a_slope_lowers_the_held_voltage_by_the_reactive_power() {
    let sloped = |slope: f64| {
        format!(
            r#"{{"id": 50, "node": 5, "p_w": 1e6, "control": {{"mode": "voltage", "u_pu": 1.03, "slope_v_per_var": {slope}}}}}"#
        )
    };
    for symmetry in BOTH {
        let slope = 2e-4;
        let sol = solve(ring(&sloped(slope)), symmetry);
        let q = reactive(&sol, 50).0;
        let want = 1.03 - slope * q / 20_000.0;
        assert!(
            q > 0.0 && (held(&sol, 5) - want).abs() < 1e-9,
            "{} against {want} at {q} var",
            held(&sol, 5)
        );
    }
    let refused = |generators: &str| {
        let e = Grid::new(ring(generators)).and_then(|g| g.solve(&Options::default())).unwrap_err();
        e.to_string()
    };
    let negative = refused(&sloped(-1e-4));
    assert!(negative.contains("slope_v_per_var is not a finite non-negative number"), "{negative}");
    let two = refused(&[sloped(1e-4), plant(51, 5, 1e6, 1.03, [None, None])].join(","));
    assert!(two.contains("conflicting_slopes") || two.contains("another slope"), "{two}");
}

#[test]
fn generators_at_one_node_share_equally_within_their_limits() {
    let total = reactive(&solve(ring(&plant(50, 5, 6e6, 1.03, [None, None])), Symmetry::Symmetric), 50).0;
    let three = [
        plant(50, 5, 1e6, 1.03, [None, None]),
        plant(51, 5, 2e6, 1.03, [None, Some(0.2 * total / 1e6)]),
        plant(52, 5, 3e6, 1.03, [Some(-9.0), Some(9.0)]),
    ];
    let sol = solve(ring(&three.join(",")), Symmetry::Symmetric);
    let q: Vec<_> = (50..53).map(|id| reactive(&sol, id)).collect();
    assert!((q[1].0 - 0.2 * total).abs() < 1.0 && q[1].1, "{q:?}");
    for k in [0, 2] {
        assert!((q[k].0 - 0.4 * total).abs() < 1.0 && !q[k].1, "{q:?}, total {total}");
    }
}

#[test]
fn a_generator_that_is_off_or_without_voltage_holds_nothing() {
    let mut model = ring(&plant(50, 5, 4e6, 1.03, [None, None]));
    let plain = solve(ring(""), Symmetry::Symmetric);
    model.generators[0].status = false;
    let off = solve(model.clone(), Symmetry::Symmetric);
    assert_eq!(reactive(&off, 50), (0.0, false));
    assert!((held(&off, 5) - held(&plain, 5)).abs() < 1e-9);
    model.generators[0].status = true;
    for l in &mut model.lines {
        l.to_status &= ![32, 33].contains(&l.id);
        l.from_status &= l.id != 33;
    }
    let dark = solve(model, Symmetry::Symmetric);
    assert_eq!(reactive(&dark, 50), (0.0, false));
}

#[test]
fn a_single_phase_generator_holds_its_phase() {
    let mut model = ring(&plant(50, 5, 5e5, 1.0, [None, None]));
    model.generators[0].phases = Some(vec![Terminal::B]);
    let sol = solve(model, Symmetry::Asymmetric);
    assert!((sol.u_pu(5, Terminal::B).unwrap() - 1.0).abs() < 1e-9);
    assert!((sol.u_pu(5, Terminal::A).unwrap() - 1.0).abs() > 1e-4);
}

#[test]
fn contradictory_controls_are_refused_by_name() {
    let rules = |model: Model| -> Vec<(Option<i64>, &'static str)> {
        match Grid::new(model).and_then(|g| g.solve(&Options::default())) {
            Err(Error::Invalid(p)) => p.iter().map(|p| (p.id, p.rule)).collect(),
            other => panic!("{other:?}"),
        }
    };
    let pair = [plant(50, 5, 1e6, 1.0, [None, None]), plant(51, 5, 1e6, 1.02, [None, None])].join(",");
    assert_eq!(rules(ring(&pair)), [(Some(51), "conflicting_set_points")]);
    assert_eq!(rules(ring(&plant(50, 5, 1e6, 0.0, [None, None]))).len(), 1);
    assert_eq!(rules(ring(&plant(50, 5, 1e6, 1.0, [Some(2.0), Some(1.0)]))).len(), 1);
    let mut model = ring(&plant(50, 5, 1e6, 1.0, [None, None]));
    model.generators[0].control = Some(Control::Voltage {
        u_pu: f64::NAN,
        node: None,
        slope_v_per_var: None,
        q_min_var: None,
        q_max_var: Some(f64::NAN),
    });
    assert!(rules(model).iter().all(|(id, _)| *id == Some(50)));
    let mut model = ring(&plant(50, 5, 1e6, 1.0, [None, None]));
    model.loads[0].control = model.generators[0].control.clone();
    assert!(rules(model).iter().any(|(id, _)| *id == Some(40)));
}

#[test]
fn the_fixed_point_is_refused_with_the_reason() {
    let grid = Grid::new(ring(&plant(50, 5, 4e6, 1.03, [None, None]))).unwrap();
    let options = Options { method: Method::FixedPoint, ..Options::default() };
    for e in [
        grid.solve(&options).unwrap_err(),
        grid.solve_batch(Batch::new(2), &options).and_then(|b| b.solution(0)).unwrap_err(),
    ] {
        assert_eq!(e.kind(), "unsupported");
        assert!(e.to_string().contains("hold a voltage"), "{e}");
    }
}

#[test]
fn an_error_names_the_generator_that_holds_the_worst_node() {
    let plants = [3, 4, 5, 6].map(|node| plant(50 + node, node, 4e6, 1.0, [None, None]));
    let mut model = ring(&plants.join(","));
    model.loads[1].p = PowerSpec::Total(2e9);
    let e = Grid::new(model).unwrap().solve(&Options::default()).unwrap_err();
    assert_eq!(e.kind(), "not_converged", "{e}");
    let text = e.to_string();
    let worst = (3..=6).find(|node| text.contains(&format!("largest at node {node} ")));
    let generator = 50 + worst.unwrap_or_else(|| panic!("{e}"));
    assert!(text.contains(&format!("generator {generator} controls the voltage")), "{e}");
}

#[test]
fn an_unsolvable_case_names_the_generators_at_a_limit() {
    // Without limits the generators carry the load; at 2 Mvar each the grid collapses.
    let plants = [3, 4].map(|node| plant(50 + node, node, 1e6, 1.03, [Some(-2.0), Some(2.0)]));
    let mut model = ring(&plants.join(","));
    model.loads[0].q = PowerSpec::Total(40e6);
    model.loads[1].q = PowerSpec::Total(40e6);
    let free = {
        let mut open = model.clone();
        for g in &mut open.generators {
            g.control = Some(Control::Voltage {
                u_pu: 1.03,
                node: None,
                slope_v_per_var: None,
                q_min_var: None,
                q_max_var: None,
            });
        }
        Grid::new(open).unwrap().solve(&Options::default())
    };
    let e = Grid::new(model).unwrap().solve(&Options::default()).unwrap_err();
    assert_eq!(e.kind(), "not_converged", "{e}");
    let text = e.to_string();
    assert!(text.contains("unsolvable"), "{e}");
    assert!(text.contains("at a reactive limit: generators 53, 54"), "{e}");
    assert!(text.contains("raise the reactive limits named"), "{e}");
    assert!(free.is_ok(), "without limits: {:?}", free.err());
}

#[test]
fn a_batch_with_set_points_equals_single_solves() {
    let generators =
        [plant(50, 5, 4e6, 1.02, [Some(-3.0), Some(3.0)]), plant(51, 3, 2e6, 1.0, [None, None])].join(",");
    let model = ring(&generators);
    let grid = Grid::new(model.clone()).unwrap();
    let n = 40;
    let u: Vec<f64> = (0..n).map(|k| if k % 7 == 3 { f64::NAN } else { 0.98 + 0.0017 * k as f64 }).collect();
    let p: Vec<f64> = (0..n).map(|k| 1e5 * k as f64).collect();
    let on: Vec<bool> = (0..n).map(|k| k % 5 != 0).collect();
    let angle: Vec<f64> = (0..n).map(|k| 0.1 * k as f64).collect();
    let closed: Vec<bool> = (0..n).map(|k| k % 4 != 0).collect();
    for symmetry in BOTH {
        for switched in [false, true] {
            let mut batch = Batch::new(n)
                .generator(Profile::new(50).u_pu(u.clone()).p_w(p.clone()))
                .generator(Profile::new(51).status(on.clone()))
                .source(SourceProfile::new(10).angle_rad(angle.clone()));
            if switched {
                batch = batch.branch(BranchProfile::new(32).from_status(closed.clone()));
            }
            let options = Options { tolerance: 1e-10, ..Options::default() }.symmetry(symmetry);
            let out = grid.solve_batch(batch, &options).unwrap();
            for k in 0..n {
                let mut single = model.clone();
                let set = if u[k].is_nan() { 1.02 } else { u[k] };
                single.generators[0].control = Some(Control::Voltage {
                    u_pu: set,
                    node: None,
                    slope_v_per_var: None,
                    q_min_var: Some(-3e6),
                    q_max_var: Some(3e6),
                });
                single.generators[0].p = PowerSpec::Total(p[k]);
                single.generators[1].status = on[k];
                single.sources[0].angle_rad = angle[k];
                single.lines[2].from_status = !switched || closed[k];
                let (a, b) = (out.solution(k).unwrap(), solve(single, symmetry));
                for (x, y) in a.nodes().voltage.iter().zip(&b.nodes().voltage) {
                    assert!((x - y).norm() <= 1e-7 * y.norm().max(1.0), "scenario {k}: {x} vs {y}");
                }
                assert!((reactive(&a, 50).0 - reactive(&b, 50).0).abs() < 1.0);
            }
        }
    }
}

#[test]
fn a_batch_refuses_set_points_nothing_can_hold() {
    let grid = Grid::new(ring(&format!(
        r#"{}, {{"id": 51, "node": 3, "p_w": 1}}"#,
        plant(50, 5, 4e6, 1.02, [None, None])
    )))
    .unwrap();
    let rule = |b: Batch| grid.solve_batch(b, &Options::default()).unwrap_err().problems()[0].rule;
    assert_eq!(rule(Batch::new(2).generator(Profile::new(51).u_pu(vec![1.0; 2]))), "unused");
    assert_eq!(rule(Batch::new(2).load(Profile::new(40).u_pu(vec![1.0; 2]))), "unused");
    assert_eq!(rule(Batch::new(2).generator(Profile::new(50).u_pu(vec![1.0]))), "wrong_length");
    assert_eq!(rule(Batch::new(2).generator(Profile::new(50).u_pu(vec![1.0, -1.0]))), "not_positive");
    assert_eq!(rule(Batch::new(1).generator(Profile::new(50).q_var(vec![1.0]))), "q_with_control");
}

/// A link joins two nodes whose generators hold different voltages in some scenarios only.
#[test]
fn set_points_that_conflict_once_switched_fail_their_scenario() {
    let generators = [plant(50, 5, 1e6, 1.0, [None, None]), plant(51, 6, 1e6, 1.01, [None, None])].join(",");
    let mut model = ring(&generators);
    model.links = serde_json::from_str(r#"[{"id": 60, "from": 5, "to": 6, "from_status": false}]"#).unwrap();
    let grid = Grid::new(model).unwrap();
    let batch = Batch::new(2).branch(BranchProfile::new(60).from_status(vec![false, true]));
    let out = grid.solve_batch(batch, &Options::default()).unwrap();
    assert!(out.solution(0).is_ok());
    let e = out.solution(1).unwrap_err();
    assert_eq!(e.problems().first().map(|p| p.rule), Some("conflicting_set_points"), "{e}");
    assert!(e.to_string().contains("50") && e.to_string().contains("51"), "{e}");
}

/// A generator and its reactive limits (var).
type Limits = (i64, f64, f64);

/// A small deterministic generator (`SplitMix64`; Steele, Lea & Flood 2014, OOPSLA).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn within(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// Whatever the set points and limits: a converged result keeps every limit, holds the set
/// point where none binds, and at a limit lies on the side the limit explains.
#[test]
fn a_thousand_random_grids_keep_their_limits_or_fail() {
    let mut rng = Rng(15);
    let (mut solved, mut binding, mut failed) = (0, 0, 0);
    for case in 0..1000 {
        let mut plants = Vec::new();
        // Per node: its set point and its generators with their limits.
        let mut groups: Vec<(i64, f64, Vec<Limits>)> = Vec::new();
        for node in [3u32, 4, 5, 6] {
            if rng.next() < 0.35 {
                continue;
            }
            let u = rng.within(0.96, 1.06);
            let mut members = Vec::new();
            for _ in 0..=(rng.next() * 2.0) as usize {
                let id = 50 + plants.len() as u32;
                let lo = (rng.next() < 0.8).then(|| rng.within(-6.0, 1.0));
                let hi = (rng.next() < 0.8).then(|| lo.unwrap_or(-2.0) + rng.within(0.0, 5.0));
                plants.push(plant(id, node, rng.within(0.0, 5e6), u, [lo, hi]));
                let open = |q: Option<f64>, x: f64| q.map_or(x, |q| q * 1e6);
                members.push((i64::from(id), open(lo, f64::NEG_INFINITY), open(hi, f64::INFINITY)));
            }
            groups.push((i64::from(node), u, members));
        }
        let mut model = ring(&plants.join(","));
        for l in &mut model.loads {
            if let PowerSpec::Total(p) = &mut l.p {
                *p *= rng.within(0.0, 4.0);
            }
        }
        let symmetry = BOTH[case % 2];
        let options = Options { tolerance: 1e-10, ..Options::default() }.symmetry(symmetry);
        let sol = match Grid::new(model).unwrap().solve(&options) {
            Ok(sol) => sol,
            Err(e) => {
                assert_eq!(e.kind(), "not_converged", "case {case}: {e}");
                failed += 1;
                continue;
            }
        };
        solved += 1;
        for (node, set, members) in &groups {
            let u = held(&sol, *node);
            for &(id, lo, hi) in members {
                let (q, limited) = reactive(&sol, id);
                assert!(q >= lo - 1e-3 && q <= hi + 1e-3, "case {case}: {q} outside {lo}..{hi}");
                if u < set - 1e-8 {
                    assert!((q - hi).abs() < 1e-2 && limited, "case {case}: {u} < {set} with {q} of {hi}");
                } else if u > set + 1e-8 {
                    assert!((q - lo).abs() < 1e-2 && limited, "case {case}: {u} > {set} with {q} of {lo}");
                }
                binding += usize::from(limited);
            }
        }
    }
    println!("{solved} solved, {failed} without a solution, {binding} generators at a limit");
    assert!(solved > 950 && binding > 300, "{solved} {binding}");
}

#[test]
fn tap_regulation_works_beside_a_held_voltage() {
    let mut model = ring(&plant(50, 5, 4e6, 1.0, [Some(-2.0), Some(2.0)]));
    model.regulators = serde_json::from_str(
        r#"[{"id": 70, "transformer": 20, "side": "to", "u_set_v": 20600, "u_band_v": 400}]"#,
    )
    .unwrap();
    let sol = solve(model, Symmetry::Symmetric);
    let u = sol.u_pu(2, Terminal::A).unwrap() * 20000.0;
    assert!((u - 20600.0).abs() <= 200.0, "{u}");
    let (q, limited) = reactive(&sol, 50);
    assert!(limited || (held(&sol, 5) - 1.0).abs() < 1e-9, "{q}");
}

/// Every reported capacity is feasible, and one percent more breaks the reported limit.
#[test]
fn hosting_capacity_and_envelopes_respond_to_the_held_voltage() {
    let model = ring(&plant(50, 5, 4e6, 1.02, [Some(-3.0), Some(3.0)]));
    let grid = Grid::new(model.clone()).unwrap();
    let violates = |node: &[i64], p: f64| {
        let mut m = model.clone();
        for (k, &n) in node.iter().enumerate() {
            let text = format!(r#"{{"id": {}, "node": {n}, "p_w": {p}}}"#, 900 + k);
            m.generators.push(serde_json::from_str(&text).unwrap());
        }
        let sol = solve(m, Symmetry::Asymmetric);
        let high = sol.nodes().u_pu().iter().any(|&u| u > 1.1 + 1e-6 || u < 0.9 - 1e-6);
        high || sol.branches().loading.iter().flatten().any(|&l| l > 1.0 + 1e-6)
    };
    let options = HostingOptions { direction: Direction::Generation, ..HostingOptions::default() };
    let table = grid.hosting_capacity(&options).unwrap();
    for k in 0..table.len() {
        if matches!(table.limit[k], Limit::NotConverged | Limit::MaxPower) {
            continue;
        }
        let (node, p) = (table.node[k], table.p_w[k]);
        assert!(!violates(&[node], p), "node {node} at {p}");
        assert!(violates(&[node], 1.01 * p + 1e3), "node {node} above {p}");
    }
    let connections = vec![4, 6];
    let options = EnvelopeOptions { nodes: Some(connections.clone()), ..EnvelopeOptions::default() };
    let table = grid.envelopes(None, &options).unwrap();
    assert!(!violates(&connections, table.export_w[0]));
    assert!(violates(&connections, 1.01 * table.export_w[0] + 1e3));
}

#[test]
fn contingencies_hold_the_voltage_after_every_outage() {
    let model = ring(&plant(50, 5, 4e6, 1.02, [Some(-3.0), Some(3.0)]));
    let table = Grid::new(model.clone()).unwrap().contingencies(&ContingencyOptions::default()).unwrap();
    for k in 0..table.len() {
        let Some(out) = table.outage[k] else { continue };
        let mut m = model.clone();
        m.lines
            .iter_mut()
            .filter(|l| l.id == out)
            .for_each(|l| (l.from_status, l.to_status) = (false, false));
        if m.transformers[0].id == out {
            continue;
        }
        let sol = solve(m, Symmetry::Asymmetric);
        let max = sol.nodes().u_pu().iter().fold(0.0f64, |a, &u| a.max(u));
        assert!(table.converged[k] && (table.u_max_pu[k] - max).abs() < 1e-6, "outage {out}");
    }
}

/// At the node a generator holds nothing moves the voltage; at a limit it moves.
#[test]
fn sensitivities_vanish_where_the_voltage_is_held() {
    let options = SensitivityOptions {
        solve: Options { tolerance: 1e-12, ..Options::default() }.symmetry(Symmetry::Symmetric),
        ..SensitivityOptions::default()
    };
    let at = |limits| {
        let s = Grid::new(ring(&plant(50, 5, 4e6, 1.02, limits))).unwrap().sensitivities(&options).unwrap();
        let c = s.site.iter().position(|&n| n == 4).unwrap();
        let r = s.node.iter().position(|&n| n == 5).unwrap();
        s.du_dq[c * s.rows() + r].abs()
    };
    assert!(at([None, None]) < 1e-12, "{}", at([None, None]));
    assert!(at([None, Some(0.1)]) > 1e-5);
}

#[test]
fn estimation_needs_the_reactive_power_measured() {
    let mut model = ring(&plant(50, 5, 4e6, 1.02, [None, None]));
    let truth = solve(model.clone(), Symmetry::Symmetric);
    let q = reactive(&truth, 50).0;
    let u = truth.u_pu(2, Terminal::A).unwrap() * 20000.0 / 3f64.sqrt();
    let text = format!(r#"[{{"kind": "voltage", "id": 100, "node": 2, "u_v": {u}, "sigma_v": 10}}]"#);
    model.measurements = serde_json::from_str(&text).unwrap();
    let options = Options::default().symmetry(Symmetry::Symmetric);
    let e = Grid::new(model.clone()).unwrap().estimate(&options).unwrap_err();
    assert_eq!(
        e.problems().first().map(|p| (p.id, p.rule)),
        Some((Some(50), "unmeasured_reactive_power")),
        "{e}"
    );
    let power = format!(
        r#"[{{"kind": "power", "id": 101, "element": 50, "p_w": 4e6, "q_var": {q}, "sigma_w": 1000}}]"#
    );
    model.measurements.extend(serde_json::from_str::<Vec<gridflow::model::Measurement>>(&power).unwrap());
    Grid::new(model).unwrap().estimate(&options).unwrap();
}

#[test]
fn power_grid_model_regulators_are_read_and_updated() {
    let read = |name: &str| {
        std::fs::read_to_string(format!("tests/data/oracle/regulated_free.{name}.json")).unwrap()
    };
    let grid = Grid::from_pgm_json(&read("input")).unwrap();
    let generator = grid.model().generators[0].id;
    let input: serde_json::Value = serde_json::from_str(&read("input")).unwrap();
    let regulator = &input["data"]["voltage_regulator"][0];
    let id = regulator["id"].as_i64().unwrap();
    assert_eq!(regulator["regulated_object"].as_i64(), Some(generator));
    let update = |row: &str| {
        grid.batch_from_pgm_json(&format!(
            r#"{{"version": "1.0", "type": "update", "is_batch": true, "attributes": {{}},
            "data": [{{"voltage_regulator": [{row}], "sym_gen": [{{"id": {generator}, "q_specified": 5e6}}]}}]}}"#
        ))
    };
    let batch = update(&format!(r#"{{"id": {id}, "u_ref": 1.015, "status": 1}}"#)).unwrap();
    let sol = grid.solve_batch(batch, &Options::default()).unwrap().solution(0).unwrap();
    let node = grid.model().generators[0].node;
    assert!((held(&sol, node) - 1.015).abs() < 1e-7);
    for row in [r#""status": 0"#, r#""q_min": 1"#, r#""q_max": 1"#] {
        let e = update(&format!(r#"{{"id": {id}, {row}}}"#)).unwrap_err();
        assert!(e.kind() == "unsupported" && e.to_string().contains("voltage regulator"), "{e}");
    }
    assert!(update(r#"{"id": 987654, "u_ref": 1}"#).is_err());
    // A regulated load is refused.
    let load = input["data"]["sym_load"][0]["id"].as_i64().unwrap();
    let mut other = input.clone();
    other["data"]["voltage_regulator"][0]["regulated_object"] = load.into();
    assert_eq!(Grid::from_pgm_json(&other.to_string()).unwrap_err().kind(), "unsupported");
}

#[test]
fn the_control_round_trips_through_json() {
    let grid = Grid::new(ring(&plant(50, 5, 4e6, 1.03, [Some(-1.0), None]))).unwrap();
    assert_eq!(Grid::from_json(&grid.to_json()).unwrap().model(), grid.model());
}

//! A load or generator whose phases are listed in another order: value k of a per-phase power
//! belongs to entry k of `phases`, so a turned connection equals permuted powers.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::{Batch, Grid, Options, Profile, Terminal};

/// A house at the end of a 300 m four-core cable.
fn grid(element: &str, connection: &str, phases: &str, p: [f64; 3], q: [f64; 3]) -> Grid {
    Grid::from_json(&format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {{"n": {{}}}}}},
                       {{"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}}],
            "sources": [{{"id": 10, "node": 1}}],
            "lines": [{{"id": 20, "from": 1, "to": 2, "length_m": 300,
                       "sequence": {{"r1_ohm": 0.1, "x1_ohm": 0.03, "neutral": {{}}}}}}],
            "{element}": [{{"id": 30, "node": 2, "connection": "{connection}", "phases": {phases},
                       "p_w": {p:?}, "q_var": {q:?}}}]}}"#
    ))
    .unwrap()
}

const P: [f64; 3] = [6000.0, 2000.0, 500.0];
const Q: [f64; 3] = [300.0, 200.0, 100.0];
const GIVEN: &str = r#"["a", "b", "c"]"#;

/// Every order of the phases, with where entry k of the order sits in a, b, c.
const ORDERS: [(&str, [usize; 3]); 3] =
    [(r#"["b", "c", "a"]"#, [1, 2, 0]), (r#"["c", "a", "b"]"#, [2, 0, 1]), (r#"["b", "a", "c"]"#, [1, 0, 2])];

/// `values[k]` moved to phase `order[k]`.
fn onto(values: [f64; 3], order: [usize; 3]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (k, &phase) in order.iter().enumerate() {
        out[phase] = values[k];
    }
    out
}

fn same(a: &gridflow::Solution, b: &gridflow::Solution, what: &str) {
    for t in [Terminal::A, Terminal::B, Terminal::C, Terminal::N] {
        let d = (a.voltage(2, t).unwrap() - b.voltage(2, t).unwrap()).norm() / 230.94;
        assert!(d < 1e-12, "{what}, terminal {t}: {d:e} pu");
    }
}

#[test]
fn a_turned_connection_equals_permuted_powers() {
    let options = Options::default();
    for element in ["loads", "generators"] {
        for (phases, order) in ORDERS {
            let turned = grid(element, "wye", phases, P, Q).solve(&options).unwrap();
            let permuted =
                grid(element, "wye", GIVEN, onto(P, order), onto(Q, order)).solve(&options).unwrap();
            same(&turned, &permuted, &format!("{element} on {phases}"));
        }
        // Delta: entry k is the pair from phase k to the next entry, so a cyclic turn moves the
        // pairs ab, bc, ca as it moves the phases.
        for (phases, order) in &ORDERS[..2] {
            let turned = grid(element, "delta", phases, P, Q).solve(&options).unwrap();
            let permuted =
                grid(element, "delta", GIVEN, onto(P, *order), onto(Q, *order)).solve(&options).unwrap();
            same(&turned, &permuted, &format!("delta {element} on {phases}"));
        }
    }
}

#[test]
fn a_batch_profile_follows_the_turned_connection() {
    let options = Options::default();
    let steps = [P, [100.0, 4000.0, 900.0]];
    let profile = || Batch::new(2).load(Profile::new(30).p_w(steps.concat()).q_var([Q, Q].concat()));
    for connection in ["wye", "delta"] {
        let (phases, order) = ORDERS[0];
        let batch = grid("loads", connection, phases, [0.0; 3], [0.0; 3]);
        let result = batch.solve_batch(profile(), &options).unwrap();
        for (k, p) in steps.into_iter().enumerate() {
            let alone = grid("loads", connection, GIVEN, onto(p, order), onto(Q, order));
            same(
                &result.solution(k).unwrap(),
                &alone.solve(&options).unwrap(),
                &format!("{connection} step {k}"),
            );
        }
    }
}

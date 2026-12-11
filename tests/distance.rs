//! Distances along the grid and lengths of lines.

use gridflow::units::m;
use gridflow::{Error, Grid, Options};
use serde_json::{Value, json};

fn line(id: i64, from: i64, to: i64, length: impl Into<Option<f64>>) -> Value {
    let mut line = json!({"id": id, "from": from, "to": to, "sequence": {"r1_ohm": 0.1, "x1_ohm": 0.1}});
    if let Some(length) = length.into() {
        line["length_m"] = json!(length);
    }
    line
}

/// Source 1, a transformer to 2, a ring 2-3-4-5-2, a link 4-6 and a line without a length 6-7.
fn ring() -> Value {
    json!({
        "nodes": (1..=7).map(|id| json!({"id": id, "u_rated_v": if id == 1 { 10e3 } else { 400.0 }}))
            .collect::<Vec<_>>(),
        "sources": [{"id": 10, "node": 1}],
        "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10e3, "u2_v": 400.0, "sn_va": 4e5,
            "uk": 0.04, "pk_w": 4600.0, "winding_from": "d", "winding_to": "yn", "clock": 5}],
        "lines": [line(30, 2, 3, 100.0), line(31, 3, 4, 250.0), line(32, 4, 5, 50.0),
            line(33, 5, 2, 120.0), line(34, 6, 7, None)],
        "links": [{"id": 50, "from": 4, "to": 6}],
        "loads": [{"id": 40, "node": 4, "p_w": 30e3}],
    })
}

fn load(model: &Value) -> Grid {
    Grid::from_json(&model.to_string()).unwrap()
}

fn distances(model: &Value, from: Option<i64>) -> Vec<Option<f64>> {
    load(model).distances(from).unwrap().into_iter().map(|d| d.map(|d| d.0)).collect()
}

#[test]
fn distances_are_the_shortest_way_over_closed_lines() {
    let mut model = ring();
    let d = [Some(0.0), Some(0.0), Some(100.0), Some(170.0), Some(120.0), Some(170.0), None];
    assert_eq!(distances(&model, None), d);
    let d = [Some(170.0), Some(170.0), Some(250.0), Some(0.0), Some(50.0), Some(0.0), None];
    assert_eq!(distances(&model, Some(4)), d);
    // The ring opened at one end of a line: the way around, through the known lengths only.
    model["lines"][3]["to_status"] = json!(false);
    let d = [Some(0.0), Some(0.0), Some(100.0), Some(350.0), Some(400.0), Some(350.0), None];
    assert_eq!(distances(&model, None), d);
}

#[test]
fn distances_start_at_every_source_in_service() {
    let mut model = ring();
    model["sources"].as_array_mut().unwrap().push(json!({"id": 11, "node": 4}));
    assert_eq!(distances(&model, None)[4], Some(50.0));
    model["sources"][1]["status"] = json!(false);
    assert_eq!(distances(&model, None)[4], Some(120.0));
}

#[test]
fn an_unknown_start_is_an_error() {
    let Err(Error::Invalid(p)) = load(&ring()).distances(Some(99)) else { panic!("accepted") };
    assert_eq!((p[0].rule, p[0].id), ("unknown_node", Some(99)));
}

/// A length changes no result, and is written only where given.
#[test]
fn a_length_changes_no_result_and_survives_a_round_trip() {
    let with = load(&ring());
    let mut model = with.model().clone();
    for l in &mut model.lines {
        l.length = None;
    }
    let without = Grid::new(model).unwrap();
    let (a, b) = (with.solve(&Options::default()).unwrap(), without.solve(&Options::default()).unwrap());
    assert_eq!((a.nodes(), a.branches().loading.clone()), (b.nodes(), b.branches().loading.clone()));
    assert!(!without.to_json().contains("length_m"));
    let again = Grid::from_json(&with.to_json()).unwrap();
    assert_eq!(again.model(), with.model());
    assert_eq!(again.model().lines[0].length, Some(m(100.0)));
}

#[test]
fn lengths_that_are_negative_or_not_finite_are_listed() {
    let mut model = load(&ring()).model().clone();
    model.lines[0].length = Some(m(-1.0));
    model.lines[1].length = Some(m(f64::INFINITY));
    let Err(Error::Invalid(p)) = Grid::new(model) else { panic!("accepted") };
    let found: Vec<_> = p.iter().map(|p| (p.id, p.field, p.rule)).collect();
    assert_eq!(found, [(Some(30), Some("length_m"), "negative"), (Some(31), Some("length_m"), "not_finite")]);
}

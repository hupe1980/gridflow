//! Every invalid grid yields all its expected problems at once, limits refuse before
//! parsing, and input text is escaped in messages.

use gridflow::{Error, Grid, Limits, Options};

fn rules(text: &str) -> Vec<(String, Option<i64>, &'static str)> {
    match Grid::from_json(text).and_then(|g| g.solve(&Options::default()).map(|_| g)) {
        Err(Error::Invalid(problems)) => {
            for p in &problems {
                assert!(!p.message.is_empty() && !p.fix.is_empty(), "{p}");
            }
            problems.iter().map(|p| (p.element.to_string(), p.id, p.rule)).collect()
        }
        Err(e) => panic!("expected invalid, got {e}"),
        Ok(_) => panic!("expected invalid, got a grid"),
    }
}

#[test]
fn catalogue_reports_every_problem() {
    let text = r#"{
      "frequency_hz": 0,
      "nodes": [
        {"id": 1, "u_rated_v": 10000},
        {"id": 2, "u_rated_v": -400, "terminals": ["a", "a"], "earthing": {"n": {"r_ohm": 0}}},
        {"id": 3, "u_rated_v": 400}
      ],
      "lines": [
        {"id": 1, "from": 1, "to": 9, "sequence": {"r1_ohm": 0, "x1_ohm": 0}},
        {"id": 11, "from": 1, "to": 3, "sequence": {"r1_ohm": 1, "x1_ohm": 1}},
        {"id": 12, "from": 3, "to": 3, "matrix": {"conductors": ["a","n"], "r_ohm": [[1,2],[3,1]], "x_ohm": [[1]]}}
      ],
      "transformers": [
        {"id": 20, "from": 1, "to": 3, "u1_v": 10000, "u2_v": 400, "sn_va": 1e5, "uk": 1.5,
         "pk_w": 1e6, "i0": 0, "p0_w": 10, "winding_from": "d", "winding_to": "yn", "clock": 4,
         "tap": {"side": "from", "pos": 5, "min": -2, "max": 2, "size_v": 100}}
      ],
      "sources": [{"id": 30, "node": 1, "u_ref_pu": 0, "sk_va": -1}],
      "loads": [
        {"id": 40, "node": 3, "phases": ["a", "n"], "p_w": [1, 2, 3]},
        {"id": 41, "node": 3, "connection": "delta", "phases": ["a"], "p_w": 1}
      ],
      "shunts": [{"id": 50, "node": 7}]
    }"#;
    let found = rules(text);
    let expected = [
        ("grid", None, "not_positive"),
        ("line", Some(1), "duplicate_id"),
        ("node", Some(2), "not_positive"),
        ("node", Some(2), "duplicate_terminal"),
        ("node", Some(2), "unknown_terminal"),
        ("line", Some(1), "unknown_node"),
        ("line", Some(1), "zero_impedance"),
        ("line", Some(11), "voltage_mismatch"),
        ("line", Some(12), "same_node"),
        ("line", Some(12), "unknown_terminal"),
        ("line", Some(12), "not_symmetric"),
        ("line", Some(12), "not_square"),
        ("transformer", Some(20), "out_of_range"),
        ("transformer", Some(20), "clock_parity"),
        ("source", Some(30), "not_positive"),
        ("load", Some(40), "bad_phases"),
        ("load", Some(40), "wrong_length"),
        ("load", Some(41), "bad_phases"),
        ("shunt", Some(50), "unknown_node"),
    ];
    for (kind, id, rule) in expected {
        assert!(
            found.iter().any(|(k, i, r)| k == kind && *i == id && *r == rule),
            "missing {kind} {id:?} {rule} in {found:#?}"
        );
    }
}

#[test]
fn floating_neutral_is_refused_with_a_fix() {
    let text = r#"{
      "nodes": [
        {"id": 1, "u_rated_v": 10000},
        {"id": 2, "u_rated_v": 400, "terminals": ["a","b","c","n"]},
        {"id": 3, "u_rated_v": 400, "terminals": ["a","b","c","n"]}
      ],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 250000,
        "uk": 0.04, "winding_from": "d", "winding_to": "y", "clock": 5}],
      "lines": [{"id": 30, "from": 2, "to": 3, "matrix": {"conductors": ["a","b","c","n"],
        "r_ohm": [[0.1,0,0,0],[0,0.1,0,0],[0,0,0.1,0],[0,0,0,0.1]], "x_ohm": [[0.1,0,0,0],[0,0.1,0,0],[0,0,0.1,0],[0,0,0,0.1]]}}],
      "loads": [{"id": 40, "node": 3, "phases": ["a"], "p_w": 1000}]
    }"#;
    let found = rules(text);
    assert!(found.iter().any(|(_, _, r)| *r == "floating_conductor"), "{found:?}");
}

#[test]
fn asymmetric_needs_zero_sequence_data() {
    let text = r#"{"nodes": [{"id": 1, "u_rated_v": 400}, {"id": 2, "u_rated_v": 400}],
      "sources": [{"id": 3, "node": 1}],
      "lines": [{"id": 4, "from": 1, "to": 2, "sequence": {"r1_ohm": 0.1, "x1_ohm": 0.1}}],
      "loads": [{"id": 5, "node": 2, "phases": ["a"], "p_w": 1000}]}"#;
    let found = rules(text);
    assert_eq!(found, vec![("line".to_string(), Some(4), "missing_zero_sequence")]);
}

#[test]
fn unknown_fields_and_bad_json_are_parse_errors() {
    let e = Grid::from_json(r#"{"nodes": [{"id": 1, "u_rated_v": 400, "voltage": 1}]}"#).unwrap_err();
    assert_eq!(e.kind(), "parse");
    assert!(e.to_string().contains("unknown field `voltage`"), "{e}");
    assert_eq!(Grid::from_json("{").unwrap_err().kind(), "parse");
    assert_eq!(Grid::from_pgm_json("[]").unwrap_err().kind(), "parse");
}

#[test]
fn limits_refuse_before_parsing() {
    let text = format!(
        "{{\"nodes\": [{}]}}",
        (0..50).map(|i| format!("{{\"id\": {i}, \"u_rated_v\": 400}}")).collect::<Vec<_>>().join(",")
    );
    let small = Limits { bytes: 100, ..Limits::default() };
    assert!(matches!(Grid::from_json_with(&text, &small), Err(Error::Limit { what: "bytes", .. })));
    assert!(matches!(Grid::from_pgm_json_with(&text, &small), Err(Error::Limit { what: "bytes", .. })));
    let few = Limits { elements: 10, ..Limits::default() };
    assert!(matches!(Grid::from_json_with(&text, &few), Err(Error::Limit { what: "elements", .. })));
    let pgm = format!(
        r#"{{"version": "1.0", "type": "input", "is_batch": false, "attributes": {{}}, "data": {{"node": [{}]}}}}"#,
        (0..50).map(|i| format!("{{\"id\": {i}, \"u_rated\": 400}}")).collect::<Vec<_>>().join(",")
    );
    assert!(matches!(Grid::from_pgm_json_with(&pgm, &few), Err(Error::Limit { what: "elements", .. })));
}

#[test]
fn input_text_is_escaped_in_messages() {
    let pgm = r#"{"version": "1.0", "type": "input", "is_batch": false, "attributes": {},
      "data": {"evil\u001b[2J\u0007": [{"id": 1}]}}"#;
    let e = Grid::from_pgm_json(pgm).unwrap_err();
    assert_eq!(e.kind(), "unsupported");
    let text = e.to_string();
    assert!(!text.chars().any(char::is_control), "{text:?}");
    assert!(text.contains("\\u{1b}"), "{text}");
}

#[test]
fn unsupported_power_grid_model_features_are_named() {
    let pgm = r#"{"version": "1.0", "type": "input", "is_batch": false, "attributes": {},
      "data": {"node": [{"id": 1, "u_rated": 400}], "three_winding_transformer": [{"id": 2}]}}"#;
    let e = Grid::from_pgm_json(pgm).unwrap_err();
    assert!(e.to_string().contains("three_winding_transformer"), "{e}");
}

/// A NaN resistance and a load at a missing node are refused together, before any
/// solve.
#[test]
fn nan_and_dangling_reference_are_reported_together() {
    use gridflow::model::{Line, Load, Node, SequenceParameters, Source};
    use gridflow::units::{kv, kvar, kw, ohm};
    let model = gridflow::Model {
        nodes: vec![Node::new(1, kv(10.0)), Node::new(2, kv(10.0))],
        sources: vec![Source::new(10, 1)],
        lines: vec![Line::with_sequence(
            20,
            1,
            2,
            SequenceParameters { r1: ohm(f64::NAN), x1: ohm(1.0), ..SequenceParameters::default() },
        )],
        loads: vec![Load::new(30, 99, kw(10.0), kvar(0.0))],
        ..gridflow::Model::default()
    };
    let error = Grid::new(model).unwrap_err();
    let found: Vec<_> = error.problems().iter().map(|p| (p.element.as_str(), p.id, p.rule)).collect();
    assert!(found.contains(&("line", Some(20), "not_finite")), "{error}");
    assert!(found.contains(&("load", Some(30), "unknown_node")), "{error}");
}

#[test]
fn a_grid_without_a_source_is_refused() {
    let found = rules(
        r#"{"nodes": [{"id": 1, "u_rated_v": 400}],
        "loads": [{"id": 40, "node": 1, "p_w": 1000}]}"#,
    );
    assert!(found.iter().any(|(_, _, r)| *r == "no_source"), "{found:?}");
}

#[test]
fn options_without_a_tolerance_or_iterations_are_refused() {
    let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
    for options in [
        Options { tolerance: 0.0, ..Options::default() },
        Options { max_iterations: Some(0), ..Options::default() },
    ] {
        let error = grid.solve(&options).unwrap_err();
        assert_eq!(error.kind(), "invalid", "{error}");
    }
}

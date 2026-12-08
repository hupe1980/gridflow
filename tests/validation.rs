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

#[test]
fn invalid_controls_are_reported_together() {
    let many: Vec<String> = (0..65).map(|k| format!("[{}, 0]", 0.9 + 0.001 * f64::from(k))).collect();
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 400}}],
        "sources": [{{"id": 10, "node": 1}}],
        "loads": [{{"id": 40, "node": 1, "p_w": 1000, "control": {{"mode": "cos_phi", "cos_phi": 0.9}}}}],
        "generators": [
          {{"id": 50, "node": 1, "p_w": 1000, "sn_va": 2000, "control": {{"mode": "q_u", "points": [[1.03, 0], [0.97, 0]]}}}},
          {{"id": 51, "node": 1, "p_w": 1000, "control": {{"mode": "cos_phi_p"}}}},
          {{"id": 52, "node": 1, "p_w": 1000, "control": {{"mode": "cos_phi", "cos_phi": 1.2}}}},
          {{"id": 53, "node": 1, "p_w": 1000, "sn_va": 2000, "control": {{"mode": "p_u", "start_pu": 1.1, "end_pu": 1.05}}}},
          {{"id": 54, "node": 1, "p_w": 1000, "q_var": 100, "sn_va": 2000, "control": {{"mode": "cos_phi_p"}}}},
          {{"id": 55, "node": 1, "p_w": 1000, "sn_va": 2000, "control": {{"mode": "q_u", "points": [{}]}}}},
          {{"id": 56, "node": 1, "p_w": 1000, "sn_va": 2000, "model": "impedance", "control": {{"mode": "p_u", "start_pu": 1.05, "end_pu": 1.1}}}},
          {{"id": 57, "node": 1, "p_w": 1000, "sn_va": 2000, "control": {{"mode": "q_u", "points": [[0.97, 0]]}}}}
        ]}}"#,
        many.join(",")
    );
    let found = rules(&text);
    for (id, rule) in [
        (40, "control_on_load"),
        (50, "bad_points"),
        (51, "missing_rating"),
        (52, "out_of_range"),
        (53, "out_of_range"),
        (54, "q_with_control"),
        (55, "too_many_points"),
        (56, "control_needs_constant_power"),
        (57, "bad_points"),
    ] {
        assert!(
            found.iter().any(|(_, i, r)| *i == Some(id) && *r == rule),
            "missing {id} {rule} in {found:#?}"
        );
    }
}

#[test]
fn a_non_finite_control_point_is_refused_without_panicking() {
    let mut model: gridflow::Model = serde_json::from_str(include_str!("../examples/feeder.json")).unwrap();
    let mut generator =
        gridflow::model::Load::new(50, 3, gridflow::units::kw(5.0), gridflow::units::kvar(0.0));
    generator = generator.controlled(
        gridflow::units::VoltAmperes(5000.0),
        gridflow::model::Control::QU { points: vec![[0.97, 0.0], [f64::NAN, 0.0]] },
    );
    model.generators.push(generator);
    let Err(Error::Invalid(problems)) = Grid::new(model) else { panic!("expected invalid") };
    assert!(problems.iter().any(|p| p.rule == "not_finite" && p.id == Some(50)), "{problems:?}");
}

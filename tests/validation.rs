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
    let sensor = |row: &str| {
        let text = format!(
            r#"{{"version": "1.0", "type": "input", "is_batch": false, "attributes": {{}},
              "data": {{"node": [{{"id": 1, "u_rated": 400}}], {row}}}}}"#
        );
        Grid::from_pgm_json(&text).unwrap_err().to_string()
    };
    let e = sensor(
        r#""sym_power_sensor": [{"id": 5, "measured_object": 1, "measured_terminal_type": 9, "power_sigma": 1, "p_measured": 1, "q_measured": 1}]"#,
    );
    assert!(e.contains("node injections"), "{e}");
    let e = sensor(
        r#""sym_current_sensor": [{"id": 5, "measured_object": 1, "measured_terminal_type": 0, "angle_measurement_type": 0, "i_sigma": 1, "i_measured": 1, "i_angle_sigma": 0.01, "i_angle_measured": 0}]"#,
    );
    assert!(e.contains("current angle"), "{e}");
}

#[test]
fn power_grid_model_sensors_become_measurements() {
    let pgm = r#"{"version": "1.0", "type": "input", "is_batch": false, "attributes": {},
      "data": {"node": [{"id": 1, "u_rated": 400}], "source": [{"id": 2, "node": 1, "u_ref": 1}],
        "sym_load": [{"id": 3, "node": 1, "status": 1, "type": 0, "p_specified": 1000, "q_specified": 0}],
        "sym_voltage_sensor": [{"id": 4, "measured_object": 1, "u_sigma": 3, "u_measured": 400}],
        "asym_power_sensor": [{"id": 5, "measured_object": 3, "measured_terminal_type": 4, "power_sigma": 10,
          "p_measured": [300, 300, 400], "q_measured": [0, 0, 0]}]}}"#;
    let grid = Grid::from_pgm_json(pgm).unwrap();
    let m = &grid.model().measurements;
    assert_eq!(m.len(), 4);
    let gridflow::model::Measurement::Voltage { u, sigma, terminal: None, .. } = m[3] else {
        panic!("{m:?}")
    };
    assert!((u.0 - 400.0 / 3f64.sqrt()).abs() < 1e-9 && (sigma.0 - 3.0 / 3f64.sqrt()).abs() < 1e-12);
    let gridflow::model::Measurement::Power {
        id: 5, terminal: Some(gridflow::Terminal::C), p, sigma_p, ..
    } = m[2]
    else {
        panic!("{m:?}")
    };
    assert!((p.0 - 400.0).abs() < 1e-12 && (sigma_p.0 - 10.0 / 2f64.sqrt()).abs() < 1e-12);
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
        gridflow::model::Control::QU { watt_priority: false, points: vec![[0.97, 0.0], [f64::NAN, 0.0]] },
    );
    model.generators.push(generator);
    let Err(Error::Invalid(problems)) = Grid::new(model) else { panic!("expected invalid") };
    assert!(problems.iter().any(|p| p.rule == "not_finite" && p.id == Some(50)), "{problems:?}");
}

#[test]
fn invalid_measurements_are_reported_together() {
    let text = r#"{
      "nodes": [{"id": 1, "u_rated_v": 400}, {"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}],
      "sources": [{"id": 10, "node": 1}],
      "lines": [{"id": 20, "from": 1, "to": 2, "sequence": {"r1_ohm": 0.1, "x1_ohm": 0.05}}],
      "links": [{"id": 21, "from": 2, "to": 3}],
      "loads": [{"id": 30, "node": 2, "p_w": 1000}],
      "measurements": [
        {"kind": "voltage", "id": 100, "node": 9, "u_v": 230, "sigma_v": 1},
        {"kind": "voltage", "id": 101, "node": 2, "terminal": "n", "u_v": -1, "sigma_v": 0},
        {"kind": "power", "id": 102, "element": 20, "p_w": 1, "sigma_w": 1},
        {"kind": "power", "id": 103, "element": 30, "side": "from", "p_w": 1, "sigma_w": 1},
        {"kind": "power", "id": 104, "element": 21, "side": "from", "p_w": 1, "sigma_w": 1},
        {"kind": "current", "id": 105, "element": 10, "i_a": 1, "sigma_a": 1},
        {"kind": "power", "id": 106, "element": 99, "p_w": 1, "sigma_w": 1},
        {"kind": "current", "id": 107, "element": 20, "side": "from", "terminal": "n", "i_a": 1, "sigma_a": -1},
        {"kind": "voltage", "id": 108, "node": 2, "terminal": "a", "u_v": 230, "sigma_v": 1},
        {"kind": "voltage", "id": 108, "node": 2, "terminal": "b", "u_v": 230, "sigma_v": 1},
        {"kind": "voltage", "id": 108, "node": 2, "terminal": "a", "u_v": 230, "sigma_v": 1},
        {"kind": "voltage", "id": 30, "node": 2, "u_v": 230, "sigma_v": 1}
      ]
    }"#;
    let found = rules(text);
    for expected in [
        ("measurement", Some(100), "unknown_node"),
        ("measurement", Some(101), "unknown_terminal"),
        ("measurement", Some(101), "negative"),
        ("measurement", Some(101), "not_positive"),
        ("measurement", Some(102), "missing_side"),
        ("measurement", Some(103), "unused"),
        ("measurement", Some(104), "not_measurable"),
        ("measurement", Some(105), "not_measurable"),
        ("measurement", Some(106), "unknown_element"),
        ("measurement", Some(107), "unknown_terminal"),
        ("measurement", Some(107), "not_positive"),
        ("measurement", Some(108), "duplicate_id"),
        ("measurement", Some(30), "duplicate_id"),
    ] {
        let expected = (expected.0.to_string(), expected.1, expected.2);
        assert!(found.contains(&expected), "missing {expected:?} in {found:?}");
    }
    // A phase-resolved sensor shares its id over its phases.
    assert_eq!(found.iter().filter(|p| p.1 == Some(108)).count(), 1, "{found:?}");
}

#[test]
fn a_non_finite_measurement_is_refused() {
    let mut model: gridflow::model::Model =
        serde_json::from_str(include_str!("../examples/measured.json")).unwrap();
    model.measurements.push(gridflow::model::Measurement::voltage(
        60,
        3,
        gridflow::units::v(f64::NAN),
        gridflow::units::v(1.0),
    ));
    match Grid::new(model) {
        Err(Error::Invalid(problems)) => {
            assert!(problems.iter().any(|p| p.id == Some(60) && p.rule == "not_finite"), "{problems:?}");
        }
        other => panic!("expected invalid, got {other:?}"),
    }
}

#[test]
fn measurements_count_toward_the_element_limit() {
    let text = include_str!("../examples/measured.json");
    // Seven elements and four measurements: eleven in all.
    let ten = Limits { elements: 10, ..Limits::default() };
    assert!(matches!(Grid::from_json_with(text, &ten), Err(Error::Limit { what: "elements", .. })));
    let eleven = Limits { elements: 11, ..Limits::default() };
    assert!(Grid::from_json_with(text, &eleven).is_ok());
}

#[test]
fn invalid_regulators_are_refused_with_field_and_rule() {
    let text = r#"{
      "nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}, {"id": 3, "u_rated_v": 400}],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [
        {"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5,
         "tap": {"side": "to", "pos": 0, "min": -2, "max": 2, "size_v": 10}},
        {"id": 21, "from": 1, "to": 3, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5},
        {"id": 22, "from": 2, "to": 3, "u1_v": 400, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "yn", "winding_to": "yn", "clock": 0,
         "tap": {"side": "to", "pos": 0, "min": -1000000, "max": 1000000, "size_v": 0.0001}}
      ],
      "regulators": [
        {"id": 40, "transformer": 20, "u_set_v": -1, "u_band_v": 0},
        {"id": 41, "transformer": 20, "u_set_v": 400, "u_band_v": 10, "r_ohm": -1},
        {"id": 42, "transformer": 99, "u_set_v": 400, "u_band_v": 10},
        {"id": 43, "transformer": 21, "u_set_v": 400, "u_band_v": 10},
        {"id": 44, "transformer": 22, "u_set_v": 400, "u_band_v": 10}
      ]
    }"#;
    let found = rules(text);
    for expected in [
        ("regulator", Some(40), "not_positive"),
        ("regulator", Some(41), "negative"),
        ("regulator", Some(41), "already_regulated"),
        ("regulator", Some(42), "unknown_transformer"),
        ("regulator", Some(43), "no_tap"),
        ("regulator", Some(44), "too_many_taps"),
    ] {
        assert!(
            found.iter().any(|(e, id, rule)| e == expected.0 && *id == expected.1 && *rule == expected.2),
            "missing {expected:?} in {found:?}"
        );
    }
    let band = found.iter().filter(|(_, id, rule)| *id == Some(40) && *rule == "not_positive").count();
    assert_eq!(band, 2, "set point and band: {found:?}");
}

#[test]
fn regulators_count_toward_the_element_limit() {
    let text = r#"{"nodes": [{"id": 1, "u_rated_v": 400}], "sources": [{"id": 2, "node": 1}],
      "regulators": [{"id": 3, "transformer": 9, "u_set_v": 400, "u_band_v": 10}]}"#;
    let limits = Limits { elements: 2, ..Limits::default() };
    assert_eq!(Grid::from_json_with(text, &limits).unwrap_err().kind(), "limit");
}

#[test]
fn a_non_finite_regulator_set_point_is_refused() {
    use gridflow::model::{Model, Regulator};
    use gridflow::units::v;
    let text = r#"{"nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
        "winding_from": "d", "winding_to": "yn", "clock": 5,
        "tap": {"side": "to", "pos": 0, "min": -2, "max": 2, "size_v": 10}}]}"#;
    let mut model: Model = serde_json::from_str(text).unwrap();
    model.regulators.push(Regulator::new(40, 20, v(f64::NAN), v(f64::INFINITY)));
    let problems = Grid::new(model).unwrap_err();
    let rules: Vec<_> = problems.problems().iter().map(|p| (p.id, p.field, p.rule)).collect();
    assert!(rules.contains(&(Some(40), Some("u_set_v"), "not_finite")), "{rules:?}");
    assert!(rules.contains(&(Some(40), Some("u_band_v"), "not_finite")), "{rules:?}");
}

#[test]
fn power_grid_model_regulator_updates_are_refused() {
    let input = std::fs::read_to_string("tests/data/oracle/taps_single.input.json").unwrap();
    let grid = Grid::from_pgm_json(&input).unwrap();
    assert_eq!(grid.model().regulators.len(), 1);
    let update = r#"{"version": "1.0", "type": "update", "is_batch": true, "attributes": {},
      "data": [{"transformer_tap_regulator": [{"id": 1, "u_set": 400}]}]}"#;
    let e = grid.batch_from_pgm_json(update).unwrap_err();
    assert_eq!(e.kind(), "unsupported");
    assert!(e.to_string().contains("transformer_tap_regulator"), "{e}");
}

#[test]
fn vector_groups_no_transformer_can_have_are_refused() {
    let found = |from: &str, to: &str, clock: i32| {
        let text = format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {{"id": 2, "u_rated_v": 400}}],
              "sources": [{{"id": 10, "node": 1}}],
              "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 100000,
                "uk": 0.04, "winding_from": "{from}", "winding_to": "{to}", "clock": {clock}}}],
              "loads": [{{"id": 40, "node": 2, "p_w": 1000}}]}}"#
        );
        match Grid::from_json(&text) {
            Err(Error::Invalid(p)) => {
                assert!(p.iter().all(|p| p.id == Some(20)), "{p:?}");
                p.iter().map(|p| p.rule).collect::<Vec<_>>()
            }
            Err(e) => panic!("{e}"),
            Ok(g) => g.solve(&Options::default()).map(|_| Vec::new()).unwrap(),
        }
    };
    for (from, to, clock) in [("y", "zn", 6), ("d", "zn", 5), ("zn", "d", 1), ("z", "yn", 0)] {
        assert_eq!(found(from, to, clock), ["clock_parity"], "{from}{to}{clock}");
    }
    assert_eq!(found("z", "zn", 0), ["two_zigzags"]);
    for (from, to, clock) in
        [("y", "zn", 5), ("yn", "zn", -1), ("d", "zn", 0), ("zn", "d", 6), ("zn", "y", 11)]
    {
        assert!(found(from, to, clock).is_empty(), "{from}{to}{clock}");
    }
}

#[test]
fn short_circuit_data_is_checked() {
    let found = |unit: &str| {
        let text = format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}}],
              "sources": [{{"id": 10, "node": 1}}],
              "generators": [{{"id": 30, "node": 1, "p_w": 1000, {unit}}}]}}"#
        );
        match Grid::from_json(&text) {
            Err(Error::Invalid(p)) => {
                assert!(p.iter().all(|p| p.id == Some(30) && !p.fix.is_empty()), "{p:?}");
                p.iter().map(|p| (p.field.unwrap_or(""), p.rule)).collect::<Vec<_>>()
            }
            Err(e) => panic!("{e}"),
            Ok(_) => Vec::new(),
        }
    };
    let converter = r#""short_circuit": {"type": "converter", "k": 1.2}"#;
    let synchronous = r#""short_circuit": {"type": "synchronous", "xdss_pu": 0.15, "cos_phi": 0.8}"#;
    let asynchronous = r#""short_circuit": {"type": "asynchronous", "lrc_pu": 5, "rx": 0.42}"#;
    for valid in [converter, synchronous, asynchronous] {
        assert_eq!(found(&format!(r#""sn_va": 5000, {valid}"#)), [], "{valid}");
        assert_eq!(found(valid), [("sn_va", "missing")], "{valid}");
    }
    // A converter may sit on one phase, a machine may not.
    let single = r#""sn_va": 5000, "phases": ["a"]"#;
    assert_eq!(found(&format!("{single}, {converter}")), []);
    for machine in [synchronous, asynchronous] {
        assert!(found(&format!("{single}, {machine}")).iter().any(|p| p.1 == "bad_phases"), "{machine}");
    }
    for bad in [
        r#"{"type": "converter", "k": -1}"#,
        r#"{"type": "synchronous", "xdss_pu": 0, "cos_phi": 0.8}"#,
        r#"{"type": "synchronous", "xdss_pu": 0.15, "cos_phi": 1.2}"#,
        r#"{"type": "synchronous", "xdss_pu": 0.15, "cos_phi": 0.8, "u_rated_v": -400}"#,
        r#"{"type": "asynchronous", "lrc_pu": 0, "rx": 0.42}"#,
        r#"{"type": "asynchronous", "lrc_pu": 5, "rx": -0.1}"#,
    ] {
        let text = format!(r#""sn_va": 5000, "short_circuit": {bad}"#);
        assert_eq!(found(&text), [("short_circuit", "out_of_range")], "{bad}");
    }
}

#[test]
fn delays_storage_and_thermal_data_are_checked() {
    /// The problems of a small substation with these fields on regulator, generator, load and
    /// transformer, as (id, field, rule).
    fn found(
        regulator: &str,
        generator: &str,
        load: &str,
        transformer: &str,
    ) -> Vec<(i64, &'static str, &'static str)> {
        let text = format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {{"id": 2, "u_rated_v": 400}}],
              "sources": [{{"id": 10, "node": 1}}],
              "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400,
                "sn_va": 400000, "uk": 0.04, "winding_from": "d", "winding_to": "yn", "clock": 5,
                "tap": {{"side": "from", "pos": 0, "min": -4, "max": 4, "size_v": 300}} {transformer}}}],
              "regulators": [{{"id": 80, "transformer": 20, "u_set_v": 400, "u_band_v": 8 {regulator}}}],
              "loads": [{{"id": 40, "node": 2, "p_w": 1000 {load}}}],
              "generators": [{{"id": 50, "node": 2, "p_w": 1000 {generator}}}]}}"#
        );
        match Grid::from_json(&text) {
            Err(Error::Invalid(p)) => {
                assert!(p.iter().all(|p| !p.fix.is_empty()), "{p:?}");
                p.iter().map(|p| (p.id.unwrap(), p.field.unwrap_or(""), p.rule)).collect()
            }
            Err(e) => panic!("{e}"),
            Ok(_) => Vec::new(),
        }
    }
    let losses = r#", "pk_w": 4600, "i0": 0.003, "p0_w": 600"#;
    let storage = r#", "storage": {"energy_wh": 10000}"#;
    assert_eq!(
        found(r#", "delay_s": 1, "step_delay_s": 1"#, storage, "", &format!(r#"{losses}, "thermal": {{}}"#)),
        []
    );
    // Every problem of every element at once.
    let mut all = found(
        r#", "delay_s": 0, "step_delay_s": -2"#,
        r#", "model": "current", "storage": {"energy_wh": 0, "soc": 0.95, "soc_min": 0.2, "soc_max": 0.9,
            "efficiency_charge": 0, "efficiency_discharge": 1.1, "charge_max_w": -1, "discharge_max_w": -1}"#,
        storage,
        r#", "thermal": {"top_oil_rise_k": 0, "winding_minutes": 0.5, "k11": 0, "k21": 0.5, "oil_exponent": 9}"#,
    );
    all.sort_unstable();
    let mut expected = vec![
        (20, "thermal", "missing"),
        (40, "storage", "storage_on_load"),
        (50, "storage", "storage_needs_constant_power"),
        (80, "delay_s", "out_of_range"),
        (80, "step_delay_s", "out_of_range"),
    ];
    expected.extend([(20, "thermal", "out_of_range"); 5]);
    expected.extend([(50, "storage", "out_of_range"); 6]);
    expected.sort_unstable();
    assert_eq!(all, expected);
    for bad in [r#"{"energy_wh": 1, "soc_min": 0.5, "soc_max": 0.5}"#, r#"{"energy_wh": 1, "soc_max": 1.1}"#]
    {
        assert_eq!(found("", &format!(r#", "storage": {bad}"#), "", ""), [(50, "storage", "out_of_range")]);
    }
    assert_eq!(found("", "", "", r#", "thermal": {"loss_ratio": 6}"#), []);
}

/// Phase shifts and tap angles.
#[test]
fn phase_shifts_and_tap_angles_are_checked() {
    let text = r#"{
      "nodes": [{"id": 1, "u_rated_v": 10000}, {"id": 2, "u_rated_v": 400}],
      "sources": [{"id": 10, "node": 1}],
      "transformers": [
        {"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5, "shift_deg": 200},
        {"id": 21, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5,
         "tap": {"side": "to", "pos": 2, "min": -2, "max": 2, "size_v": 250, "angle_deg": 150}},
        {"id": 22, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5,
         "tap": {"side": "to", "pos": 2, "min": -2, "max": 2, "size_v": 10, "angle_deg": -181}},
        {"id": 23, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 4e5, "uk": 0.04,
         "winding_from": "d", "winding_to": "yn", "clock": 5, "shift_deg": -180,
         "tap": {"side": "to", "pos": 2, "min": -2, "max": 2, "size_v": 10, "angle_deg": 90}}
      ],
      "regulators": [{"id": 40, "transformer": 23, "u_set_v": 400, "u_band_v": 10}]
    }"#;
    let Err(Error::Invalid(problems)) = Grid::from_json(text) else { panic!("expected invalid") };
    let found: Vec<_> = problems.iter().map(|p| (p.id.unwrap(), p.field.unwrap(), p.rule)).collect();
    assert_eq!(
        found,
        [
            (20, "shift_deg", "out_of_range"),
            (21, "tap", "out_of_range"),
            (22, "tap", "out_of_range"),
            (40, "transformer", "tap_angle"),
        ]
    );
}

/// A line within one voltage class (IEC 60038: 220 and 225 kV) is continuous in volts: with
/// nothing drawn both ends are at the source's voltage in volts. Further apart than 10 % a
/// transformer is missing.
#[test]
fn a_line_within_one_voltage_class_is_continuous_in_volts() {
    let grid = |u2: u32| {
        format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 220000}}, {{"id": 2, "u_rated_v": {u2}}}],
              "sources": [{{"id": 3, "node": 1, "u_ref_pu": 1.02}}],
              "lines": [{{"id": 4, "from": 1, "to": 2, "sequence": {{"r1_ohm": 1, "x1_ohm": 8}}}}]}}"#
        )
    };
    let g = Grid::from_json(&grid(225_000)).unwrap();
    let sol = g.solve(&Options::default()).unwrap();
    let volts = |n: i64| {
        let row = sol.nodes().node.iter().position(|&m| m == n).unwrap();
        sol.nodes().voltage[row].norm_sqr().sqrt()
    };
    assert!((volts(2) / volts(1) - 1.0).abs() < 1e-9, "{} V against {} V", volts(2), volts(1));
    assert_eq!(rules(&grid(250_000)), vec![("line".to_owned(), Some(4), "voltage_mismatch")]);
}

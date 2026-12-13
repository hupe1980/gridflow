//! pandapower networks from the text of their files: the stored networks written as
//! `pandapower.to_json` writes them give pandapower's voltages, and what cannot be read or
//! represented is refused by name.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::model::Source;
use gridflow::pandapower::{Options as ImportOptions, Purpose, WindingSide, element_id};
use gridflow::{Batch, Error, Grid, Limits, Options, SourceProfile, Symmetry, Terminal};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::path::Path;

fn stored(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pandapower").join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The text of a network file: each table is an object whose content is JSON in a
/// string.
fn file(tables: &Value) -> String {
    let mut object =
        json!({"name": "", "f_hz": 50.0, "sn_mva": 1.0, "version": "3.1.2", "format_version": "3.1.0"});
    for (name, table) in tables.as_object().unwrap() {
        if name != "options" {
            object[name] = json!({
                "_module": "pandas.core.frame",
                "_class": "DataFrame",
                "_object": table.to_string(),
                "orient": "split",
            });
        }
    }
    json!({"_module": "pandapower.auxiliary", "_class": "pandapowerNet", "_object": object}).to_string()
}

fn column(table: &Value, name: &str) -> Vec<f64> {
    let k = table["columns"].as_array().unwrap().iter().position(|c| c == name).unwrap();
    table["data"].as_array().unwrap().iter().map(|row| row[k].as_f64().unwrap_or(f64::NAN)).collect()
}

/// pandapower's external grids hold their voltage whatever they deliver; a source has an
/// impedance, so its voltage is raised by what is lost there, until none is.
fn held(grid: &Grid) -> gridflow::Solution {
    let options = Options { symmetry: Symmetry::Symmetric, tolerance: 1e-10, ..Options::default() };
    let mut solution = grid.solve(&options).unwrap();
    let want = |s: &Source| Complex64::from_polar(s.u_ref_pu, s.angle_rad);
    let sources: Vec<&Source> = grid.model().sources.iter().filter(|s| s.status).collect();
    let mut emf: Vec<Complex64> = sources.iter().map(|s| want(s)).collect();
    for _ in 0..4 {
        let mut batch = Batch::new(1);
        for (s, e) in sources.iter().zip(&mut emf) {
            let rated = grid.model().nodes.iter().find(|n| n.id == s.node).unwrap().u_rated.0;
            *e += want(s) - solution.voltage(s.node, Terminal::A).unwrap() / (rated / 3f64.sqrt());
            batch = batch.source(SourceProfile::new(s.id).u_ref_pu(vec![e.norm()]).angle_rad(vec![e.arg()]));
        }
        solution = grid.solve_batch(batch, &options).unwrap().solution(0).unwrap();
    }
    solution
}

#[test]
fn stored_networks_give_pandapowers_voltages() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/pandapower");
    let mut read = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "json") {
            continue;
        }
        let name = path.file_name().unwrap().to_str().unwrap();
        let net = stored(name);
        let given = &net["options"];
        let losses = match given["trafo3w_losses"].as_str() {
            None | Some("hv") => WindingSide::Hv,
            Some("mv") => WindingSide::Mv,
            Some("lv") => WindingSide::Lv,
            Some(other) => panic!("{name}: losses at {other}"),
        };
        let constant_power = given["voltage_depend_loads"] == json!(false);
        let options = ImportOptions {
            enforce_q_lims: given["enforce_q_lims"] == json!(true),
            purpose: Purpose::PowerFlow { constant_power, losses },
            ..ImportOptions::default()
        };
        let grid = Grid::from_pandapower_json_with(&file(&net), &options, &Limits::default())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let solution = held(&grid);
        let result = &net["res_bus"];
        let mut worst = 0.0_f64;
        for (bus, want) in result["index"].as_array().unwrap().iter().zip(column(result, "vm_pu")) {
            let bus = element_id("bus", bus.as_i64().unwrap()).unwrap();
            match solution.u_pu(bus, Terminal::A) {
                Some(got) if want.is_finite() => worst = worst.max((got - want).abs()),
                Some(got) => assert!(!want.is_finite() && got == 0.0, "{name}: bus {bus} is {got}"),
                None => assert!(want.is_nan(), "{name}: bus {bus} is missing"),
            }
        }
        assert!(worst < 1e-8, "{name}: {worst}");
        read += 1;
    }
    assert!(read >= 10);
}

fn frame(columns: &[&str], rows: &Value) -> Value {
    let index: Vec<usize> = (0..rows.as_array().unwrap().len()).collect();
    json!({"columns": columns, "index": index, "data": rows})
}

/// Two buses, a line and a load.
fn small() -> Value {
    json!({
        "bus": frame(&["vn_kv", "in_service"], &json!([[0.4, true], [0.4, true]])),
        "ext_grid": frame(&["bus", "vm_pu", "va_degree", "in_service"], &json!([[0, 1.0, 0.0, true]])),
        "line": frame(
            &["from_bus", "to_bus", "length_km", "r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km", "in_service"],
            &json!([[0, 1, 0.1, 0.2, 0.08, 260.0, true]]),
        ),
        "load": frame(&["bus", "p_mw", "q_mvar", "in_service"], &json!([[1, 0.02, 0.004, true]])),
    })
}

#[test]
fn a_file_solves_without_options() {
    let grid = Grid::from_pandapower_json(&file(&small())).unwrap();
    let u = grid.solve(&Options::default()).unwrap().u_pu(1, Terminal::A).unwrap();
    assert!((0.996..0.998).contains(&u), "{u}");
}

#[test]
fn every_refusal_comes_at_once_by_table_and_row() {
    let mut net = small();
    net["load"]["data"] = json!([[7, 0.02, 0.004, true], [1, "much", 0.004, true]]);
    net["load"]["index"] = json!([3, 5]);
    net["svc"] = frame(&["bus", "in_service"], &json!([[1, true]]));
    let Err(Error::Import { format, problems }) = Grid::from_pandapower_json(&file(&net)) else {
        panic!("not refused as an import")
    };
    assert_eq!(format, "pandapower");
    let found: Vec<_> = problems.iter().map(|p| (p.table, p.index, p.rule)).collect();
    assert!(found.contains(&("load", Some(5), "not_a_number")), "{problems:?}");
    assert!(found.contains(&("svc", Some(0), "unsupported_element")), "{problems:?}");
    assert!(problems.iter().all(|p| !p.fix.is_empty()));
}

#[test]
fn columns_of_the_user_do_not_matter() {
    // Names the conversion reads, in tables where it does not read them.
    let want = Grid::from_pandapower_json(&file(&small())).unwrap();
    let mut net = small();
    for (table, column) in [("bus", "step"), ("load", "element"), ("line", "slack")] {
        net[table]["columns"].as_array_mut().unwrap().push(json!(column));
        for row in net[table]["data"].as_array_mut().unwrap() {
            row.as_array_mut().unwrap().push(json!("first"));
        }
    }
    assert_eq!(Grid::from_pandapower_json(&file(&net)).unwrap().model(), want.model());
}

#[test]
fn python_writes_nan_into_its_json() {
    let want = Grid::from_pandapower_json(&file(&small())).unwrap();
    let text = file(&small());
    let text = text.replacen(
        "\"_object\":{",
        "\"_object\":{\"note\":[NaN, -Infinity,Infinity],\"NaN \\\" NaN\":\"a \\\\\",",
        1,
    );
    assert!(text.contains("[NaN, -Infinity,Infinity]"));
    assert_eq!(Grid::from_pandapower_json(&text).unwrap().model(), want.model());
    assert!(Grid::from_pandapower_json(&text.replacen("[NaN", "[Nan", 1)).is_err());
}

#[test]
fn a_controller_with_nan_is_read_and_a_damaged_one_refused() {
    let with = |attributes: &str| {
        let mut net = small();
        net["controller"] = frame(
            &["object", "in_service"],
            &json!([[{
                "_module": "pandapower.control.controller.trafo.DiscreteTapControl",
                "_class": "DiscreteTapControl",
                "_object": attributes,
            }, true]]),
        );
        let options = ImportOptions { tap_control: true, ..ImportOptions::default() };
        Grid::from_pandapower_json_with(&file(&net), &options, &Limits::default())
    };
    // Its transformer does not exist, so it does nothing.
    let read = with(r#"{"element": "trafo", "element_index": [0], "side": "lv", "tol": NaN}"#);
    assert_eq!(read.unwrap().model().regulators.len(), 0);
    let error = with(r#"{"element": "trafo""#).unwrap_err();
    assert!(matches!(error, Error::Parse { .. }) && error.to_string().contains("controller 0"), "{error}");
}

#[test]
fn other_texts_are_refused_with_what_was_expected() {
    for text in ["", "[]", "{}", "gAAAAABk==", "{\"_class\": \"pandapowerNet\"}", "{\"nodes\": []}"] {
        let error = Grid::from_pandapower_json(text).unwrap_err();
        assert!(matches!(error, Error::Parse { .. }), "{text}: {error:?}");
        assert!(error.to_string().contains("to_json"), "{text}: {error}");
    }
    let limits = Limits { bytes: 100, ..Limits::default() };
    let error =
        Grid::from_pandapower_json_with(&file(&small()), &ImportOptions::default(), &limits).unwrap_err();
    assert!(matches!(error, Error::Limit { what: "bytes", .. }), "{error:?}");
    let limits = Limits { elements: 3, ..Limits::default() };
    let error =
        Grid::from_pandapower_json_with(&file(&small()), &ImportOptions::default(), &limits).unwrap_err();
    assert!(matches!(error, Error::Limit { what: "elements", .. }), "{error:?}");
}

#[test]
fn damaged_files_never_panic() {
    let whole = file(&small());
    for end in 0..whole.len() {
        if whole.is_char_boundary(end) {
            assert!(Grid::from_pandapower_json(&whole[..end]).is_err(), "cut at {end}");
        }
    }
    // Each value of each table replaced by others of every type.
    for table in ["bus", "ext_grid", "line", "load"] {
        let net = small();
        let width = net[table]["columns"].as_array().unwrap().len();
        for k in 0..width {
            for odd in
                [json!(null), json!(-1), json!(1e300), json!("x"), json!([1]), json!({"a": 1}), json!(0.5)]
            {
                let mut net = net.clone();
                net[table]["data"][0][k] = odd;
                let _ = Grid::from_pandapower_json(&file(&net)).map(|g| g.solve(&Options::default()));
            }
        }
        for key in ["columns", "index", "data"] {
            for odd in [json!(null), json!([]), json!(3), json!([[[]]]), json!(["a", "a"])] {
                let mut net = net.clone();
                net[table][key] = odd;
                let _ = Grid::from_pandapower_json(&file(&net)).map(|g| g.solve(&Options::default()));
            }
        }
    }
}

#[test]
fn text_of_a_file_reaches_messages_escaped() {
    let mut net = small();
    net["switch"] = frame(&["bus", "element", "et", "closed"], &json!([[0, 1, "\u{1b}[2J", true]]));
    let error = Grid::from_pandapower_json(&file(&net)).unwrap_err().to_string();
    assert!(!error.contains('\u{1b}'), "{error:?}");
}

#[test]
fn a_shunt_takes_its_powers_from_the_characteristic_table() {
    let columns = ["bus", "p_mw", "q_mvar", "vn_kv", "step", "in_service", "step_dependency_table"];
    let columns = [&columns[..], &["id_characteristic_table"]].concat();
    let shunt = |step: i64| frame(&columns, &json!([[1, 9.0, 9.0, 0.4, step, true, true, 4]]));
    let mut net = small();
    net["shunt_characteristic_table"] = frame(
        &["id_characteristic", "step", "q_mvar", "p_mw"],
        &json!([[4, 1, -0.01, 0.0], [4, 2, -0.015, 0.001], [5, 2, 7.0, 7.0]]),
    );
    net["shunt"] = shunt(2);
    let by_table = Grid::from_pandapower_json(&file(&net)).unwrap();
    net["shunt"] = frame(
        &["bus", "p_mw", "q_mvar", "vn_kv", "step", "in_service"],
        &json!([[1, 0.001, -0.015, 0.4, 1, true]]),
    );
    let by_value = Grid::from_pandapower_json(&file(&net)).unwrap();
    assert_eq!(by_table.model().shunts, by_value.model().shunts);
    net["shunt"] = shunt(3);
    let Err(Error::Import { problems, .. }) = Grid::from_pandapower_json(&file(&net)) else {
        panic!("a missing step is not refused")
    };
    assert_eq!(problems[0].rule, "step_table");
}

/// A 20/0.4 kV transformer in front of `small`.
fn with_transformer(vector_group: Option<&str>, vk0: f64, ext_grid: Value) -> Value {
    let mut net = small();
    net["bus"] = frame(&["vn_kv", "in_service"], &json!([[0.4, true], [0.4, true], [20.0, true]]));
    net["ext_grid"] = ext_grid;
    let columns = [
        "hv_bus",
        "lv_bus",
        "sn_mva",
        "vn_hv_kv",
        "vn_lv_kv",
        "vk_percent",
        "vkr_percent",
        "pfe_kw",
        "i0_percent",
        "shift_degree",
        "vector_group",
        "vk0_percent",
        "vkr0_percent",
        "in_service",
    ];
    let row = json!([[2, 0, 0.4, 20.0, 0.4, 6.0, 1.2, 0.6, 0.3, 150.0, vector_group, vk0, 1.2, true]]);
    net["trafo"] = frame(&columns, &row);
    net
}

#[test]
fn what_a_network_leaves_open_is_listed() {
    let open =
        frame(&["bus", "vm_pu", "va_degree", "x0x_max", "in_service"], &json!([[2, 1.0, 0.0, 1.5, true]]));
    let grid = Grid::from_pandapower_json(&file(&with_transformer(None, 5.0, open))).unwrap();
    let found: Vec<_> =
        grid.assumptions().iter().map(|a| (a.table, a.index, a.field, a.rule, a.value.as_str())).collect();
    assert_eq!(
        found,
        [
            ("trafo", Some(0), Some("vector_group"), "vector_group", "Dyn5"),
            ("trafo", Some(0), Some("vk0_percent"), "zero_sequence", "6"),
            ("ext_grid", Some(0), Some("s_sc_max_mva"), "short_circuit_power", "10 GVA"),
            ("ext_grid", Some(0), Some("r0x0_max"), "zero_sequence", "0.1"),
        ]
    );
    assert_eq!(grid.model().sources[0].z01_ratio, 1.5);
    // A four-wire build keeps them, its own after.
    let four = grid.four_wire(&gridflow::FourWire::new(None)).unwrap();
    assert_eq!(four.assumptions()[..grid.assumptions().len()], *grid.assumptions());

    // Everything given: nothing assumed, the zero sequence of the source read.
    let given = frame(
        &["bus", "vm_pu", "va_degree", "s_sc_max_mva", "rx_max", "x0x_max", "r0x0_max", "in_service"],
        &json!([[2, 1.0, 0.0, 500.0, 0.1, 2.0, 0.1, true]]),
    );
    let grid = Grid::from_pandapower_json(&file(&with_transformer(Some("Dyn5"), 6.0, given))).unwrap();
    assert_eq!(grid.assumptions(), []);
    assert!((grid.model().sources[0].z01_ratio - 2.0).abs() < 1e-15);
    // Assumptions belong to the import: a grid of its model has none.
    assert_eq!(Grid::new(grid.model().clone()).unwrap().assumptions(), []);
}

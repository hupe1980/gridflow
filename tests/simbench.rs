//! SimBench tables: a small grid written by hand in the format's columns and units equals the
//! same grid as a model, and what cannot be read is refused by table and name.

use gridflow::model::{Control, Side};
use gridflow::simbench::Network;
use gridflow::{Error, Grid, Limits, Options, Terminal, pandapower};

/// One feeder at 20 kV and one at 0.4 kV behind a transformer, a closed coupler to an
/// auxiliary node, an open one, a plant at a voltage and a battery.
const TABLES: &[(&str, &str)] = &[
    (
        "Node",
        "id;type;vmSetp;vaSetp;vmR;vmMin;vmMax;substation;coordID;subnet;voltLvl\n\
         MV Busbar;busbar;1.02;NULL;20;0.9;1.1;S1;c1;MV1;5\n\
         MV Aux;auxiliary;NULL;NULL;20;NULL;NULL;S1;c1;MV1;5\n\
         MV End;busbar;1.01;0.0;20;0.9;1.1;S2;c2;MV1;5\n\
         LV Busbar;busbar;NULL;NULL;0.4;0.9;1.1;S2;c2;LV1;7\n\
         LV End;node;NULL;NULL;0.4;0.9;1.1;NULL;c3;LV1;7\n\
         LV Spare;node;NULL;NULL;0.4;0.9;1.1;NULL;c4;LV1;7\n",
    ),
    (
        "Line",
        "id;nodeA;nodeB;type;length;loadingMax;subnet;voltLvl\n\
         MV Line;MV Aux;MV End;Cable MV;2.5;100;MV1;5\n\
         LV Line;LV Busbar;LV End;Cable LV;0.1;100;LV1;7\n",
    ),
    (
        "LineType",
        "id;r;x;b;iMax;type\nCable LV;0.2067;0.0804248;260.752;270;cable\nCable MV;0.161;0.117;85.77;361;cable\n",
    ),
    (
        "Transformer",
        "id;nodeHV;nodeLV;type;tappos;autoTap;autoTapSide;loadingMax;substation;subnet;voltLvl\n\
         Trafo;MV End;LV Busbar;0.4 MVA;-1;0;NULL;100;S2;LV1;6\n",
    ),
    (
        "TransformerType",
        "id;sR;vmHV;vmLV;va0;vmImp;pCu;pFe;iNoLoad;tapable;tapside;dVm;dVa;tapNeutr;tapMin;tapMax\n\
         0.4 MVA;0.4;20;0.4;150;6;4.8;1.2;0.3;1;HV;2.5;0;0;-2;2\n",
    ),
    (
        "Switch",
        "id;nodeA;nodeB;type;cond;substation;subnet;voltLvl\n\
         Closed;MV Busbar;MV Aux;CB;1;S1;MV1;5\n\
         Open;LV End;LV Spare;LBS;0;NULL;LV1;7\n",
    ),
    ("ExternalNet", "id;node;calc_type;dspf;pExtNet;qExtNet\nSupply;MV Busbar;vavm;1;NULL;NULL\n"),
    (
        "PowerPlant",
        "id;node;type;profile;calc_type;dspf;pPP;qPP;sR;pMin;pMax;qMin;qMax;subnet;voltLvl\n\
         Plant;MV End;gas;pp_1;pvm;0;0.5;NULL;0.6;0;0.5;-0.3;0.3;MV1;5\n",
    ),
    (
        "RES",
        "id;node;type;profile;calc_type;pRES;qRES;sR;subnet;voltLvl\nRoof;LV End;PV;PV1;pq;0.01;0;0.01;LV1;7\n",
    ),
    ("Load", "id;node;profile;pLoad;qLoad;sR;subnet;voltLvl\r\nHouses;LV End;H0-A;0.05;0.01;0.06;LV1;7\r\n"),
    (
        "Storage",
        "id;node;type;profile;pStor;qStor;chargeLevel;sR;eStore;etaStore;sdStore;pMin;pMax;qMin;qMax\n\
         Battery;LV End;Storage;S;0.004;0;0.25;0.005;0.01;0.95;0.13;-0.005;0.005;0;0\n",
    ),
    ("LoadProfile", "not read"),
];

/// The tables with one text replaced in one of them.
fn changed(table: &str, from: &str, to: &str) -> Vec<(&'static str, String)> {
    let mut hit = false;
    let tables = TABLES.iter().map(|&(name, text)| {
        hit |= name == table && text.contains(from);
        (name, if name == table { text.replacen(from, to, 1) } else { text.to_owned() })
    });
    let tables = tables.collect();
    assert!(hit, "{from:?} is not in {table}");
    tables
}

fn read(tables: &[(&'static str, String)]) -> Result<Grid, Error> {
    Grid::from_simbench_csv(tables.iter().map(|(n, t)| (*n, t.as_str())))
}

fn problems(tables: &[(&'static str, String)]) -> Vec<(&'static str, Option<i64>, &'static str, String)> {
    match read(tables) {
        Err(Error::Import { format: "SimBench", problems }) => {
            problems.into_iter().map(|p| (p.table, p.index, p.rule, p.message)).collect()
        }
        other => panic!("not refused as an import: {other:?}"),
    }
}

#[test]
fn units_references_and_signs() {
    let net = Network::from_csv(TABLES.iter().copied(), &Limits::default()).unwrap();
    let imported = net.to_model(&pandapower::Options::default()).unwrap();
    let grid = Grid::from_import(imported.clone(), &Limits::default()).unwrap();
    let m = imported.model;
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} is not {b}");
    assert_eq!(grid.id("Node", "LV End"), Some(4));
    assert_eq!(grid.id("Node", "Trafo"), None);
    assert_eq!(grid.names().len(), 16);
    assert_eq!(grid.name(4), Some("LV End"));
    assert!(grid.names().iter().all(|n| grid.id(n.table, &n.name) == Some(n.id)));

    let line = &m.lines[0];
    assert_eq!((Some(line.id), line.from, line.to), (grid.id("Line", "MV Line"), 1, 2));
    let s = line.sequence.as_ref().unwrap();
    close(s.r1.0, 0.161 * 2.5);
    close(s.x1.0, 0.117 * 2.5);
    close(s.c1.0, 85.77e-6 * 2.5 / (2.0 * std::f64::consts::PI * 50.0));
    close(line.i_rated.unwrap().0, 361.0);
    close(line.length.unwrap().0, 2500.0);

    let t = &m.transformers[0];
    assert_eq!((t.from, t.to, t.clock), (2, 3, 5));
    close(t.sn.0, 0.4e6);
    close(t.uk, 0.06);
    close(t.pk.0, 4800.0);
    close(t.p0.0, 1200.0);
    close(t.i0, 0.003);
    let tap = t.tap.unwrap();
    assert_eq!((tap.side, tap.pos, tap.min, tap.max), (Side::From, -1, -2, 2));
    close(tap.size.0, 500.0);

    assert_eq!(m.links.iter().map(|l| l.from_status).collect::<Vec<_>>(), [true, false]);
    close(m.sources[0].u_ref_pu, 1.02);
    close(m.loads[0].p.total(), 50e3);
    let generator = |table, name| {
        let id = grid.id(table, name).unwrap();
        m.generators.iter().find(|g| g.id == id).unwrap()
    };
    close(generator("RES", "Roof").p.total(), 10e3);
    let plant = generator("PowerPlant", "Plant");
    close(plant.p.total(), 500e3);
    assert!(
        matches!(plant.control, Some(Control::Voltage { u_pu, q_min_var: None, .. }) if (u_pu - 1.01).abs() < 1e-12)
    );
    // A positive power charges a SimBench storage; a generator's discharges.
    let battery = generator("Storage", "Battery");
    close(battery.p.total(), -4e3);
    close(battery.storage.unwrap().soc, 0.25);

    let limited = pandapower::Options { enforce_q_lims: true, ..Default::default() };
    let m = net.to_model(&limited).unwrap().model;
    assert!(
        m.generators.iter().any(
            |g| matches!(g.control, Some(Control::Voltage { q_min_var: Some(low), .. }) if (low + 300e3).abs() < 1e-6)
        )
    );
}

#[test]
fn a_grid_solves_and_an_open_switch_leaves_its_node_dead() {
    let grid = Grid::from_simbench_csv(TABLES.iter().copied()).unwrap();
    let solution = grid.solve(&Options::default()).unwrap();
    assert!((solution.u_pu(2, Terminal::A).unwrap() - 1.01).abs() < 1e-8);
    assert!((1.0..1.06).contains(&solution.u_pu(4, Terminal::A).unwrap()));
    assert_eq!(solution.u_pu(5, Terminal::A), Some(0.0));
}

#[test]
fn files_of_other_programs_read_the_same() {
    let want = Grid::from_simbench_csv(TABLES.iter().copied()).unwrap();
    // A byte order mark, Windows line ends, quoted cells and a blank last line.
    let tables: Vec<_> = TABLES
        .iter()
        .map(|&(name, text)| {
            let text = text.replace("\r\n", "\n").replace("LV End", "\"LV End\"").replace('\n', "\r\n");
            (name, format!("\u{feff}{text}\r\n"))
        })
        .collect();
    assert_eq!(read(&tables).unwrap().model(), want.model());
    // Columns in another order and more of them.
    let load = "qLoad;extra;id;pLoad;node\n0.01;x;Houses;0.05;LV End\n";
    let mut tables: Vec<_> = TABLES.iter().map(|&(n, t)| (n, t.to_owned())).collect();
    tables.iter_mut().find(|(n, _)| *n == "Load").unwrap().1 = load.to_owned();
    assert_eq!(read(&tables).unwrap().model().loads[0].p, want.model().loads[0].p);
}

#[test]
fn refusals_name_table_row_and_value() {
    let found =
        problems(&changed("Line", "LV Line;LV Busbar;LV End;Cable LV", "LV Line;LV Busbar;Gone;Cable X"));
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!((found[0].0, found[0].1, found[0].2), ("Line", Some(1), "unknown_node"));
    assert!(found[0].3.contains("\"LV Line\"") && found[0].3.contains("\"Gone\""));
    assert_eq!(found[1].2, "unknown_type");
    assert!(found[1].3.contains("\"Cable X\""));
    for (table, from, to, rule) in [
        ("Load", "0.05", "much", "not_a_number"),
        ("Load", "0.05", "0,05", "not_a_number"),
        ("Load", "0.05", "inf", "not_a_number"),
        ("Load", "0.05", "NULL", "not_finite"),
        ("Node", "MV Busbar;busbar;1.02", "MV Busbar;busbar;NULL", "not_finite"),
        ("Node", "LV Spare;", "LV Spare;;;;0.4;;;;;;\nLV Spare;", "duplicate_id"),
        ("Load", "Houses;", "Houses;LV End;;0;0;;;\nHouses;", "duplicate_id"),
        ("RES", ";pq;", ";qq;", "calc_type"),
        ("TransformerType", "HV;2.5;0", "HV;2.5;5", "phase_shifter"),
        ("LineType", "270", "", "not_finite"),
        ("Storage", ";0.25;", ";1.5;", "out_of_range"),
    ] {
        let found = problems(&changed(table, from, to));
        assert_eq!((found.len(), found[0].0, found[0].2), (1, table, rule), "{found:?}");
    }
    // What the converter refuses is named by the file's column.
    let Err(Error::Import { problems: found, .. }) = read(&changed("Storage", ";0.25;", ";1.5;")) else {
        panic!("not refused")
    };
    assert_eq!(found[0].field, Some("chargeLevel"));
    let mut tables = changed("Load", "0.05", "0.05");
    tables.push(("Transformer3W", "id;nodeHV\nT3;MV End\n".into()));
    assert_eq!(problems(&tables)[0].2, "unsupported_element");
}

#[test]
fn other_texts_are_no_tables() {
    for (tables, what) in [
        (changed("Load", "Houses;LV End;", "Houses;"), "row 1 has 7 cells"),
        (changed("Load", "pLoad", "power"), "no column pLoad"),
        (changed("Load", "Houses", "\"Houses"), "not closed"),
        (changed("Load", "id;", "id,"), "no column id"),
    ] {
        let error = read(&tables).unwrap_err();
        assert!(matches!(error, Error::Parse { format: "SimBench", .. }), "{error:?}");
        assert!(error.to_string().contains(what), "{error}");
    }
    for tables in [&[][..], &[("Nodes", "id;vmR\n")], &[("Node", "id;vmR\nA;1\n"); 2], &[("Node", "")]] {
        assert!(matches!(Grid::from_simbench_csv(tables.iter().copied()), Err(Error::Parse { .. })));
    }
}

#[test]
fn damaged_tables_never_panic_and_stay_within_the_limits() {
    for (k, (_, text)) in TABLES.iter().enumerate() {
        for end in 0..text.len() {
            let tables =
                TABLES.iter().enumerate().map(|(i, &(n, t))| (n, if i == k { &t[..end] } else { t }));
            let _ = Grid::from_simbench_csv(tables);
        }
        for odd in ["\"", ";", "\n", "\u{1b}", "-1", "1e300", "1e-300", "\u{1F600}"] {
            for (at, _) in text.match_indices(';') {
                let text = format!("{}{odd}{}", &text[..at], &text[at + 1..]);
                let tables =
                    TABLES.iter().enumerate().map(|(i, &(n, t))| (n, if i == k { &text } else { t }));
                let _ = Grid::from_simbench_csv(tables).map(|g| g.solve(&Options::default()));
            }
        }
    }
    let limits = Limits { bytes: 1000, ..Limits::default() };
    let error = Network::from_csv(TABLES.iter().copied(), &limits).unwrap_err();
    assert!(matches!(error, Error::Limit { what: "bytes", .. }));
    let limits = Limits { elements: 10, ..Limits::default() };
    let error = Network::from_csv(TABLES.iter().copied(), &limits).unwrap_err();
    assert!(matches!(error, Error::Limit { what: "elements", limit: 10, actual: 11 }), "{error:?}");
    let error = read(&changed("Load", "0.05", "\u{1b}[2J")).unwrap_err().to_string();
    assert!(!error.contains('\u{1b}'), "{error:?}");
}

#[test]
fn what_simbench_leaves_open_is_listed_by_its_tables() {
    let grid = read(&changed("Transformer", "Trafo;", "Trafo;")).unwrap();
    let found: Vec<_> =
        grid.assumptions().iter().map(|a| (a.table, a.index, a.field, a.rule, a.value.as_str())).collect();
    assert_eq!(
        found,
        [
            ("Transformer", Some(0), Some("type"), "vector_group", "Dyn5"),
            ("Transformer", Some(0), Some("type"), "zero_sequence", "6"),
            ("ExternalNet", Some(0), None, "short_circuit_power", "10 GVA"),
            ("ExternalNet", Some(0), None, "zero_sequence", "1"),
        ]
    );
    let first = grid.assumptions()[0].to_string();
    assert!(first.starts_with("Transformer \"Trafo\": no vector group; taken as Dyn5"), "{first}");
    assert!(first.ends_with("[vector_group]"), "{first}");

    // A blank tap position is the neutral one; names reach messages escaped.
    let blank =
        changed("Transformer", "Trafo;MV End;LV Busbar;0.4 MVA;-1", "T\u{1b}[2J;MV End;LV Busbar;0.4 MVA;");
    let grid = read(&blank).unwrap();
    let tap = grid.assumptions().iter().find(|a| a.rule == "tap_position").unwrap();
    assert_eq!(
        (tap.table, tap.index, tap.field, tap.value.as_str()),
        ("Transformer", Some(0), Some("tappos"), "0")
    );
    assert!(!tap.to_string().contains('\u{1b}'), "{tap}");
}

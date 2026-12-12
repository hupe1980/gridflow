//! SimBench grids: the CSV tables of a SimBench grid as a [`Model`](crate::model::Model).
//!
//! ```no_run
//! use gridflow::{Grid, Limits, Options, pandapower, simbench};
//!
//! // A folder of SimBench tables: Node.csv, Line.csv, LineType.csv and so on.
//! let mut texts = Vec::new();
//! for table in simbench::tables() {
//!     if let Ok(text) = std::fs::read_to_string(format!("1-LV-rural1--0-sw/{table}.csv")) {
//!         texts.push((table, text));
//!     }
//! }
//! let net = simbench::Network::from_csv(texts.iter().map(|(n, t)| (*n, t.as_str())), &Limits::default())?;
//! let grid = Grid::from_import(net.to_model(&pandapower::Options::default())?, &Limits::default())?;
//! for assumption in grid.assumptions() {
//!     eprintln!("{assumption}"); // Transformer "LV1.101 Trafo 1": no vector group; taken as Dyn5 …
//! }
//! let solution = grid.solve(&Options::default())?;
//! let node = net.id("Node", "LV1.101 Bus 4").expect("a node of this grid");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The columns and their units are those of the SimBench documentation (Meinecke et al. 2020,
//! SimBench: Electric Power System Benchmark Models; element models in *SimBench
//! Documentation*, EN-1.0.0). The element models are pandapower's, so a grid gives the results
//! of SimBench's own pandapower networks; see [`crate::pandapower`].
//!
//! Elements are named by text ids in the files and by integers in a grid: [`Network::id`] and
//! [`Network::ids`] translate. Transformers stay at `tappos`: `autoTap` starts no regulator.
//! Profiles, study cases, coordinates and measurements are not read.
#![deny(clippy::indexing_slicing)]

use crate::Limits;
use crate::error::{Error, ImportProblem};
use crate::import::{Assumption, Imported};
use crate::model::Id;
use crate::pandapower::{self, Options, element_id};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

const FORMAT: &str = "SimBench";
/// The frequency to which SimBench gives line susceptances.
const FREQUENCY_HZ: f64 = 50.0;

/// The columns of a table: those it must have, and those that may be missing.
type Columns = (&'static str, &'static [&'static str], &'static [&'static str]);

/// The tables that are read.
#[rustfmt::skip]
const TABLES: [Columns; 14] = [
    ("Node", &["id", "vmR"], &["vmSetp", "vaSetp"]),
    ("Line", &["id", "nodeA", "nodeB", "type", "length"], &[]),
    ("LineType", &["id", "r", "x", "b", "iMax"], &[]),
    ("DCLineType", &["id", "pDCLine"], &["relPLosses", "fixPLosses", "qMinA", "qMaxA", "qMinB", "qMaxB"]),
    ("Transformer", &["id", "nodeHV", "nodeLV", "type"], &["tappos"]),
    ("TransformerType", &["id", "sR", "vmHV", "vmLV", "va0", "vmImp", "pCu", "pFe", "iNoLoad"],
        &["tapable", "tapside", "dVm", "dVa", "tapNeutr", "tapMin", "tapMax"]),
    ("Transformer3W", &["id"], &[]),
    ("Switch", &["id", "nodeA", "nodeB", "cond"], &[]),
    ("ExternalNet", &["id", "node", "calc_type"],
        &["pExtNet", "qExtNet", "pWardShunt", "qWardShunt", "rXWard", "xXWard", "vmXWard"]),
    ("PowerPlant", &["id", "node", "calc_type"], &["pPP", "qPP", "sR", "qMin", "qMax"]),
    ("RES", &["id", "node", "calc_type"], &["pRES", "qRES", "sR"]),
    ("Load", &["id", "node", "pLoad", "qLoad"], &["sR"]),
    ("Shunt", &["id", "node", "p0", "q0", "vmR"], &["step"]),
    ("Storage", &["id", "node", "pStor", "qStor"], &["sR", "eStore", "chargeLevel", "pMin", "pMax"]),
];

/// Tables of the format without meaning for a calculation.
const UNREAD: [&str; 11] = [
    "Coordinates",
    "Substation",
    "Measurement",
    "StudyCases",
    "LoadProfile",
    "RESProfile",
    "PowerPlantProfile",
    "StorageProfile",
    "NodePFResult",
    "Transformer3WType",
    "StorageType",
];

/// The names of the tables that are read; each is a file `<name>.csv` of a SimBench folder, and
/// those a grid has no use for may be missing.
pub fn tables() -> impl Iterator<Item = &'static str> {
    TABLES.iter().map(|(name, ..)| *name)
}

fn parse_error(message: String) -> Error {
    Error::Parse { format: FORMAT, message }
}

/// The cells of a line, separated by semicolons; a quoted cell may hold semicolons, line ends
/// and doubled quotes. Returns the rest of the text after the line.
fn line<'a>(mut text: &'a str, cells: &mut Vec<Cow<'a, str>>) -> Option<&'a str> {
    cells.clear();
    loop {
        let cell;
        (cell, text) = if let Some(mut rest) = text.strip_prefix('"') {
            let mut value = Cow::Borrowed("");
            loop {
                let (part, after) = rest.split_once('"')?;
                if value.is_empty() {
                    value = Cow::Borrowed(part);
                } else {
                    value.to_mut().push_str(part);
                }
                match after.strip_prefix('"') {
                    Some(more) => {
                        value.to_mut().push('"');
                        rest = more;
                    }
                    None => break (value, after),
                }
            }
        } else {
            let (cell, rest) = text.split_at(text.find([';', '\n']).unwrap_or(text.len()));
            (Cow::Borrowed(cell.strip_suffix('\r').unwrap_or(cell)), rest)
        };
        cells.push(cell);
        match text.strip_prefix(';') {
            Some(rest) => text = rest,
            None if text.is_empty() => return Some(text),
            None => return text.strip_prefix('\r').unwrap_or(text).strip_prefix('\n'),
        }
    }
}

/// The columns of a table that are read, row by row.
struct Csv<'a> {
    table: &'static str,
    columns: Vec<&'static str>,
    cells: Vec<Cow<'a, str>>,
    rows: usize,
}

impl<'a> Csv<'a> {
    fn read(
        &(table, needed, optional): &Columns,
        text: &'a str,
        before: usize,
        limits: &Limits,
    ) -> Result<Csv<'a>, Error> {
        let mut cells = Vec::new();
        let broken = |row: usize| parse_error(format!("{table}: a quote in row {row} is not closed"));
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut rest = line(text, &mut cells).ok_or_else(|| broken(0))?;
        let width = cells.len();
        let (mut columns, mut positions) = (Vec::new(), Vec::new());
        for (name, must) in needed.iter().map(|n| (*n, true)).chain(optional.iter().map(|n| (*n, false))) {
            match cells.iter().position(|c| c.trim() == name) {
                Some(at) => {
                    columns.push(name);
                    positions.push(at);
                }
                None if must => {
                    return Err(parse_error(format!(
                        "{table} has no column {name}: SimBench tables are separated by semicolons and \
                         start with a line of column names"
                    )));
                }
                None => {}
            }
        }
        let mut csv = Csv { table, columns, cells: Vec::new(), rows: 0 };
        while !rest.is_empty() {
            rest = line(rest, &mut cells).ok_or_else(|| broken(csv.rows + 1))?;
            if matches!(cells.as_slice(), [only] if only.trim().is_empty()) {
                continue;
            }
            if cells.len() != width {
                return Err(parse_error(format!(
                    "{table}: row {} has {} cells, the column names are {width}",
                    csv.rows + 1,
                    cells.len()
                )));
            }
            csv.rows += 1;
            Limits::check("elements", limits.elements, before + csv.rows)?;
            csv.cells.extend(positions.iter().map(|&at| cells.get(at).cloned().unwrap_or_default()));
        }
        Ok(csv)
    }

    /// The trimmed text of a cell, `None` for a blank one.
    fn text(&self, row: usize, column: &str) -> Option<&str> {
        let at = self.columns.iter().position(|c| *c == column)?;
        let text = self.cells.get(row * self.columns.len() + at)?.trim();
        (!matches!(text, "" | "NULL" | "nan" | "NaN")).then_some(text)
    }

    fn name(&self, row: usize) -> &str {
        self.text(row, "id").unwrap_or_default()
    }

    /// The first row of each name.
    fn rows_by_name(&self) -> HashMap<&str, usize> {
        let mut rows = HashMap::with_capacity(self.rows);
        for row in 0..self.rows {
            if let Some(name) = self.text(row, "id") {
                rows.entry(name).or_insert(row);
            }
        }
        rows
    }
}

/// The column of a table that a column of the converter was read from: the reference for what
/// comes from a type or a node.
fn source(table: &str, field: &str) -> Option<&'static str> {
    Some(match (table, field) {
        ("Node" | "Shunt", "vn_kv") => "vmR",
        ("Line", "from_bus") | ("Switch", "bus") => "nodeA",
        ("Line", "to_bus") | ("Switch", "element") => "nodeB",
        ("Line", "length_km") => "length",
        ("Transformer", "hv_bus") => "nodeHV",
        ("Transformer", "lv_bus") => "nodeLV",
        ("Transformer", "tap_pos") => "tappos",
        ("Line" | "Transformer", _) => "type",
        ("Switch", "closed") => "cond",
        (_, "bus" | "vm_pu" | "va_degree") => "node",
        ("Load", "p_mw") => "pLoad",
        ("Load", "q_mvar") => "qLoad",
        ("Shunt", "p_mw") => "p0",
        ("Shunt", "q_mvar") => "q0",
        ("Shunt", "step") => "step",
        ("Storage", "p_mw") => "pStor",
        ("Storage", "q_mvar") => "qStor",
        ("Storage", "max_e_mwh") => "eStore",
        ("Storage", "soc_percent") => "chargeLevel",
        ("Storage", "min_p_mw") => "pMin",
        ("Storage", "max_p_mw") => "pMax",
        ("ExternalNet", "p_mw" | "ps_mw") => "pExtNet",
        ("ExternalNet", "q_mvar" | "qs_mvar") => "qExtNet",
        ("PowerPlant", "p_mw" | "ps_mw") => "pPP",
        ("PowerPlant", "q_mvar" | "qs_mvar") => "qPP",
        ("RES", "p_mw" | "ps_mw") => "pRES",
        ("RES", "q_mvar" | "qs_mvar") => "qRES",
        (_, "pz_mw") => "pWardShunt",
        (_, "qz_mvar") => "qWardShunt",
        (_, "r_ohm") => "rXWard",
        (_, "x_ohm") => "xXWard",
        (_, "sn_mva") => "sR",
        (_, "min_q_mvar") => "qMin",
        (_, "max_q_mvar") => "qMax",
        _ => return None,
    })
}

/// A row of a file and the pandapower row it becomes.
#[derive(Clone, Debug, PartialEq)]
struct Element {
    table: &'static str,
    row: usize,
    name: String,
    target: &'static str,
    index: i64,
}

impl Element {
    /// A message of the conversion about this element, by SimBench's table and name.
    fn message(&self, text: &str) -> String {
        let own = format!("{} {}: ", self.target, self.index);
        format!("{} {:?}: {}", self.table, self.name, text.strip_prefix(&own).unwrap_or(text))
    }
}

/// The position of a table in [`TABLES`], for the order of assumptions.
fn table_order(table: &str) -> usize {
    TABLES.iter().position(|(name, ..)| *name == table).unwrap_or(TABLES.len())
}

/// A table for the conversion, filled row by row.
#[derive(Default)]
struct Frame {
    index: Vec<f64>,
    numbers: BTreeMap<&'static str, Vec<f64>>,
    texts: BTreeMap<&'static str, Vec<Option<String>>>,
}

impl Frame {
    fn push(&mut self, index: i64, numbers: &[(&'static str, f64)], texts: &[(&'static str, Option<&str>)]) {
        for &(name, value) in numbers {
            let column = self.numbers.entry(name).or_default();
            column.resize(self.index.len(), f64::NAN);
            column.push(value);
        }
        for &(name, value) in texts {
            let column = self.texts.entry(name).or_default();
            column.resize(self.index.len(), None);
            column.push(value.map(str::to_owned));
        }
        self.index.push(index as f64);
    }
}

/// A SimBench grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    net: pandapower::Network,
    elements: Vec<Element>,
    assumptions: Vec<Assumption>,
}

impl Network {
    /// Read a grid from pairs of a table's name (`"Node"`, `"Line"`, see [`tables`]) and the
    /// text of its CSV file. Tables without meaning for a calculation may be among them.
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for a text that is no table or a table the format
    /// does not know; [`Error::Import`] with every reference to a node or type that does not
    /// exist and every value that cannot be read.
    pub fn from_csv<'a>(
        tables: impl IntoIterator<Item = (&'a str, &'a str)>,
        limits: &Limits,
    ) -> Result<Network, Error> {
        let mut found: HashMap<&'static str, Csv<'a>> = HashMap::new();
        let (mut bytes, mut rows) = (0_usize, 0);
        for (name, text) in tables {
            bytes = bytes.saturating_add(text.len());
            Limits::check("bytes", limits.bytes, bytes)?;
            let Some(columns) = TABLES.iter().find(|(table, ..)| *table == name) else {
                if UNREAD.contains(&name) {
                    continue;
                }
                return Err(parse_error(format!("{name:?} is no table of SimBench: Node, Line, Load, …")));
            };
            let csv = Csv::read(columns, text, rows, limits)?;
            rows += csv.rows;
            if found.insert(csv.table, csv).is_some() {
                return Err(parse_error(format!("the table {name} is given twice")));
            }
        }
        if !found.contains_key("Node") {
            return Err(parse_error("there is no table Node".into()));
        }
        Reader::new(&found).read()
    }

    /// Convert the grid, with the values filled in where SimBench leaves them open (every
    /// transformer's vector group, every external net's short-circuit power), named by
    /// SimBench's tables, rows and elements. `tap_control` of the options has no effect.
    ///
    /// # Errors
    /// [`Error::Import`] with every element and value gridflow cannot represent.
    pub fn to_model(&self, options: &Options) -> Result<Imported, Error> {
        let sources: HashMap<_, _> = self.elements.iter().map(|e| ((e.target, e.index), e)).collect();
        let source_of =
            |table: &'static str, index: Option<i64>| index.and_then(|i| sources.get(&(table, i)));
        let mut imported = self.net.to_model(options).map_err(|e| match e {
            Error::Import { problems, .. } => {
                let problems = problems.into_iter().map(|p| match source_of(p.table, p.index) {
                    Some(e) => ImportProblem {
                        table: e.table,
                        index: Some(e.row as i64),
                        field: p.field.and_then(|field| source(e.table, field)),
                        message: e.message(&p.message),
                        ..p
                    },
                    None => p,
                });
                Error::Import { format: FORMAT, problems: problems.collect() }
            }
            other => other,
        })?;
        for a in &mut imported.assumptions {
            if let Some(e) = source_of(a.table, a.index) {
                a.field = a.field.and_then(|field| source(e.table, field));
                a.message = e.message(&a.message);
                (a.table, a.index) = (e.table, Some(e.row as i64));
            }
        }
        imported.assumptions.extend(self.assumptions.iter().cloned());
        imported.assumptions.sort_by_key(|a| (table_order(a.table), a.index));
        Ok(imported)
    }

    /// The id in the grid of the element with this name, `None` when the table has none.
    ///
    /// Searches the table; for many names collect [`Network::ids`] into a map.
    #[must_use]
    pub fn id(&self, table: &str, name: &str) -> Option<Id> {
        self.ids().find(|(t, n, _)| *t == table && *n == name).map(|(.., id)| id)
    }

    /// Table, name and id of every element that has a name. A DC line is a generator at each
    /// end; its id is the one at node A.
    pub fn ids(&self) -> impl Iterator<Item = (&'static str, &str, Id)> + '_ {
        let named = self.elements.iter().filter(|e| !e.name.is_empty());
        named.filter_map(|e| Some((e.table, e.name.as_str(), element_id(e.target, e.index)?)))
    }
}

/// The rows of the files on their way into pandapower's tables.
struct Reader<'a> {
    tables: &'a HashMap<&'static str, Csv<'a>>,
    nodes: HashMap<&'a str, usize>,
    frames: BTreeMap<&'static str, Frame>,
    elements: Vec<Element>,
    problems: Vec<ImportProblem>,
    assumptions: Vec<Assumption>,
    /// Cells with a problem: a type is read once per element that has it.
    seen: HashSet<(&'static str, usize, &'static str)>,
}

impl<'a> Reader<'a> {
    fn new(tables: &'a HashMap<&'static str, Csv<'a>>) -> Reader<'a> {
        Reader {
            tables,
            nodes: HashMap::new(),
            frames: BTreeMap::new(),
            elements: Vec::new(),
            problems: Vec::new(),
            assumptions: Vec::new(),
            seen: HashSet::new(),
        }
    }

    fn read(mut self) -> Result<Network, Error> {
        self.nodes = self.by_name("Node");
        self.rows("Node", |r, csv, row| {
            let vn = r.number(csv, row, "vmR");
            r.add(csv, row, ("bus", row), &[("vn_kv", vn)], &[]);
        });
        self.lines();
        self.transformers();
        self.rows("Switch", |r, csv, row| {
            let ends = [r.node(csv, row, "nodeA"), r.node(csv, row, "nodeB")];
            let values = [("bus", ends[0]), ("element", ends[1]), ("closed", r.number(csv, row, "cond"))];
            r.add(csv, row, ("switch", row), &values, &[]);
        });
        self.plants();
        self.rows("Load", |r, csv, row| {
            let values = [
                ("bus", r.node(csv, row, "node")),
                ("p_mw", r.number(csv, row, "pLoad")),
                ("q_mvar", r.number(csv, row, "qLoad")),
                ("sn_mva", r.optional(csv, row, "sR", f64::NAN)),
            ];
            r.add(csv, row, ("load", row), &values, &[]);
        });
        self.rows("Shunt", |r, csv, row| {
            let values = [
                ("bus", r.node(csv, row, "node")),
                ("p_mw", r.number(csv, row, "p0")),
                ("q_mvar", r.number(csv, row, "q0")),
                ("vn_kv", r.number(csv, row, "vmR")),
                ("step", r.optional(csv, row, "step", 1.0)),
            ];
            r.add(csv, row, ("shunt", row), &values, &[]);
        });
        self.rows("Storage", |r, csv, row| {
            let values = [
                ("bus", r.node(csv, row, "node")),
                ("p_mw", r.number(csv, row, "pStor")),
                ("q_mvar", r.number(csv, row, "qStor")),
                ("sn_mva", r.optional(csv, row, "sR", f64::NAN)),
                ("max_e_mwh", r.optional(csv, row, "eStore", f64::NAN)),
                ("soc_percent", 100.0 * r.optional(csv, row, "chargeLevel", f64::NAN)),
                ("min_p_mw", r.optional(csv, row, "pMin", f64::NAN)),
                ("max_p_mw", r.optional(csv, row, "pMax", f64::NAN)),
            ];
            r.add(csv, row, ("storage", row), &values, &[]);
        });
        self.rows("Transformer3W", |r, csv, row| {
            let message =
                format!("Transformer3W {:?}: three-winding transformers are not read", csv.name(row));
            let fix = "give the grid in pandapower's JSON, or replace it by two-winding transformers";
            r.problem(csv, row, "id", "unsupported_element", message, fix);
        });
        if !self.problems.is_empty() {
            return Err(Error::Import { format: FORMAT, problems: self.problems });
        }
        let mut net = pandapower::Network::new(FREQUENCY_HZ);
        for (name, frame) in self.frames {
            let mut table = pandapower::Table::new(frame.index);
            for (column, values) in frame.numbers {
                table = table.numbers(column, values);
            }
            for (column, values) in frame.texts {
                table = table.texts(column, values);
            }
            net = net.table(name, table);
        }
        Ok(Network { net, elements: self.elements, assumptions: self.assumptions })
    }

    fn table(&self, name: &str) -> Option<&'a Csv<'a>> {
        self.tables.get(name)
    }

    /// Each row of a table, if the grid has it. Names must differ, as elements are found by them.
    fn rows(&mut self, table: &str, mut f: impl FnMut(&mut Self, &'a Csv<'a>, usize)) {
        self.by_name(table);
        if let Some(csv) = self.table(table) {
            for row in 0..csv.rows {
                f(self, csv, row);
            }
        }
    }

    /// The row of each name of a table; a problem for a name given twice.
    fn by_name(&mut self, table: &str) -> HashMap<&'a str, usize> {
        let Some(csv) = self.table(table) else { return HashMap::new() };
        let names = csv.rows_by_name();
        for row in 0..csv.rows {
            let name = csv.name(row);
            if names.get(name).is_some_and(|&other| other != row) {
                let message = format!("{table} {name:?} is there twice");
                self.problem(csv, row, "id", "duplicate_id", message, "give each row its own id");
            }
        }
        names
    }

    fn problem(
        &mut self,
        csv: &Csv<'_>,
        row: usize,
        field: &'static str,
        rule: &'static str,
        message: String,
        fix: &str,
    ) {
        if self.seen.insert((csv.table, row, field)) {
            self.problems.push(ImportProblem {
                table: csv.table,
                index: Some(row as i64),
                field: Some(field),
                rule,
                message,
                fix: fix.to_owned(),
            });
        }
    }

    /// A number that may be blank.
    fn optional(&mut self, csv: &Csv<'_>, row: usize, column: &'static str, blank: f64) -> f64 {
        let Some(text) = csv.text(row, column) else { return blank };
        if let Some(value) = text.parse().ok().filter(|v: &f64| v.is_finite()) {
            return value;
        }
        let message = format!("{} {:?}: {column} {text:?} is no number", csv.table, csv.name(row));
        self.problem(csv, row, column, "not_a_number", message, "write numbers with a decimal point");
        f64::NAN
    }

    /// A number that must be there.
    fn number(&mut self, csv: &Csv<'_>, row: usize, column: &'static str) -> f64 {
        if csv.text(row, column).is_none() {
            let message = format!("{} {:?}: {column} is blank", csv.table, csv.name(row));
            self.problem(csv, row, column, "not_finite", message, "give its value");
        }
        self.optional(csv, row, column, f64::NAN)
    }

    /// The row a reference points at.
    fn refer(
        &mut self,
        csv: &Csv<'_>,
        row: usize,
        column: &'static str,
        (rule, what): (&'static str, &str),
        find: impl Fn(&str) -> Option<usize>,
    ) -> Option<usize> {
        let name = csv.text(row, column).unwrap_or_default();
        let found = find(name);
        if found.is_none() {
            let message = format!("{} {:?}: {column} {name:?} is not in {what}", csv.table, csv.name(row));
            self.problem(csv, row, column, rule, message, "name an existing one");
        }
        found
    }

    fn node_row(&mut self, csv: &Csv<'_>, row: usize, column: &'static str) -> Option<usize> {
        let nodes = std::mem::take(&mut self.nodes);
        let found = self.refer(csv, row, column, ("unknown_node", "Node"), |name| nodes.get(name).copied());
        self.nodes = nodes;
        found
    }

    /// The index of the bus a column names.
    fn node(&mut self, csv: &Csv<'_>, row: usize, column: &'static str) -> f64 {
        self.node_row(csv, row, column).map_or(f64::NAN, |n| n as f64)
    }

    /// The voltage set point of the node a column names.
    fn set_point(&mut self, csv: &Csv<'_>, row: usize, column: &'static str) -> f64 {
        let (Some(nodes), Some(node)) = (self.table("Node"), self.node_row(csv, row, column)) else {
            return f64::NAN;
        };
        if nodes.text(node, "vmSetp").is_none() {
            let (name, at) = (csv.name(row), nodes.name(node));
            let message =
                format!("{} {name:?} holds the voltage of Node {at:?}, whose vmSetp is blank", csv.table);
            self.problem(nodes, node, "vmSetp", "not_finite", message, "give the set point in per unit");
        }
        self.optional(nodes, node, "vmSetp", f64::NAN)
    }

    fn add(
        &mut self,
        csv: &Csv<'_>,
        row: usize,
        (target, index): (&'static str, usize),
        numbers: &[(&'static str, f64)],
        texts: &[(&'static str, Option<&str>)],
    ) {
        let index = index as i64;
        self.elements.push(Element { table: csv.table, row, name: csv.name(row).to_owned(), target, index });
        self.frames.entry(target).or_default().push(index, numbers, texts);
    }

    /// Lines, and DC lines: those whose type is in `DCLineType`.
    fn lines(&mut self) {
        let (types, dc_types) = (self.by_name("LineType"), self.by_name("DCLineType"));
        self.rows("Line", |r, csv, row| {
            let ends = [r.node(csv, row, "nodeA"), r.node(csv, row, "nodeB")];
            let dc = csv.text(row, "type").and_then(|name| dc_types.get(name).copied());
            if let (Some(t), Some(table)) = (dc, r.table("DCLineType")) {
                let values = [
                    ("from_bus", ends[0]),
                    ("to_bus", ends[1]),
                    ("p_mw", r.number(table, t, "pDCLine")),
                    ("loss_percent", r.optional(table, t, "relPLosses", 0.0)),
                    ("loss_mw", r.optional(table, t, "fixPLosses", 0.0)),
                    ("min_q_from_mvar", r.optional(table, t, "qMinA", f64::NAN)),
                    ("max_q_from_mvar", r.optional(table, t, "qMaxA", f64::NAN)),
                    ("min_q_to_mvar", r.optional(table, t, "qMinB", f64::NAN)),
                    ("max_q_to_mvar", r.optional(table, t, "qMaxB", f64::NAN)),
                    ("vm_from_pu", r.set_point(csv, row, "nodeA")),
                    ("vm_to_pu", r.set_point(csv, row, "nodeB")),
                ];
                return r.add(csv, row, ("dcline", row), &values, &[]);
            }
            let length = r.number(csv, row, "length");
            let known = ("unknown_type", "LineType or DCLineType");
            let found = r.refer(csv, row, "type", known, |name| types.get(name).copied());
            let (Some(t), Some(table)) = (found, r.table("LineType")) else { return };
            // Susceptance in µS to capacitance in nF.
            let nanofarads = 1e3 / (2.0 * core::f64::consts::PI * FREQUENCY_HZ);
            let values = [
                ("from_bus", ends[0]),
                ("to_bus", ends[1]),
                ("length_km", length),
                ("r_ohm_per_km", r.number(table, t, "r")),
                ("x_ohm_per_km", r.number(table, t, "x")),
                ("c_nf_per_km", r.number(table, t, "b") * nanofarads),
                ("max_i_ka", r.number(table, t, "iMax") / 1e3),
            ];
            r.add(csv, row, ("line", row), &values, &[]);
        });
    }

    fn transformers(&mut self) {
        let types = self.by_name("TransformerType");
        self.rows("Transformer", |r, csv, row| {
            let ends = [r.node(csv, row, "nodeHV"), r.node(csv, row, "nodeLV")];
            let known = ("unknown_type", "TransformerType");
            let found = r.refer(csv, row, "type", known, |name| types.get(name).copied());
            let (Some(t), Some(table)) = (found, r.table("TransformerType")) else { return };
            let sn = r.number(table, t, "sR");
            let neutral = r.optional(table, t, "tapNeutr", 0.0);
            let pos = r.optional(csv, row, "tappos", f64::NAN);
            let pos = if pos.is_nan() {
                let message =
                    format!("Transformer {:?}: tappos is blank; taken as tapNeutr {neutral}", csv.name(row));
                r.assumptions.push(Assumption {
                    table: "Transformer",
                    index: Some(row as i64),
                    field: Some("tappos"),
                    rule: "tap_position",
                    value: neutral.to_string(),
                    message,
                });
                neutral
            } else {
                pos
            };
            // Without a tap changer the transformer stays where it is.
            let tapable = r.optional(table, t, "tapable", 1.0) != 0.0;
            let mut end = |column| if tapable { r.optional(table, t, column, pos) } else { pos };
            let ends_of_tap = [end("tapMin"), end("tapMax")];
            if r.optional(table, t, "dVa", 0.0) != 0.0 {
                let message = format!("TransformerType {:?} turns the voltage by dVa", table.name(t));
                let fix = "set dVa to 0, or give the grid in pandapower's JSON";
                r.problem(table, t, "dVa", "phase_shifter", message, fix);
            }
            let side = table.text(t, "tapside").map(str::to_ascii_lowercase);
            let values = [
                ("hv_bus", ends[0]),
                ("lv_bus", ends[1]),
                ("sn_mva", sn),
                ("vn_hv_kv", r.number(table, t, "vmHV")),
                ("vn_lv_kv", r.number(table, t, "vmLV")),
                ("shift_degree", r.number(table, t, "va0")),
                ("vk_percent", r.number(table, t, "vmImp")),
                ("vkr_percent", r.number(table, t, "pCu") / (10.0 * sn)),
                ("pfe_kw", r.number(table, t, "pFe")),
                ("i0_percent", r.number(table, t, "iNoLoad")),
                ("tap_pos", pos),
                ("tap_neutral", neutral),
                ("tap_min", ends_of_tap[0]),
                ("tap_max", ends_of_tap[1]),
                ("tap_step_percent", r.optional(table, t, "dVm", 0.0)),
            ];
            let kind = side.as_ref().map(|_| "Ratio");
            let texts = [("tap_side", side.as_deref()), ("tap_changer_type", kind)];
            r.add(csv, row, ("trafo", row), &values, &texts);
        });
    }

    /// External nets, power plants and renewables, by `calc_type`: a reference, a generator at
    /// a voltage or at a power, or a ward. Their rows are counted through the three tables.
    fn plants(&mut self) {
        let mut before = 0;
        for (table, p, q) in
            [("ExternalNet", "pExtNet", "qExtNet"), ("PowerPlant", "pPP", "qPP"), ("RES", "pRES", "qRES")]
        {
            self.rows(table, |r, csv, row| {
                let index = before + row;
                let bus = ("bus", r.node(csv, row, "node"));
                let kind = csv.text(row, "calc_type").unwrap_or_default().to_ascii_lowercase();
                match kind.as_str() {
                    "vavm" | "vmva" | "slack" | "sl" => {
                        let vm = r.set_point(csv, row, "node");
                        let angle = match (r.table("Node"), r.node_row(csv, row, "node")) {
                            (Some(nodes), Some(node)) => r.optional(nodes, node, "vaSetp", 0.0),
                            _ => f64::NAN,
                        };
                        r.add(
                            csv,
                            row,
                            ("ext_grid", index),
                            &[bus, ("vm_pu", vm), ("va_degree", angle)],
                            &[],
                        );
                    }
                    "pvm" | "vmp" | "pv" => {
                        let values = [
                            bus,
                            ("p_mw", r.number(csv, row, p)),
                            ("vm_pu", r.set_point(csv, row, "node")),
                            ("sn_mva", r.optional(csv, row, "sR", f64::NAN)),
                            ("min_q_mvar", r.optional(csv, row, "qMin", f64::NAN)),
                            ("max_q_mvar", r.optional(csv, row, "qMax", f64::NAN)),
                        ];
                        r.add(csv, row, ("gen", index), &values, &[]);
                    }
                    "pq" => {
                        let values = [
                            bus,
                            ("p_mw", r.number(csv, row, p)),
                            ("q_mvar", r.optional(csv, row, q, 0.0)),
                            ("sn_mva", r.optional(csv, row, "sR", f64::NAN)),
                            ("min_q_mvar", r.optional(csv, row, "qMin", f64::NAN)),
                            ("max_q_mvar", r.optional(csv, row, "qMax", f64::NAN)),
                        ];
                        r.add(csv, row, ("sgen", index), &values, &[]);
                    }
                    "ward" | "xward" => {
                        let mut values = vec![
                            bus,
                            ("ps_mw", r.optional(csv, row, p, 0.0)),
                            ("qs_mvar", r.optional(csv, row, q, 0.0)),
                            ("pz_mw", r.optional(csv, row, "pWardShunt", 0.0)),
                            ("qz_mvar", r.optional(csv, row, "qWardShunt", 0.0)),
                        ];
                        if kind == "ward" {
                            return r.add(csv, row, ("ward", index), &values, &[]);
                        }
                        values.push(("r_ohm", r.number(csv, row, "rXWard")));
                        values.push(("x_ohm", r.number(csv, row, "xXWard")));
                        values.push(("vm_pu", r.number(csv, row, "vmXWard")));
                        r.add(csv, row, ("xward", index), &values, &[]);
                    }
                    _ => {
                        let message = format!("{table} {:?} has calc_type {kind:?}", csv.name(row));
                        let fix = "use vavm, pvm, pq, Ward or xWard";
                        r.problem(csv, row, "calc_type", "calc_type", message, fix);
                    }
                }
            });
            before += self.table(table).map_or(0, |csv| csv.rows);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cells(text: &str) -> Option<(Vec<String>, &str)> {
        let mut cells = Vec::new();
        let rest = line(text, &mut cells)?;
        Some((cells.into_iter().map(Cow::into_owned).collect(), rest))
    }

    #[test]
    fn lines_split_as_csv() {
        assert_eq!(cells("a;b\nc"), Some((vec!["a".into(), "b".into()], "c")));
        assert_eq!(cells("a;;\r\nc"), Some((vec!["a".into(), String::new(), String::new()], "c")));
        assert_eq!(cells("\"a;\"\"b\"\"\nx\";1\r\n"), Some((vec!["a;\"b\"\nx".into(), "1".into()], "")));
        assert_eq!(cells("\"\"\"a\""), Some((vec!["\"a".into()], "")));
        assert_eq!(cells("\"a"), None);
        assert_eq!(cells("\"a\"b;c"), None);
    }
}

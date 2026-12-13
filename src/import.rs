//! What an import of a foreign network chose where the file leaves a value open.

use crate::error::Escaped;
use crate::model::{Id, Model};
use core::fmt;

/// A value an import filled in because the file leaves it open and the format has no default
/// for it, such as the vector group of a SimBench transformer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assumption {
    /// The table, as the format names it (`trafo`, `Transformer`); `lines` for the four-wire
    /// build.
    pub table: &'static str,
    /// The index of the row in pandapower, its number from 0 in SimBench, the line's id in the
    /// four-wire build.
    pub index: Option<i64>,
    /// The column left open; `None` where the format has no column for the value (SimBench
    /// has none for a short-circuit power).
    pub field: Option<&'static str>,
    /// A stable snake-case code: `vector_group`, `short_circuit_power`, `zero_sequence`,
    /// `tap_position` or `neutral_conductor`.
    pub rule: &'static str,
    /// The value taken, as text (`Dyn5`, `10 GVA`).
    pub value: String,
    /// The element, what was open, what was taken and why.
    pub message: String,
}

impl fmt::Display for Assumption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}]", Escaped(&self.message), self.rule)
    }
}

/// The name a file gives an element, for finding it again where the file came from (a GIS,
/// PowerFactory).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    /// The table, as the format names it (`load`, `Load`).
    pub table: &'static str,
    /// The index of the row in pandapower, its number from 0 in SimBench.
    pub index: i64,
    /// The name, as the file writes it.
    pub name: String,
    /// The element's id in the grid.
    pub id: Id,
}

/// A converted network, the values the conversion assumed and the names of its elements.
#[derive(Clone, Debug, PartialEq)]
pub struct Imported {
    /// The model.
    pub model: Model,
    /// The values filled in, table by table and row by row.
    pub assumptions: Vec<Assumption>,
    /// The elements with a name, by id.
    pub names: Vec<Name>,
}

impl Imported {
    /// The names of rows whose id is an element of the model, sorted by id.
    pub(crate) fn keep_names(mut self) -> Imported {
        let ids: std::collections::HashSet<Id> = self.model.element_ids().collect();
        self.names.retain(|n| ids.contains(&n.id) && !n.name.trim().is_empty());
        self.names.sort_by_key(|n| n.id);
        self
    }
}

/// `message` with the element's name after its table and index where it starts with them:
/// `trafo 3 "T1": no vector group`.
pub(crate) fn with_name(message: &str, table: &str, index: i64, name: &str) -> String {
    let own = format!("{table} {index}");
    match message.strip_prefix(&own) {
        Some(rest) if !rest.starts_with(|c: char| c.is_ascii_digit()) => format!("{own} {name:?}{rest}"),
        _ => message.to_owned(),
    }
}

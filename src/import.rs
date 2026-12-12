//! What an import of a foreign network chose where the file leaves a value open.

use crate::error::Escaped;
use crate::model::Model;
use core::fmt;

/// A value an import filled in because the file leaves it open and the format has no default
/// for it, such as the vector group of a SimBench transformer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assumption {
    /// The table, as the format names it (`trafo`, `Transformer`).
    pub table: &'static str,
    /// The index of the row in pandapower, its number from 0 in SimBench.
    pub index: Option<i64>,
    /// The column left open; `None` where the format has no column for the value (SimBench
    /// has none for a short-circuit power).
    pub field: Option<&'static str>,
    /// A stable snake-case code: `vector_group`, `short_circuit_power`, `zero_sequence` or
    /// `tap_position`.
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

/// A converted network and the values the conversion assumed.
#[derive(Clone, Debug, PartialEq)]
pub struct Imported {
    /// The model.
    pub model: Model,
    /// The values filled in, table by table and row by row.
    pub assumptions: Vec<Assumption>,
}

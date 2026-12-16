//! pandapower networks: the tables of a network, read from pandapower's JSON or handed over by
//! a caller who holds them, and their conversion to a [`Model`](crate::model::Model).
//!
//! ```no_run
//! use gridflow::{Grid, Options};
//!
//! // Written by `pandapower.to_json(net, "net.json")`.
//! let grid = Grid::from_pandapower_json(&std::fs::read_to_string("net.json")?)?;
//! let solution = grid.solve(&Options::default())?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Element models follow pandapower's documentation (Thurner et al. 2018, IEEE Trans. Power
//! Systems 33(6), 6510-6521). Node ids are bus indices; every other element's id is
//! [`element_id`] of its table and index, and its `name` stays with it ([`Grid::names`](crate::Grid::names)).
//! Every element or value gridflow cannot represent is
//! refused, all at once, in one [`Error::Import`]. A value the network leaves open and
//! pandapower has no default for, such as a vector group, is filled in and listed as an
//! [`Assumption`](crate::Assumption).
#![deny(clippy::indexing_slicing)]
// Positions, percentages and switches are exact values of the file.
#![allow(clippy::float_cmp)]

mod convert;
mod read;
mod transformers;

use crate::error::Error;
use crate::import::Imported;
use crate::model::Id;
use crate::{FaultCase, Limits};
use std::collections::BTreeMap;

pub(crate) const FORMAT: &str = "pandapower";

/// The ids of two tables lie this far apart.
const STRIDE: Id = 1_000_000_000;

/// The tables with ids, in their order.
const TABLES: [&str; 31] = [
    "bus",
    "line",
    "trafo",
    "switch",
    "ext_grid",
    "load",
    "asymmetric_load",
    "sgen",
    "storage",
    "shunt",
    // A three-winding transformer is three transformers (hv, mv, lv) around a star node.
    "trafo3w",
    "trafo3w_mv",
    "trafo3w_lv",
    "trafo3w_star",
    "impedance",
    // A ward is a constant-power load and a shunt.
    "ward",
    "ward_z",
    "motor",
    // The extra node and line of a three-winding transformer with a negative star reactance,
    // and the shunts that keep its iron losses at the star node.
    "trafo3w_aux",
    "trafo3w_line",
    "trafo3w_shunt",
    "trafo3w_aux_shunt",
    // A generator holds its bus voltage; a slack generator is a source.
    "gen",
    // An extended ward is a ward and a generator behind an impedance.
    "xward",
    "xward_z",
    "xward_node",
    "xward_line",
    "xward_gen",
    // A DC line is a generator at each end.
    "dcline",
    "dcline_to",
    // The regulator of a transformer with a tap controller, by transformer index.
    "tap_control",
];

/// The tables with ids and the id of their first element.
pub fn offsets() -> impl Iterator<Item = (&'static str, Id)> {
    TABLES.iter().zip(0..).map(|(&table, k)| (table, k * STRIDE))
}

/// The gridflow id of the element at `index` of a pandapower table; `None` for a table without
/// ids or an index outside 0 to 10^9 - 1.
///
/// ```
/// use gridflow::pandapower::element_id;
///
/// assert_eq!(element_id("bus", 7), Some(7));
/// assert_eq!(element_id("line", 7), Some(1_000_000_007));
/// ```
#[must_use]
pub fn element_id(table: &str, index: i64) -> Option<Id> {
    let (_, offset) = offsets().find(|(name, _)| *name == table)?;
    (0..STRIDE).contains(&index).then_some(offset + index)
}

/// Columns read as text; every other one is a number, with flags as 0 and 1.
const TEXTS: &[&str] = &[
    "et",
    "generator_type",
    "loss_side",
    "name",
    "tap2_changer_type",
    "tap2_side",
    "tap_changer_type",
    "tap_side",
    "type",
    "vector_group",
];

/// The columns read as numbers.
#[rustfmt::skip]
const NUMBERS: &[&str] = &[
    "angle_deg", "bf0_pu", "bf_pu", "bt0_pu", "bt_pu", "bus", "c0_nf_per_km", "c_nf_per_km",
    "closed", "const_i_p_percent", "const_i_percent", "const_i_q_percent", "const_z_p_percent",
    "const_z_percent", "const_z_q_percent", "cos_phi", "cos_phi_n", "current_source", "df",
    "efficiency_n_percent", "efficiency_percent", "element", "endtemp_degree", "from_bus",
    "g_us_per_km", "gf_pu", "gt_pu", "hv_bus", "i0_percent", "id_characteristic",
    "id_characteristic_table", "in_service", "k", "length_km", "loading_percent", "loss_mw",
    "loss_percent", "lrc_pu", "lv_bus", "max_e_mwh", "max_i_ka", "max_p_mw", "max_q_from_mvar",
    "max_q_mvar", "max_q_to_mvar", "min_e_mwh", "min_p_mw", "min_q_from_mvar", "min_q_mvar",
    "min_q_to_mvar", "mv_bus", "p_a_mw", "p_b_mw", "p_c_mw", "p_mw", "parallel", "pfe_kw",
    "pg_percent", "pn_mech_mw", "power_station_trafo", "power_station_unit", "ps_mw", "pz_mw",
    "q_a_mvar", "q_b_mvar", "q_c_mvar", "q_mvar", "qs_mvar", "qz_mvar", "r0_ohm_per_km", "r0x0_max",
    "r0x0_min", "r_ohm", "r_ohm_per_km", "rdss_ohm", "reactive_capability_curve", "rft0_pu",
    "rft_pu", "rtf0_pu", "rtf_pu", "rx", "rx_max", "rx_min", "s_sc_max_mva", "s_sc_min_mva",
    "scaling", "shift_degree", "shift_lv_degree", "shift_mv_degree", "slack", "sn_hv_mva",
    "sn_lv_mva", "sn_mv_mva", "sn_mva", "soc_percent", "step", "step_dependency_table",
    "tap2_neutral", "tap2_pos", "tap_at_star_point", "tap_dependency_table",
    "tap_dependent_impedance", "tap_max", "tap_min", "tap_neutral", "tap_phase_shifter", "tap_pos",
    "tap_step_degree", "tap_step_percent", "to_bus", "va_degree", "vk0_hv_percent",
    "vk0_lv_percent", "vk0_mv_percent", "vk0_percent", "vk_hv_percent", "vk_lv_percent",
    "vk_mv_percent", "vk_percent", "vkr0_percent", "vkr_hv_percent", "vkr_lv_percent",
    "vkr_mv_percent", "vkr_percent", "vm_from_pu", "vm_pu", "vm_to_pu", "vn_hv_kv", "vn_kv",
    "vn_lv_kv", "vn_mv_kv", "voltage_ratio", "x0_ohm_per_km", "x0x_max", "x0x_min", "x_ohm",
    "x_ohm_per_km", "xdss_pu", "xft0_pu", "xft_pu", "xtf0_pu", "xtf_pu", "z_ohm",
];

#[rustfmt::skip]
const READ: &[&str] = &[
    "asymmetric_load", "asymmetric_sgen", "b2b_vsc", "bus", "dcline", "ext_grid", "gen", "impedance",
    "line", "line_dc", "load", "load_dc", "motor", "sgen", "shunt", "shunt_characteristic_table",
    "shunt_dc", "source_dc", "ssc", "storage", "svc", "switch", "tcsc", "trafo", "trafo3w",
    "trafo_characteristic_table", "vsc", "ward", "xward",
];

/// What a column of a table holds for the conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnKind {
    /// Numbers; flags are 0 and 1, blanks NaN.
    Number,
    /// Text.
    Text,
}

/// The tables the conversion reads besides the controllers.
#[must_use]
pub fn tables() -> &'static [&'static str] {
    READ
}

/// How the conversion reads a column; `None` for one it does not read.
#[must_use]
pub fn column_kind(column: &str) -> Option<ColumnKind> {
    if TEXTS.contains(&column) {
        Some(ColumnKind::Text)
    } else {
        NUMBERS.contains(&column).then_some(ColumnKind::Number)
    }
}

/// A table of a network: an index and columns of its length. A shorter column is blank in the
/// rows it lacks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table {
    index: Vec<f64>,
    numbers: BTreeMap<String, Vec<f64>>,
    texts: BTreeMap<String, Vec<Option<String>>>,
    /// Texts in columns of numbers that are none, by column and row.
    odd: BTreeMap<String, Vec<(usize, String)>>,
}

/// A number written as text, NaN for a blank; `None` for other text.
fn number(text: &str) -> Option<f64> {
    match text.trim() {
        "" | "nan" | "NaN" | "None" | "null" | "<NA>" => Some(f64::NAN),
        "True" | "true" => Some(1.0),
        "False" | "false" => Some(0.0),
        other => other.parse().ok(),
    }
}

impl Table {
    /// A table without columns; an index that is no number is NaN, and refused.
    #[must_use]
    pub fn new(index: Vec<f64>) -> Table {
        Table { index, ..Table::default() }
    }

    /// Add a column of numbers: flags as 0 and 1, blanks as NaN.
    #[must_use]
    pub fn numbers(mut self, name: &str, values: Vec<f64>) -> Table {
        self.numbers.insert(name.to_owned(), values);
        self
    }

    /// Add a column of text. Where the conversion reads the column as numbers, so are the
    /// texts, and one that is no number is refused by its row.
    #[must_use]
    pub fn texts(mut self, name: &str, values: Vec<Option<String>>) -> Table {
        if column_kind(name) != Some(ColumnKind::Number) {
            self.texts.insert(name.to_owned(), values);
            return self;
        }
        let mut odd = Vec::new();
        let numbers = values.into_iter().enumerate().map(|(row, text)| {
            let Some(text) = text else { return f64::NAN };
            number(&text).unwrap_or_else(|| {
                odd.push((row, text));
                f64::NAN
            })
        });
        let numbers = numbers.collect();
        self.numbers(name, numbers).with_odd(name, odd)
    }

    fn with_odd(mut self, name: &str, odd: Vec<(usize, String)>) -> Table {
        if !odd.is_empty() {
            self.odd.insert(name.to_owned(), odd);
        }
        self
    }
}

/// A controller of a network. `DiscreteTapControl` becomes a regulator, every other one that
/// moves taps is refused, the rest has no effect on a power flow at given values.
#[derive(Clone, Debug, PartialEq)]
pub struct Controller {
    /// Its index in the controller table.
    pub index: i64,
    /// Whether it is in service.
    pub in_service: bool,
    /// The name of its class.
    pub class: String,
    /// Whether it acts on transformers.
    pub moves_taps: bool,
    /// The table of the transformers it regulates.
    pub element: String,
    /// Their indices; `None` when it does not say.
    pub element_index: Option<Vec<i64>>,
    /// The regulated side, `hv` or `lv`.
    pub side: String,
    /// Lower end of the voltage band.
    pub vm_lower_pu: f64,
    /// Upper end of the voltage band.
    pub vm_upper_pu: f64,
}

/// The tables of a pandapower network.
///
/// ```
/// use gridflow::{Grid, Limits};
/// use gridflow::pandapower::{Network, Options, Table};
///
/// let bus = Table::new(vec![0.0, 1.0]).numbers("vn_kv", vec![0.4, 0.4]);
/// let ext_grid = Table::new(vec![0.0]).numbers("bus", vec![0.0]);
/// let net = Network::new(50.0).table("bus", bus).table("ext_grid", ext_grid);
/// let grid = Grid::from_import(net.to_model(&Options::default())?, &Limits::default())?;
/// # Ok::<(), gridflow::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    frequency_hz: f64,
    tables: BTreeMap<String, Table>,
    controllers: Vec<Controller>,
    /// Lines join buses of different `vn_kv` continuous in volts (CGMES), not refused as
    /// pandapower's implicit ratio of base voltages.
    pub(crate) continuous_lines: bool,
}

impl Network {
    /// A network without tables.
    #[must_use]
    pub fn new(frequency_hz: f64) -> Network {
        Network { frequency_hz, tables: BTreeMap::new(), controllers: Vec::new(), continuous_lines: false }
    }

    /// Add a table.
    #[must_use]
    pub fn table(mut self, name: &str, table: Table) -> Network {
        self.tables.insert(name.to_owned(), table);
        self
    }

    /// Add a controller.
    #[must_use]
    pub fn controller(mut self, controller: Controller) -> Network {
        self.controllers.push(controller);
        self
    }

    /// Read the JSON text `pandapower.to_json` writes (format versions 2 and 3).
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for text that is no pandapower network, an encrypted
    /// one included.
    pub fn from_json(text: &str, limits: &Limits) -> Result<Network, Error> {
        read::network(text, limits)
    }

    /// Convert the network, with the values filled in where the network leaves them open
    /// (see [`crate::Assumption`]).
    ///
    /// # Errors
    /// [`Error::Import`] with every element and value gridflow cannot represent.
    pub fn to_model(&self, options: &Options) -> Result<Imported, Error> {
        convert::convert(self, *options)
    }
}

/// A side of a three-winding transformer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindingSide {
    /// High voltage.
    #[default]
    Hv,
    /// Medium voltage.
    Mv,
    /// Low voltage.
    Lv,
}

/// What the model is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Purpose {
    /// A grid for every calculation: external grids keep their short-circuit power,
    /// `storage` with `max_e_mwh` becomes a battery, and machines whose short-circuit data is
    /// complete feed faults.
    #[default]
    Grid,
    /// The power flow pandapower computes: external grids hold their bus voltage (nearly, as
    /// stiff sources).
    PowerFlow {
        /// Every load takes constant power.
        constant_power: bool,
        /// Where three-winding transformers without a `loss_side` have their iron losses.
        losses: WindingSide,
    },
    /// The short circuit pandapower computes: without loads and tap positions, impedances
    /// corrected as IEC 60909-0 asks for.
    ShortCircuit {
        /// Maximum or minimum currents.
        case: FaultCase,
        /// Tolerance of the voltage in low-voltage grids in percent, 6 or 10.
        lv_tolerance_percent: u8,
    },
}

/// Options of the conversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// Generators keep within `min_q_mvar` and `max_q_mvar`.
    pub enforce_q_lims: bool,
    /// Every `DiscreteTapControl` in service becomes a tap regulator; other controllers that
    /// move taps are refused.
    pub tap_control: bool,
    /// What the model is for.
    pub purpose: Purpose,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique() {
        for list in [NUMBERS, TEXTS, READ, &TABLES] {
            let set: std::collections::BTreeSet<_> = list.iter().collect();
            assert_eq!(set.len(), list.len());
        }
        assert!(TEXTS.iter().all(|t| !NUMBERS.contains(t)));
    }
}

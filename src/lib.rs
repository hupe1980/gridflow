//! Power flow, state estimation, short-circuit currents, hosting capacity, operating
//! envelopes, N-1 contingencies, sensitivities and time simulation for distribution grids in
//! pure Rust: symmetric and unbalanced, radial and meshed, three- and four-wire, from high to
//! low voltage.
//!
//! ```
//! use gridflow::{Grid, Options, Terminal};
//!
//! let grid = Grid::from_json(gridflow::examples::FEEDER)?;
//! let solution = grid.solve(&Options::default())?;
//! println!("{:.4} pu", solution.u_pu(3, Terminal::A).ok_or("missing phase A at node 3")?); // 0.9551 pu
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A [`Grid`] is built from a [`Model`] or read from gridflow's JSON, Power Grid Model input,
//! [`pandapower`] JSON, [`simbench`] CSV, a MATPOWER case ([`Grid::from_matpower`]) or a
//! CGMES model (`Grid::from_cgmes`, with the feature `cim`). It is validated once, every problem
//! reported at once, and solved as often as needed: symmetric or asymmetric, one scenario or a
//! [`Batch`], whose scenarios may also switch branches ([`BranchProfile`]) and change line parameters
//! ([`LineProfile`]). Every node is a set of conductor terminals (a, b, c, n); neutral and
//! earthing are modelled, never assumed. Generators can follow a grid-code
//! [`Control`](model::Control) (cos φ, cos φ(P), Q(U), P(U)); a [`Regulator`] moves a
//! transformer's tap to hold a voltage band ([`Taps`]). [`Grid::estimate`] finds the state
//! that best fits the grid's measurements, [`Grid::estimate_with`] also unmetered tap
//! positions and the error at held-out meters, and [`Grid::estimate_batch_with`] the same
//! over a recorded series, its taps estimated once from every step; [`Grid::short_circuit`] and [`Grid::fault`] give
//! IEC 60909 short-circuit currents; [`Grid::hosting_capacity`] the largest generation or load
//! per node within voltage and loading limits; [`Grid::envelopes`] the import and export
//! power every flexible connection can use at once per forecast step;
//! [`Grid::contingencies`] the grid with each branch out of service in turn;
//! [`Grid::sensitivities`] how voltages and loadings respond to power at each node. A
//! [`Simulation`] steps through time with tap changer delays, batteries and transformer
//! temperatures, the caller's own control running between the steps. A result either converged
//! within the tolerance or is an [`Error`] that says why.
//!
//! # Features
//!
//! None is on by default.
//!
//! - `cim`: read CGMES models (IEC CIM/XML) with `Grid::from_cgmes`; adds the dependencies
//!   cim-kit and quick-xml.
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod batch;
mod carson;
#[cfg(feature = "cim")]
mod cgmes;
mod check;
mod contingency;
mod dense;
mod distance;
mod envelope;
mod error;
mod estimate;
/// Small gridflow JSON models embedded in the crate. Pass one to [`Grid::from_json`](crate::Grid::from_json).
pub mod examples {
    /// A 10 kV feeder with a transformer, a 400 V cable and a 90 kW load.
    pub const FEEDER: &str = include_str!("../examples/feeder.json");
    /// A feeder with voltage, power and current sensors for state estimation.
    pub const MEASURED: &str = include_str!("../examples/measured.json");
    /// A regulated transformer feeding a load and a battery.
    pub const SUBSTATION: &str = include_str!("../examples/substation.json");
}

mod four_wire;
mod hosting;
mod import;
mod ldlt;
mod limits;
mod lu;
mod math;
mod matpower;
pub mod model;
mod network;
pub mod pandapower;
mod pgm;
mod regulate;
mod results;
mod sensitivity;
mod short_circuit;
pub mod simbench;
mod simulation;
mod solve;
mod thermal;
pub mod units;
mod validate;

/// The version of this crate, such as `0.11.0`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use batch::{BatchChunks, BatchSolution};
pub use contingency::{ContingencyOptions, ContingencyTable};
pub use envelope::{EnvelopeOptions, EnvelopeTable};
pub use error::{Attempt, Error, ImportProblem, NotConverged, Problem, SolveMethod, StopReason};
pub use estimate::{
    BadData, Estimate, Estimation, HeldOutErrors, MeasurementTable, Observability, Quantity, TapSelection,
    TapTable,
};
pub use four_wire::FourWire;
pub use hosting::{Direction, HostingOptions, HostingTable, Limit};
pub use import::{Assumption, Imported, Name};
pub use limits::Limits;
pub use model::{
    Cooling, ElementKind, Id, Model, Regulator, ShortCircuitModel, Side, Storage, Terminal, Thermal,
};
pub use num_complex::Complex64;
pub use regulate::{RegulatorState, RegulatorTable};
pub use results::{
    ApplianceTable, BatchFlows, BatchLoadings, BatchNodes, BatchVoltages, BranchTable, ConductorTable,
    ConnectionTable, IslandTable, NodeTable, Solution,
};
pub use sensitivity::{Sensitivities, SensitivityOptions, SitePhase};
pub use short_circuit::{
    Fault, FaultCase, FaultKind, FaultSolution, ShortCircuitOptions, ShortCircuitTable, TerminalSet,
};
pub use simulation::{BatteryTable, Simulation, Step, TapMovement, TemperatureTable};
pub use solve::batch::{Batch, BranchProfile, LineProfile, MeasurementProfile, Profile, SourceProfile};
pub use solve::{Method, Options, Symmetry, Taps};
pub use thermal::ThermalSeries;

use network::{Mode, Topology};
use solve::{Case, Prepared};
use std::sync::{Arc, OnceLock};

/// A converged state with the network (at the final tap positions) and case it belongs to.
pub(crate) struct State {
    pub(crate) prep: Arc<Prepared>,
    pub(crate) case: Case,
    symmetry: Symmetry,
    pub(crate) converged: solve::Converged,
    regulators: RegulatorTable,
}

/// A validated grid, ready to solve.
///
/// Cloning is cheap; the assembled network and its factorisation are built on first use per
/// symmetry and shared by every solve.
#[derive(Clone)]
pub struct Grid {
    inner: Arc<Inner>,
}

struct Inner {
    model: Model,
    topology: Topology,
    symmetric: OnceLock<Result<Arc<Prepared>, Error>>,
    asymmetric: OnceLock<Result<Arc<Prepared>, Error>>,
    estimators: [OnceLock<Result<Arc<estimate::Estimator>, Error>>; 2],
    /// The voltage regulators of a Power Grid Model input, which its batch updates name.
    voltage_regulators: Vec<pgm::VoltageRegulator>,
    /// What an import filled in.
    assumptions: Vec<Assumption>,
    /// The names of imported elements, sorted by id.
    names: Vec<Name>,
}

impl core::fmt::Debug for Grid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Grid").field("elements", &self.inner.model.element_count()).finish_non_exhaustive()
    }
}

impl Grid {
    /// Validate a model.
    ///
    /// # Errors
    /// [`Error::Limit`] above the default element limit; [`Error::Invalid`] with every
    /// problem found.
    pub fn new(model: Model) -> Result<Grid, Error> {
        Grid::with_limits(model, &Limits::default())
    }

    /// Validate a model under the given limits.
    ///
    /// # Errors
    /// As [`Grid::new`].
    pub fn with_limits(model: Model, limits: &Limits) -> Result<Grid, Error> {
        Grid::assemble(model, Vec::new(), Vec::new(), Vec::new(), limits)
    }

    /// Validate an imported model; the grid keeps the import's [`assumptions`](Grid::assumptions).
    ///
    /// ```
    /// use gridflow::{Grid, Limits, pandapower};
    ///
    /// let bus = pandapower::Table::new(vec![0.0]).numbers("vn_kv", vec![0.4]);
    /// let ext_grid = pandapower::Table::new(vec![0.0]).numbers("bus", vec![0.0]);
    /// let net = pandapower::Network::new(50.0).table("bus", bus).table("ext_grid", ext_grid);
    /// let grid = Grid::from_import(net.to_model(&pandapower::Options::default())?, &Limits::default())?;
    /// for a in grid.assumptions() {
    ///     println!("{a}"); // ext_grid 0: short-circuit power is blank; taken as 10 GVA with R/X 0.1 [short_circuit_power]
    /// }
    /// # Ok::<(), gridflow::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`Grid::new`].
    pub fn from_import(imported: Imported, limits: &Limits) -> Result<Grid, Error> {
        let imported = imported.keep_names();
        Grid::assemble(imported.model, Vec::new(), imported.assumptions, imported.names, limits)
    }

    /// The values the import of this grid filled in where its file left them open, table by
    /// table and row by row, then those of [`Grid::four_wire`]; none for a grid read from
    /// gridflow's or Power Grid Model's format and not built four-wire.
    #[must_use]
    pub fn assumptions(&self) -> &[Assumption] {
        &self.inner.assumptions
    }

    /// The names a pandapower or SimBench file gives the grid's elements, sorted by id: by the
    /// format's table and row, each on the element with that row's own id (a three-winding
    /// transformer's on its high-voltage side, a ward's on its load, a DC line's on the
    /// generator at its first bus). Rows without a name or without an element have none; a
    /// grid from gridflow's or Power Grid Model's format has none.
    ///
    /// ```
    /// use gridflow::{Grid, Limits, pandapower};
    ///
    /// let names = |n: &[&str]| n.iter().map(|n| Some(n.to_string())).collect();
    /// let bus = pandapower::Table::new(vec![0.0, 1.0]).numbers("vn_kv", vec![0.4, 0.4]);
    /// let load = pandapower::Table::new(vec![2.0])
    ///     .numbers("bus", vec![1.0]).numbers("p_mw", vec![0.01]).texts("name", names(&["House 7"]));
    /// let ext_grid = pandapower::Table::new(vec![0.0]).numbers("bus", vec![0.0]);
    /// let net = pandapower::Network::new(50.0)
    ///     .table("bus", bus.texts("name", names(&["Station", "Street"])))
    ///     .table("load", load)
    ///     .table("ext_grid", ext_grid);
    /// let grid = Grid::from_import(net.to_model(&pandapower::Options::default())?, &Limits::default())?;
    /// assert_eq!(grid.name(5_000_000_002), Some("House 7"));
    /// assert_eq!(grid.id("bus", "Street"), Some(1));
    /// # Ok::<(), gridflow::Error>(())
    /// ```
    #[must_use]
    pub fn names(&self) -> &[Name] {
        &self.inner.names
    }

    /// The name of the element with this id, `None` for an element without one.
    #[must_use]
    pub fn name(&self, id: Id) -> Option<&str> {
        let names = &self.inner.names;
        names.binary_search_by_key(&id, |n| n.id).ok().and_then(|k| names.get(k)).map(|n| n.name.as_str())
    }

    /// The id of the element of `table` with this name; `None` when no element of the table
    /// has it or several do (pandapower does not keep names unique; [`Grid::names`] lists
    /// them all).
    #[must_use]
    pub fn id(&self, table: &str, name: &str) -> Option<Id> {
        let mut found = self.inner.names.iter().filter(|n| n.table == table && n.name == name);
        let first = found.next()?;
        found.next().is_none().then_some(first.id)
    }

    /// The grid with its low-voltage part four-wire (TN-C-S), as [`FourWire`] describes: phase
    /// and neutral conductors in every node and line at or below 1 kV, earthed at the
    /// substation and the customers. Single-phase loads then raise the neutral, and phase-to-
    /// neutral voltages ([`NodeTable::u_neutral_pu`]) differ from phase-to-earth ones. The grid
    /// keeps its assumptions and adds one per line whose neutral ratio was taken by default.
    ///
    /// # Errors
    /// [`Error::Invalid`] with every problem at once: invalid options, a transformer whose
    /// low-voltage winding has no earthed star point, a ratio for a line that is not converted,
    /// no node at or below 1 kV, and the errors of [`Grid::new`] for the built model (a line
    /// without a length, for one).
    pub fn four_wire(&self, options: &FourWire) -> Result<Grid, Error> {
        let (model, mut added) = four_wire::build(&self.inner.model, options)?;
        for a in &mut added {
            if let Some((index, name)) = a.index.and_then(|i| Some((i, self.name(i)?))) {
                a.message = import::with_name(&a.message, "line", index, name);
            }
        }
        let mut assumptions = self.inner.assumptions.clone();
        assumptions.extend(added);
        // The element count is unchanged: the limits this grid passed still hold.
        let limits = Limits { elements: usize::MAX, ..Limits::default() };
        let names = self.inner.names.clone();
        Grid::assemble(model, self.inner.voltage_regulators.clone(), assumptions, names, &limits)
    }

    fn assemble(
        model: Model,
        voltage_regulators: Vec<pgm::VoltageRegulator>,
        assumptions: Vec<Assumption>,
        names: Vec<Name>,
        limits: &Limits,
    ) -> Result<Grid, Error> {
        Limits::check("elements", limits.elements, model.element_count())?;
        let mut problems = validate::validate(&model);
        if !problems.is_empty() {
            // An imported grid's ids are gridflow's: name the rows they come from (names are
            // sorted by id).
            for p in &mut problems {
                let Some(id) = p.id else { continue };
                let first = names.partition_point(|n| n.id < id);
                let rows: Vec<String> = names
                    .iter()
                    .skip(first)
                    .take_while(|n| n.id == id)
                    .map(|n| format!("{} {}", n.table, n.name))
                    .collect();
                if !rows.is_empty() {
                    p.message = format!("{} ({})", p.message, rows.join(", "));
                }
            }
            return Err(Error::Invalid(problems));
        }
        let topology = Topology::new(&model);
        Ok(Grid {
            inner: Arc::new(Inner {
                model,
                topology,
                symmetric: OnceLock::new(),
                asymmetric: OnceLock::new(),
                estimators: [OnceLock::new(), OnceLock::new()],
                voltage_regulators,
                assumptions,
                names,
            }),
        })
    }

    /// Read gridflow JSON.
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`] or the errors of [`Grid::new`].
    pub fn from_json(text: &str) -> Result<Grid, Error> {
        Grid::from_json_with(text, &Limits::default())
    }

    /// Read gridflow JSON under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_json`].
    pub fn from_json_with(text: &str, limits: &Limits) -> Result<Grid, Error> {
        limits.check_bytes(text)?;
        if !text.trim_start().starts_with('{') {
            return Err(Error::Parse {
                format: "gridflow",
                message: "a gridflow document is a JSON object".into(),
            });
        }
        let model: Model = serde_json::from_str(text)
            .map_err(|e| Error::Parse { format: "gridflow", message: e.to_string() })?;
        Grid::with_limits(model, limits)
    }

    /// Read Power Grid Model input JSON (format version 1.0).
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`], [`Error::Unsupported`] for components or
    /// attributes gridflow does not model, or the errors of [`Grid::new`].
    pub fn from_pgm_json(text: &str) -> Result<Grid, Error> {
        Grid::from_pgm_json_with(text, &Limits::default())
    }

    /// Read Power Grid Model input JSON under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_pgm_json`].
    pub fn from_pgm_json_with(text: &str, limits: &Limits) -> Result<Grid, Error> {
        let (model, voltage_regulators) = pgm::input(text, limits)?;
        Grid::assemble(model, voltage_regulators, Vec::new(), Vec::new(), limits)
    }

    /// Read a pandapower network from the JSON text `pandapower.to_json` writes (format
    /// versions 2 and 3). Node ids are bus indices, every other id is
    /// [`pandapower::element_id`]; [`Grid::names`] keeps the `name` of each row.
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for text that is no pandapower network, an encrypted
    /// one included; [`Error::Import`] with every element and value gridflow cannot represent;
    /// the errors of [`Grid::new`].
    pub fn from_pandapower_json(text: &str) -> Result<Grid, Error> {
        Grid::from_pandapower_json_with(text, &pandapower::Options::default(), &Limits::default())
    }

    /// Read a pandapower network with reactive limits or tap controllers, under the given
    /// limits.
    ///
    /// # Errors
    /// As [`Grid::from_pandapower_json`].
    pub fn from_pandapower_json_with(
        text: &str,
        options: &pandapower::Options,
        limits: &Limits,
    ) -> Result<Grid, Error> {
        let net = pandapower::Network::from_json(text, limits)?;
        Grid::from_import(net.to_model(options)?, limits)
    }

    /// Read a MATPOWER case from the text of its `.m` file (versions 1 and 2). Node ids are bus
    /// numbers; branches and generators are named by their row from 1 (`grid.id("branch", "7")`),
    /// loads and shunts by their bus. The mapping is described in the
    /// [MATPOWER guide](https://hupe1980.github.io/gridflow/docs/matpower/).
    ///
    /// ```
    /// use gridflow::{Grid, Options, Terminal};
    ///
    /// let text = "function mpc = two
    /// mpc.version = '2';
    /// mpc.baseMVA = 100;
    /// mpc.bus = [1 3 0 0 0 0 1 1 0 110 1 1.1 0.9; 2 1 50 10 0 0 1 1 0 110 1 1.1 0.9];
    /// mpc.gen = [1 0 0 300 -300 1.02 100 1 300 0];
    /// mpc.branch = [1 2 0.01 0.05 0.02 100 100 100 0 0 1 -360 360];
    /// ";
    /// let grid = Grid::from_matpower(text)?;
    /// let solution = grid.solve(&Options::default())?;
    /// assert!(solution.u_pu(2, Terminal::A).unwrap() < 1.02);
    /// assert!(grid.id("branch", "1").is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for text that is no case; [`Error::Import`] listing
    /// every short row, non-finite value, unknown bus and negative impedance by table and row;
    /// the errors of [`Grid::new`].
    pub fn from_matpower(text: &str) -> Result<Grid, Error> {
        Grid::from_matpower_with(text, &pandapower::Options::default(), &Limits::default())
    }

    /// Read a MATPOWER case with reactive limits (`enforce_q_lims`, MATPOWER's
    /// `ENFORCE_Q_LIMS`), under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_matpower`].
    pub fn from_matpower_with(
        text: &str,
        options: &pandapower::Options,
        limits: &Limits,
    ) -> Result<Grid, Error> {
        Grid::from_import(matpower::imported(text, *options, limits)?, limits)
    }

    /// Read a CGMES model (IEC CIM, CGMES 2.4.15 or 3.0) from the texts of its CIM/XML
    /// documents: equipment (EQ), steady-state hypothesis (SSH), topology (TP), state
    /// variables (SV) and the boundary set, given together. Elements are named by mRID in a
    /// table named after their CIM class; [`Grid::assumptions`] lists the choices the import
    /// made (the slack of an island without reference priority, steps held under control). See
    /// the [CGMES guide](https://hupe1980.github.io/gridflow/docs/cgmes/).
    ///
    /// ```no_run
    /// use gridflow::{Grid, Options};
    /// let eq = std::fs::read_to_string("model_EQ.xml")?;
    /// let ssh = std::fs::read_to_string("model_SSH.xml")?;
    /// let grid = Grid::from_cgmes(&[&eq, &ssh])?;
    /// let line = grid.id("ACLineSegment", "17086487-56ba-4979-b8de-064025a6b4da");
    /// let solution = grid.solve(&Options::default())?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for text that is no CIM/XML or documents of two
    /// versions; [`Error::Import`] listing every element the import cannot map by class, name
    /// and mRID; the errors of [`Grid::new`].
    #[cfg(feature = "cim")]
    pub fn from_cgmes(documents: &[&str]) -> Result<Grid, Error> {
        Grid::from_cgmes_with(documents, &pandapower::Options::default(), &Limits::default())
    }

    /// Read a CGMES model with reactive limits (`enforce_q_lims`), under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_cgmes`].
    #[cfg(feature = "cim")]
    pub fn from_cgmes_with(
        documents: &[&str],
        options: &pandapower::Options,
        limits: &Limits,
    ) -> Result<Grid, Error> {
        Grid::from_import(cgmes::imported(documents, *options, limits)?, limits)
    }

    /// Read a SimBench grid from pairs of a table's name and the text of its CSV file, such as
    /// `("Node", text)`. [`Grid::id`] gives the ids of its elements by name;
    /// [`Grid::assumptions`] what SimBench leaves open.
    ///
    /// # Errors
    /// [`Error::Limit`]; [`Error::Parse`] for a text that is no table; [`Error::Import`] with
    /// every unknown node or type and every value gridflow cannot represent; the errors of
    /// [`Grid::new`].
    pub fn from_simbench_csv<'a>(
        tables: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Result<Grid, Error> {
        Grid::from_simbench_csv_with(tables, &pandapower::Options::default(), &Limits::default())
    }

    /// Read a SimBench grid with reactive limits, under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_simbench_csv`].
    pub fn from_simbench_csv_with<'a>(
        tables: impl IntoIterator<Item = (&'a str, &'a str)>,
        options: &pandapower::Options,
        limits: &Limits,
    ) -> Result<Grid, Error> {
        let net = simbench::Network::from_csv(tables, limits)?;
        Grid::from_import(net.to_model(options)?, limits)
    }

    /// Read a Power Grid Model batch update dataset for this grid.
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`], or [`Error::Unsupported`] for updates gridflow
    /// cannot batch (the status of a source, the status or limits of a voltage regulator).
    pub fn batch_from_pgm_json(&self, text: &str) -> Result<Batch, Error> {
        pgm::update(text, &self.inner.model, &self.inner.voltage_regulators, &Limits::default())
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.inner.model
    }

    /// The model as gridflow JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.inner.model).unwrap_or_default()
    }

    fn prepared(&self, symmetry: Symmetry) -> Result<Arc<Prepared>, Error> {
        let (cell, mode) = match symmetry.resolve(&self.inner.model) {
            Symmetry::Asymmetric => (&self.inner.asymmetric, Mode::Asymmetric),
            _ => (&self.inner.symmetric, Mode::Symmetric),
        };
        cell.get_or_init(|| {
            network::build(&self.inner.model, &self.inner.topology, mode).map(|n| Arc::new(Prepared::new(n)))
        })
        .clone()
    }

    /// The symmetry of an estimate: `Auto` is asymmetric when the grid needs it or a
    /// measurement names a phase.
    fn estimation_symmetry(&self, symmetry: Symmetry) -> Symmetry {
        let model = &self.inner.model;
        let phased = model.measurements.iter().any(|m| match m {
            model::Measurement::Voltage { terminal, .. }
            | model::Measurement::Power { terminal, .. }
            | model::Measurement::Current { terminal, .. } => terminal.is_some(),
        });
        if symmetry == Symmetry::Auto && phased { Symmetry::Asymmetric } else { symmetry.resolve(model) }
    }

    fn estimator(&self, symmetry: Symmetry) -> Result<Arc<estimate::Estimator>, Error> {
        let (cell, mode) = match symmetry {
            Symmetry::Asymmetric => (&self.inner.estimators[1], Mode::Asymmetric),
            _ => (&self.inner.estimators[0], Mode::Symmetric),
        };
        cell.get_or_init(|| {
            estimate::Estimator::new(&self.inner.model, &self.inner.topology, mode).map(Arc::new)
        })
        .clone()
    }

    /// Estimate the state from the grid's measurements by weighted least squares, with the
    /// scheduled powers of unmeasured loads and generators as pseudo-measurements
    /// ([`Options::pseudo_sigma`]). Generator controls do not apply: an estimate takes powers
    /// as measured or scheduled. A source's voltage magnitude is estimated; its angle is the
    /// reference. The same as [`Grid::estimate_with`] with default [`Estimation`] settings.
    ///
    /// # Errors
    /// [`Error::NotObservable`] when the measurements do not determine the state (no voltage
    /// measurement); [`Error::NotConverged`] with method `wls`; the network errors of
    /// [`Grid::solve`].
    pub fn estimate(&self, options: &Options) -> Result<Estimate, Error> {
        self.estimate_with(&Estimation::default(), options)
    }

    /// Estimate the state with `settings`: which transformer taps to estimate with it and which
    /// measurements to hold out of the fit.
    ///
    /// **Held-out measurements** enter neither the fit, the tap estimate, the objective, the
    /// degrees of freedom nor the bad-data test; [`Estimate::measurements`] reports them
    /// against the estimate ([`MeasurementTable::held_out`]) and [`Estimate::held_out`] gives
    /// their voltage errors in volts: a field comparison against meters the estimate did not
    /// see. A connection whose own power reading is held out falls back to its schedule.
    ///
    /// **Taps** ([`TapSelection::All`] or [`TapSelection::Only`]): the given positions become
    /// priors with half the tap's range as standard deviation (at least one step). Each tap is
    /// a continuous unknown within its range, rounded to the nearest step (Stieners, Numair &
    /// Vanin 2026, arXiv 2612.06052, §2.2.2); [`Estimate::taps`] reports the continuous
    /// estimate, its standard deviation and whether the measurements determine it, and the
    /// other tables are the estimate at the rounded positions (an undetermined tap keeps its
    /// given one). Two-winding transformers with an in-phase tap qualify; phase shifters,
    /// zigzag windings, transformers open on a side and those whose own power or current is
    /// measured do not, and [`TapSelection::All`] skips them.
    ///
    /// # Errors
    /// [`Error::Invalid`] naming each held-out id that is no measurement
    /// (`unknown_measurement`) and each named transformer that does not qualify and why
    /// (`unknown_transformer`, `no_tap`, `phase_shifter`, `zigzag`, `measured_flow`,
    /// `open_side`); [`Error::NotObservable`] when every voltage reading is held out; the
    /// errors of [`Grid::estimate`].
    pub fn estimate_with(&self, settings: &Estimation, options: &Options) -> Result<Estimate, Error> {
        options.check()?;
        let held = settings.held_out_mask(self.model())?;
        let symmetry = self.estimation_symmetry(options.symmetry);
        if settings.taps == TapSelection::None {
            let est = self.estimator(symmetry)?;
            return self.estimate_on(&self.inner.model, &est, symmetry, options, &held);
        }
        let transformers = settings.taps.ids();
        let mode = Grid::estimation_mode(symmetry);
        let model = &self.inner.model;
        let est = estimate::Estimator::with_taps(model, &self.inner.topology, mode, transformers)?;
        let case = Case::base(&est.prep.network, model);
        let values = est.values(model, &case, options.pseudo_sigma, &|_| (None, None), &held);
        let out = est.run(model, &case, &values, options)?;
        let sigmas = est.tap_sigmas(&out.x, &values)?;
        let estimated: Vec<f64> = est.taps().iter().map(|t| out.x[t.var]).collect();
        let table = TapTable::of(est.taps(), &estimated, &sigmas);
        let grid = self.at_taps(&table)?;
        let est = grid.estimator(symmetry)?;
        let mut estimate = grid.estimate_on(grid.model(), &est, symmetry, options, &held)?;
        estimate.taps = table;
        Ok(estimate)
    }

    /// The grid with each transformer of `taps` at its `position`: the positions an estimate
    /// chose ([`Estimate::taps`], [`BatchSolution::estimated_taps`]), to solve or estimate at
    /// them again, for example a long series in chunks. Only `id` and `position` are read.
    ///
    /// # Errors
    /// [`Error::Invalid`] naming each id that is no transformer with a tap in this grid
    /// (`unknown_tap`) and each position outside its range (`tap_out_of_range`).
    pub fn at_taps(&self, taps: &TapTable) -> Result<Grid, Error> {
        let mut model = self.inner.model.clone();
        let mut problems = Vec::new();
        for (&id, &position) in taps.id.iter().zip(&taps.position) {
            match model.transformers.iter_mut().find(|t| t.id == id).and_then(|t| t.tap.as_mut()) {
                Some(tap) if (tap.min.min(tap.max)..=tap.min.max(tap.max)).contains(&position) => {
                    tap.pos = position;
                }
                Some(tap) => problems.push(Problem::new(
                    ElementKind::Transformer,
                    Some(id),
                    Some("tap_pos"),
                    "tap_out_of_range",
                    format!("position {position} is outside its range {}..={}", tap.min, tap.max),
                    "give a position within tap_min and tap_max",
                )),
                None => problems.push(Problem::new(
                    ElementKind::Transformer,
                    Some(id),
                    None,
                    "unknown_tap",
                    "is no transformer with a tap in this grid",
                    "give the id of a transformer with a tap changer",
                )),
            }
        }
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        if model.transformers == self.inner.model.transformers {
            return Ok(self.clone());
        }
        let inner = &self.inner;
        Ok(Grid {
            inner: Arc::new(Inner {
                model,
                topology: inner.topology.clone(),
                symmetric: OnceLock::new(),
                asymmetric: OnceLock::new(),
                estimators: [OnceLock::new(), OnceLock::new()],
                voltage_regulators: inner.voltage_regulators.clone(),
                assumptions: inner.assumptions.clone(),
                names: inner.names.clone(),
            }),
        })
    }

    /// What the grid's measurements leave undetermined, without estimating: sources whose
    /// voltage they do not determine, and the taps of `settings` they do not determine.
    /// Held-out measurements do not count. Judged from the estimate's covariance at its
    /// starting point (Schweppe & Wildes 1970).
    ///
    /// # Errors
    /// As [`Grid::estimate_with`], but an undetermined source is reported, not an error.
    pub fn observability(&self, settings: &Estimation, options: &Options) -> Result<Observability, Error> {
        options.check()?;
        let held = settings.held_out_mask(self.model())?;
        let symmetry = self.estimation_symmetry(options.symmetry);
        let mode = Grid::estimation_mode(symmetry);
        let model = &self.inner.model;
        let transformers = settings.taps.ids();
        let est = estimate::Estimator::with_taps(model, &self.inner.topology, mode, transformers)?;
        let case = Case::base(&est.prep.network, model);
        let values = est.values(model, &case, options.pseudo_sigma, &|_| (None, None), &held);
        let (sources, sigmas) = est.observability(&case, &values, options)?;
        let taps = est
            .taps()
            .iter()
            .zip(sigmas)
            .filter(|(t, s)| s.is_nan() || *s >= t.prior / 2.0)
            .map(|(t, _)| t.id)
            .collect();
        Ok(Observability { sources, taps })
    }

    fn estimation_mode(symmetry: Symmetry) -> Mode {
        if symmetry == Symmetry::Asymmetric { Mode::Asymmetric } else { Mode::Symmetric }
    }

    /// The estimate of `model` (this grid's, or with other tap positions) by `est`.
    fn estimate_on(
        &self,
        model: &Model,
        est: &Arc<estimate::Estimator>,
        symmetry: Symmetry,
        options: &Options,
        held: &[bool],
    ) -> Result<Estimate, Error> {
        let case = Case::base(&est.prep.network, model);
        let values = est.values(model, &case, options.pseudo_sigma, &|_| (None, None), held);
        self.estimate_case(model, est, symmetry, options, &case, values)
    }

    /// The estimate of `case` from `values` on `est`, with its solution and measurement table.
    fn estimate_case(
        &self,
        model: &Model,
        est: &Arc<estimate::Estimator>,
        symmetry: Symmetry,
        options: &Options,
        case: &Case,
        values: estimate::Values,
    ) -> Result<Estimate, Error> {
        let out = est.run(model, case, &values, options)?;
        let solution = Grid::solution_on(
            model,
            &self.inner.topology,
            &est.prep,
            &out.case,
            symmetry,
            options.tolerance,
            out.converged,
            RegulatorTable::default(),
            &[],
        );
        Ok(Estimate {
            solution,
            table: out.table,
            gain: Some(Arc::new(estimate::Gain { estimator: est.clone(), x: out.x, values })),
            measurements: OnceLock::new(),
            objective: out.objective,
            degrees_of_freedom: out.degrees_of_freedom,
            taps: TapTable::default(),
        })
    }

    /// Short-circuit currents by the equivalent voltage source method of IEC 60909-0: at every
    /// energized node (or [`ShortCircuitOptions::nodes`]) and for every fault type, the
    /// initial current `I_k''`, the peak current `i_p` and the thermal equivalent current
    /// `I_th` of the worst faulted phase, maximum or minimum ([`FaultCase`]). Faults are
    /// solved in the conductors as modelled, neutral and earthing included. Three-phase and
    /// two-phase faults alone need no zero-sequence impedance of a line.
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once), an unknown node, or a
    /// node whose fault has no current path; the network errors of [`Grid::solve`] in an
    /// asymmetric solve.
    pub fn short_circuit(&self, options: &ShortCircuitOptions) -> Result<ShortCircuitTable, Error> {
        let zero = options.kinds.iter().any(|k| k.zero_sequence());
        short_circuit::ShortCircuit::new(&self.inner.model, options, zero)?.table()
    }

    /// One fault in detail: the currents into the fault and the grid's tables during it.
    /// [`ShortCircuitOptions::case`] sets the voltage factor and corrections; the nodes and
    /// kinds of the options are not used.
    ///
    /// # Errors
    /// As [`Grid::short_circuit`], and for a node that does not exist, is not energized or
    /// lacks a faulted terminal.
    pub fn fault(&self, fault: &Fault, options: &ShortCircuitOptions) -> Result<FaultSolution, Error> {
        let zero = fault.earth || fault.terminals.contains(model::Terminal::N);
        short_circuit::ShortCircuit::new(&self.inner.model, options, zero)?.fault(fault)
    }

    /// Hosting capacity: per node, the largest added generation or load such that every
    /// phase voltage stays within its band (and its allowed change) and every rated branch
    /// within its loading limit, each capacity a converged power flow (see
    /// [`HostingOptions`]). Inverter controls and tap regulators act as in [`Grid::solve`].
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once); the errors of
    /// [`Grid::solve`] when the base case does not solve; [`Error::Unsupported`] naming the
    /// nodes whose search did not close within its round limit (bounded by construction).
    ///
    /// ```
    /// use gridflow::{Grid, HostingOptions};
    ///
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// let pv = grid.hosting_capacity(&HostingOptions::default())?;
    /// let r = pv.row(3).unwrap();
    /// println!("{:.0} kW, {}", pv.p_w[r] / 1e3, pv.limit[r].as_str());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn hosting_capacity(&self, options: &HostingOptions) -> Result<HostingTable, Error> {
        hosting::hosting_capacity(self, options)
    }

    /// Dynamic operating envelopes: per scenario of a forecast `batch` (`None`: the grid as
    /// given), the largest power every connection can draw (import) or feed in (export) at
    /// once, the same for each, on top of the scenario, with every phase voltage within the
    /// band and every rated branch within its loading limit (see [`EnvelopeTable`]). Exact
    /// power flows include inverter controls and tap regulators. A failed base solve gives
    /// zero with `not_converged`. A solved step with a disconnected selection gives zero
    /// with `unsupplied` and the lowest affected node ID. A supplied step already outside
    /// its limits gives zero with `base_case`. These common dispatches do not guarantee
    /// feasibility for independently chosen powers.
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once) or an invalid batch;
    /// [`Error::Unsupported`] for a search that does not close (bounded by construction); the
    /// errors of [`Grid::solve_batch`].
    ///
    /// ```
    /// use gridflow::{Batch, EnvelopeOptions, Grid, Profile};
    ///
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// // Three forecast steps of the load at node 3.
    /// let forecast = Batch::new(3).load(Profile::new(40).p_w(vec![60e3, 90e3, 120e3]));
    /// let doe = grid.envelopes(Some(&forecast), &EnvelopeOptions::default())?;
    /// for k in 0..doe.len() {
    ///     println!("step {k}: import {:.1} kW, export {:.1} kW", doe.import_w[k] / 1e3, doe.export_w[k] / 1e3);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn envelopes(
        &self,
        batch: Option<&Batch>,
        options: &EnvelopeOptions,
    ) -> Result<EnvelopeTable, Error> {
        envelope::envelopes(self, batch, options)
    }

    /// Contingency analysis (N-1): the grid as given, then each branch out of service on
    /// both sides in turn, each a full power flow on its own topology, summarized per outage
    /// (see [`ContingencyTable`]). Outages are solved in parallel as one batch; an outage that
    /// does not converge is a row with `converged` false and `violated` true, not an error.
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once); [`Error::Limit`] above
    /// the scenario limit; the errors of [`Grid::solve`] that concern the grid's own network.
    ///
    /// ```
    /// use gridflow::{ContingencyOptions, Grid};
    ///
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// let n1 = grid.contingencies(&ContingencyOptions::default())?;
    /// for r in n1.violations() {
    ///     println!("{:?}: {:.3} pu, {} nodes lost", n1.outage[r], n1.u_min_pu[r], n1.nodes_lost[r]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn contingencies(&self, options: &ContingencyOptions) -> Result<ContingencyTable, Error> {
        contingency::contingencies(self, options)
    }

    /// Solve the power flow, with every tap [`Regulator`] choosing its position
    /// ([`Options::taps`]): each round is a converged power flow at given positions, and the
    /// result is the power flow at the positions reported in [`Solution::regulators`].
    ///
    /// # Errors
    /// [`Error::Invalid`] when the network is not solvable as modelled (a floating
    /// conductor, a sequence line without zero-sequence data in an asymmetric solve);
    /// [`Error::Unsupported`] for a matrix line with fewer than three phases or an earthed phase
    /// terminal in a symmetric solve; [`Error::NotConverged`] with every attempt when no method
    /// converged (at any tried tap position); [`Error::Regulation`] when regulators do not
    /// settle within their bound.
    pub fn solve(&self, options: &Options) -> Result<Solution, Error> {
        let s = self.solve_state(options)?;
        Ok(self.solution_of(&s, options.tolerance))
    }

    pub(crate) fn solution_of(&self, s: &State, tolerance: f64) -> Solution {
        self.solution(&s.prep, &s.case, s.symmetry, tolerance, s.converged.clone(), s.regulators.clone())
    }

    /// Sensitivities at the operating point of [`Grid::solve`]: the derivative of every phase
    /// voltage and every branch loading with respect to the active and reactive power consumed
    /// at each site (see [`SensitivityOptions`]) and to the position of each tap. One
    /// factorization of the power-flow Jacobian serves all; inverter controls respond, tap
    /// positions are held.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an unknown node, a node without the phase, a transformer without
    /// a tap, or a single phase with a symmetric solve; the errors of [`Grid::solve`];
    /// [`Error::Limit`] when the matrices would exceed 10⁸ entries (choose fewer nodes or
    /// transformers); [`Error::Unsupported`] when
    /// the Jacobian at the operating point is singular (the voltage-collapse point).
    ///
    /// ```
    /// use gridflow::{Grid, SensitivityOptions, Terminal};
    ///
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// let s = grid.sensitivities(&SensitivityOptions::default())?;
    /// let (c, r) = (s.column(3, None).unwrap(), s.row(3, Terminal::A).unwrap());
    /// println!("{:.2} V per kW", -1e3 * s.du_dp[c * s.rows() + r]); // feed-in raises the voltage
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sensitivities(&self, options: &SensitivityOptions) -> Result<Sensitivities, Error> {
        sensitivity::sensitivities(self, options)
    }

    /// How far each node (in the order of [`Model::nodes`]) is from the nearest source, or from
    /// the node `from`: the shortest way over closed lines with a [`length`](model::Line::length).
    /// Links and transformers have none. `None` where no such way leads.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an unknown node.
    ///
    /// ```
    /// use gridflow::{Grid, units::m};
    ///
    /// let mut model = Grid::from_json(gridflow::examples::FEEDER)?.model().clone();
    /// model.lines[0].length = Some(m(300.0));
    /// let distances = Grid::new(model)?.distances(None)?;
    /// assert_eq!(distances, [Some(m(0.0)), Some(m(0.0)), Some(m(300.0))]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn distances(&self, from: Option<Id>) -> Result<Vec<Option<units::Meters>>, Error> {
        distance::distances(self, from)
    }

    /// A simulation over time that starts from this grid: tap positions and states of charge
    /// as given, transformers in the steady state of their first step. See [`Simulation`].
    ///
    /// [`Taps::Band`] moves taps after their regulators' delays, [`Taps::Hold`] keeps them.
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options; [`Error::Unsupported`] for the other tap
    /// strategies; the errors of [`Grid::solve`] that concern the grid's own network.
    pub fn simulation(&self, options: &Options) -> Result<Simulation, Error> {
        Simulation::new(self, options)
    }

    /// The converged state of [`Grid::solve`] with the network and case it belongs to.
    pub(crate) fn solve_state(&self, options: &Options) -> Result<State, Error> {
        options.check()?;
        let model = &self.inner.model;
        let symmetry = options.symmetry.resolve(model);
        let mut prep = self.prepared(symmetry)?;
        let mut case = Case::base(&prep.network, model);
        let Some(search) = regulate::Search::new(model, options.taps) else {
            let converged = solve::run(&prep, &case, options)?;
            let regulators = if model.regulators.is_empty() {
                RegulatorTable::default()
            } else {
                regulate::Search::held(model, &prep.network, &case.fixed, &converged.v)
            };
            return Ok(State { prep, case, symmetry, converged, regulators });
        };
        let mut state = search.start();
        loop {
            let converged = match state.recall() {
                Some(c) => c.clone(),
                None => solve::run(&prep, &case, options)?,
            };
            let u = search.measure(&prep.network, &case.fixed, &converged.v);
            state.remember(&converged);
            if let regulate::Next::Done = search.advance(&mut state, &u)? {
                let regulators = regulate::Search::table(model, Some(&search), Some(&state), &u);
                return Ok(State { prep, case, symmetry, converged, regulators });
            }
            prep = self.prepared_at(symmetry, &search, &state)?;
            case = Case::base(&prep.network, model);
        }
    }

    /// The network with the taps of `state`.
    fn prepared_at(
        &self,
        symmetry: Symmetry,
        search: &regulate::Search,
        state: &regulate::State,
    ) -> Result<Arc<Prepared>, Error> {
        if search.at_start(state) {
            return self.prepared(symmetry);
        }
        let mut model = self.inner.model.clone();
        for (t, position) in search.positions(state) {
            if let Some(tap) = model.transformers.get_mut(t).and_then(|t| t.tap.as_mut()) {
                tap.pos = position;
            }
        }
        let symmetric = symmetry.resolve(&model) != Symmetry::Asymmetric;
        self.network_of(&model, symmetric).map(|n| Arc::new(Prepared::new(n)))
    }

    /// The network of `model`, this grid's with other tap positions.
    pub(crate) fn network_of(&self, model: &Model, symmetric: bool) -> Result<network::Network, Error> {
        let mode = if symmetric { Mode::Symmetric } else { Mode::Asymmetric };
        network::build(model, &self.inner.topology, mode)
    }

    fn solution(
        &self,
        prep: &Prepared,
        case: &Case,
        symmetry: Symmetry,
        tolerance: f64,
        c: solve::Converged,
        regulators: RegulatorTable,
    ) -> Solution {
        Grid::solution_on(
            &self.inner.model,
            &self.inner.topology,
            prep,
            case,
            symmetry,
            tolerance,
            c,
            regulators,
            &[],
        )
    }

    /// The solution of a converged state of `prep`, built from `model` and `topology`;
    /// `unchecked` marks the free pins the island table leaves out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solution_on(
        model: &Model,
        topology: &Topology,
        prep: &Prepared,
        case: &Case,
        symmetry: Symmetry,
        tolerance: f64,
        c: solve::Converged,
        regulators: RegulatorTable,
        unchecked: &[bool],
    ) -> Solution {
        let t = results::tables(&prep.network, model, topology, case, &c.v);
        let islands = check::islands(&prep.network, model, topology, &t.balance, unchecked);
        Solution {
            symmetry,
            method: c.method,
            iterations: c.iterations,
            residuals: c.residuals,
            tolerance,
            nodes: t.nodes,
            branches: t.branches,
            conductors: t.conductors,
            appliances: t.appliances,
            connections: t.connections,
            regulators,
            islands,
            losses: t.losses,
            lookup: results::Lookup::default(),
        }
    }
}

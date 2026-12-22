//! State estimation: weighted least squares with the network equations as constraints.
//!
//! The unknowns are the free pin voltages, the current of every load and generator phase
//! connection, and the voltage magnitude of every source (its angle is the reference). The
//! network equations, Kirchhoff's current law at every free pin, are linear in these unknowns
//! and enter as exact equality constraints; measurements and the pseudo-measurements of
//! unmetered connections enter the objective `J(x) = Σ (z_i − h_i(x))²/σ_i²` (Schweppe &
//! Wildes 1970, IEEE TPAS 89(1); the branch-current and connection-current formulation of
//! distribution estimation: Baran & Kelley 1995, IEEE TPWRS 10(1), and Lu, Teng & Liu 1995,
//! IEEE TPWRS 10(1)).
//!
//! Each Gauss–Newton step solves the Lagrangian (KKT) system
//! `[[HᵀWH, Cᵀ], [C, 0]]·[Δx; λ] = [HᵀW·r; −C·x]`, with the constraint rows scaled to the
//! size of the gain matrix (Aschmoneit, Peterson & Adrian 1977, PICA; Abur & Gómez Expósito
//! 2004, *Power System State Estimation*, ch. 3), and steps are damped by backtracking on `J`
//! (Armijo, factor ½; Dennis & Schnabel 1996, §6.3). The start is the power flow of the
//! measured or else scheduled powers, solved to a loose tolerance. The system is factorised
//! as a block `LDLᵀ` in an order from the admittance pattern, each pin's voltage pivoted
//! together with its Kirchhoff multipliers (`ldlt::Symmetric`); the factorisation is kept
//! while the steps contract fast (the chord method; Kelley 1995, *Iterative Methods for Linear
//! and Nonlinear Equations*, ch. 5), and each step is solved to a forcing term (inexact Newton;
//! Dembo, Eisenstat & Steihaug 1982). The normalized residual of measurement
//! `i` is `r_i/√Ω_ii` with `Ω = R − H·E·Hᵀ`, `E` the state block of the inverse KKT matrix
//! (Handschin, Schweppe, Kohlas & Fiechter 1975, IEEE TPAS 94(2); Abur & Gómez Expósito 2004,
//! ch. 5); `Ω_ii = 0` marks a critical measurement, whose error cannot be detected.
//!
//! Transformer tap positions can be extra unknowns, one continuous position each with a prior
//! at the given position, bounded and rounded at the end (Stieners, Numair & Vanin 2026,
//! arXiv 2612.06052, §2.2.2). The Kirchhoff constraints then depend on the positions, so steps
//! backtrack on the ℓ₁ merit `J + μ·‖c‖₁` instead of `J` (sequential quadratic programming;
//! Nocedal & Wright 2006, §15.4, §18.3), see `taps`.

mod chi2;
mod forms;
mod series;
mod taps;

pub(crate) use series::{cholesky, cholesky_solve, inverse};

pub use taps::TapTable;

use crate::error::{Attempt, Error, NotConverged, Problem, SolveMethod, StopReason};
use crate::ldlt::{Ldlt, Slots, Symmetric};
use crate::lu::{Factor, Pattern};
use crate::math;
use crate::model::{Connection, ElementKind, Id, Measurement, Model, Side, Terminal};
use crate::network::{self, IdMap, Mode, Network, Pin, Port, S_BASE, Topology};
use crate::results::Solution;
use crate::solve::{Case, Options, Prepared, load_current, pin_voltage};
use core::f64::consts::PI;
use forms::{Form, Lin};
use num_complex::Complex64 as C;
use std::sync::{Arc, OnceLock};

/// What a row of the measurement table measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantity {
    /// Voltage magnitude, phase to neutral or to earth (V).
    U,
    /// Voltage magnitude line to line, from the row's phase to the next (V).
    Ull,
    /// Voltage angle (rad).
    Angle,
    /// Active power (W).
    P,
    /// Reactive power (var).
    Q,
    /// Current magnitude (A).
    I,
}

impl Quantity {
    /// Whether it is a voltage magnitude, on either reference.
    pub(crate) const fn is_voltage(self) -> bool {
        matches!(self, Quantity::U | Quantity::Ull)
    }

    /// `u`, `u_ll`, `angle`, `p`, `q` or `i`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Quantity::U => "u",
            Quantity::Ull => "u_ll",
            Quantity::Angle => "angle",
            Quantity::P => "p",
            Quantity::Q => "q",
            Quantity::I => "i",
        }
    }
}

impl core::fmt::Display for Quantity {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Measurements against the estimate: one row per measured quantity and phase. A balanced
/// measurement in an asymmetric estimate has one row per phase.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasurementTable {
    /// Measurement id.
    pub id: Vec<Id>,
    /// What is measured.
    pub quantity: Vec<Quantity>,
    /// The phase, or `None` for a balanced or total value.
    pub terminal: Vec<Option<Terminal>>,
    /// Measured value (V, rad, W, var or A).
    pub measured: Vec<f64>,
    /// The value at the estimate.
    pub estimated: Vec<f64>,
    /// Standard deviation of the measurement.
    pub sigma: Vec<f64>,
    /// `measured − estimated`.
    pub residual: Vec<f64>,
    /// Residual over its own standard deviation; NaN for a critical measurement (one whose
    /// error no other measurement can reveal) and for a row out of the fit. The largest above
    /// about 3 points to a bad measurement.
    pub normalized: Vec<f64>,
    /// Whether the row was held out of the fit ([`Estimation::held_out`]): reported against
    /// the estimate, never fitted. A missing reading has `measured` NaN and is not held out.
    pub held_out: Vec<bool>,
}

impl MeasurementTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
    /// The errors of the held-out voltage readings ([`HeldOutErrors`]).
    #[must_use]
    pub fn held_out_errors(&self) -> HeldOutErrors {
        HeldOutErrors::of(self)
    }
    /// The row with the largest normalized residual, if any is finite.
    #[must_use]
    pub fn worst(&self) -> Option<usize> {
        (0..self.len())
            .filter(|&k| self.normalized[k].is_finite())
            .max_by(|&a, &b| self.normalized[a].abs().total_cmp(&self.normalized[b].abs()))
    }
}

/// An estimated state.
#[derive(Clone, Debug)]
pub struct Estimate {
    pub(crate) solution: Solution,
    /// The table without normalized residuals, and the gain factor that yields them.
    pub(crate) table: MeasurementTable,
    pub(crate) gain: Option<Arc<Gain>>,
    pub(crate) measurements: OnceLock<MeasurementTable>,
    pub(crate) objective: f64,
    pub(crate) degrees_of_freedom: usize,
    pub(crate) taps: TapTable,
}

/// What the measurements leave undetermined, found without estimating.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Observability {
    /// Sources whose voltage magnitude the measurements do not determine.
    pub sources: Vec<Id>,
    /// Transformers whose tap the measurements do not determine (see [`TapTable::observable`]).
    pub taps: Vec<Id>,
}

impl Observability {
    /// Whether everything asked about is determined.
    #[must_use]
    pub fn is_observable(&self) -> bool {
        self.sources.is_empty() && self.taps.is_empty()
    }
}

/// Which transformer taps an estimate solves for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TapSelection {
    /// None: taps stay at their given positions.
    #[default]
    None,
    /// Every transformer whose tap can be estimated.
    All,
    /// These transformers; one that cannot be estimated is refused with the reason.
    Only(Vec<Id>),
}

impl TapSelection {
    /// The transformers as `Estimator::with_taps` takes them: `None` for every qualifying one.
    pub(crate) fn ids(&self) -> Option<&[Id]> {
        match self {
            TapSelection::None => Some(&[]),
            TapSelection::All => None,
            TapSelection::Only(ids) => Some(ids),
        }
    }
}

/// What an estimate solves for beyond the state, and which readings it holds out.
///
/// ```
/// use gridflow::{Estimation, TapSelection};
/// let settings = Estimation::default().taps(TapSelection::All).held_out(vec![52, 53]);
/// assert_eq!(settings.held_out, [52, 53]);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Estimation {
    /// Transformer taps to estimate with the state.
    pub taps: TapSelection,
    /// Measurement ids held out of the fit: reported with their residuals against the
    /// estimate ([`MeasurementTable::held_out`], [`HeldOutErrors`]), never fitted. Every
    /// phase of a sensor with that id is held out.
    pub held_out: Vec<Id>,
}

impl Estimation {
    /// Estimate these taps.
    #[must_use]
    pub fn taps(mut self, taps: TapSelection) -> Estimation {
        self.taps = taps;
        self
    }
    /// Hold these measurements out of the fit.
    #[must_use]
    pub fn held_out(mut self, ids: Vec<Id>) -> Estimation {
        self.held_out = ids;
        self
    }
    /// Per measurement of `model`: whether it is held out. Refuses ids that are no
    /// measurement of the model, naming each.
    pub(crate) fn held_out_mask(&self, model: &Model) -> Result<Vec<bool>, Error> {
        if self.held_out.is_empty() {
            return Ok(Vec::new());
        }
        let wanted: std::collections::BTreeSet<Id> = self.held_out.iter().copied().collect();
        let mask: Vec<bool> = model.measurements.iter().map(|m| wanted.contains(&m.id())).collect();
        let known: std::collections::BTreeSet<Id> = model.measurements.iter().map(Measurement::id).collect();
        let unknown: Vec<Problem> = wanted
            .iter()
            .filter(|id| !known.contains(id))
            .map(|&id| {
                Problem::new(
                    ElementKind::Measurement,
                    Some(id),
                    Some("held_out"),
                    "unknown_measurement",
                    "is not a measurement of this grid, so it cannot be held out",
                    "hold out the id of a measurement in the grid's measurements",
                )
            })
            .collect();
        if unknown.is_empty() { Ok(mask) } else { Err(Error::Invalid(unknown)) }
    }
}

/// The errors of an estimate at the voltage readings it held out, in volts: the field
/// comparison of an estimator against meters it did not see. Mean absolute, root-mean-square
/// and largest absolute error, the metrics of Banaei et al. 2026 (arXiv 2609.29315, §5),
/// over held-out voltage-magnitude rows with a reading; each on the reading's own reference
/// (phase to neutral where the node has a neutral, else phase to earth). NaN when `count` is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeldOutErrors {
    /// Held-out voltage readings compared.
    pub count: usize,
    /// Mean absolute error (V).
    pub mean_abs_v: f64,
    /// Root-mean-square error (V).
    pub rms_v: f64,
    /// Largest absolute error (V).
    pub max_abs_v: f64,
}

impl Default for HeldOutErrors {
    fn default() -> HeldOutErrors {
        HeldOutErrors { count: 0, mean_abs_v: f64::NAN, rms_v: f64::NAN, max_abs_v: f64::NAN }
    }
}

impl HeldOutErrors {
    pub(crate) fn of(table: &MeasurementTable) -> HeldOutErrors {
        let errors: Vec<f64> = (0..table.len())
            .filter(|&k| table.held_out[k] && table.quantity[k].is_voltage() && table.residual[k].is_finite())
            .map(|k| table.residual[k].abs())
            .collect();
        if errors.is_empty() {
            return HeldOutErrors::default();
        }
        let n = errors.len() as f64;
        HeldOutErrors {
            count: errors.len(),
            mean_abs_v: errors.iter().sum::<f64>() / n,
            rms_v: (errors.iter().map(|e| e * e).sum::<f64>() / n).sqrt(),
            max_abs_v: errors.iter().copied().fold(0.0, f64::max),
        }
    }
}

/// The bad-data tests of an estimate, at a confidence: the χ² test of the objective and the
/// largest normalized residual (Abur & Gómez Expósito 2004, *Power System State Estimation*,
/// §5.4 and §5.7). Nothing is removed: which measurement to drop is the caller's decision.
#[derive(Clone, Debug, PartialEq)]
pub struct BadData {
    /// The objective `J`.
    pub objective: f64,
    /// Its degrees of freedom.
    pub degrees_of_freedom: usize,
    /// The χ² quantile `J` stays below at the confidence without bad data; NaN without
    /// redundancy.
    pub threshold: f64,
    /// Whether `J` exceeds the threshold.
    pub detected: bool,
    /// The measurement table's row with the largest normalized residual, and that residual.
    pub worst: Option<(usize, f64)>,
}

impl Estimate {
    /// The estimated taps ([`Estimation::taps`]); empty for an estimate at given taps.
    #[must_use]
    pub fn taps(&self) -> &TapTable {
        &self.taps
    }
    /// The errors at the held-out voltage readings ([`Estimation::held_out`]), in volts.
    #[must_use]
    pub fn held_out(&self) -> HeldOutErrors {
        HeldOutErrors::of(&self.table)
    }
    /// The χ² test of `J` at `confidence` (e.g. 0.99) and the largest normalized residual.
    /// A detection points at the worst row; the caller decides what to drop and estimates
    /// again.
    #[must_use]
    pub fn bad_data(&self, confidence: f64) -> BadData {
        let threshold = chi2::quantile(self.degrees_of_freedom, confidence);
        let table = self.measurements();
        BadData {
            objective: self.objective,
            degrees_of_freedom: self.degrees_of_freedom,
            threshold,
            detected: self.objective > threshold,
            worst: table.worst().map(|k| (k, table.normalized[k])),
        }
    }
    /// The estimated state as power-flow tables: voltages, flows, appliance powers.
    #[must_use]
    pub fn solution(&self) -> &Solution {
        &self.solution
    }
    /// Measurements against the estimate, with their residuals. The normalized residuals
    /// take one solve per measurement and are computed on the first call.
    #[must_use]
    pub fn measurements(&self) -> &MeasurementTable {
        self.measurements.get_or_init(|| {
            let mut table = self.table.clone();
            if let Some(gain) = &self.gain {
                table.normalized = gain.normalized(&table.residual);
            }
            table
        })
    }
    /// The weighted sum of squared residuals `J`, pseudo-measurements included. Without bad
    /// data it follows a χ² distribution with [`Estimate::degrees_of_freedom`] degrees.
    #[must_use]
    pub fn objective(&self) -> f64 {
        self.objective
    }
    /// Measured quantities (pseudo-measurements included) minus the unknowns the network
    /// equations leave free: the redundancy of the measurement set.
    #[must_use]
    pub fn degrees_of_freedom(&self) -> usize {
        self.degrees_of_freedom
    }
}

/// Where a row's measured value comes from.
#[derive(Clone, Copy, Debug)]
enum Origin {
    /// A measurement of the model: its index, the quantity, and the measured value's shift
    /// (the phase displacement of a balanced angle).
    Measured { index: usize, quantity: Quantity, terminal: Option<Terminal>, unit: f64, shift: f64 },
    /// The scheduled power of a connection without a power measurement.
    Pseudo { injection: usize, imag: bool },
    /// The negative-sequence EMF of a source, expected near zero.
    Unbalance,
    /// The prior of an estimated tap at its given position.
    TapPrior { tap: usize },
}

#[derive(Clone, Debug)]
struct Row {
    /// Unknowns the row reads, sorted.
    vars: Vec<usize>,
    form: Form,
    /// Multiplier of the form (sign, three phases of a symmetric total).
    factor: f64,
    origin: Origin,
}

/// Measured values of a case: one value, one standard deviation and whether the row is in the
/// fit, per row (per unit). A row out of the fit (a held-out or missing reading, or the
/// schedule of a connection whose own reading is in the fit) has weight zero: it enters
/// neither `J`, the Gauss–Newton system, the degrees of freedom nor the bad-data test
/// (Abur & Gómez Expósito 2004, *Power System State Estimation*, §2.6: a measurement enters
/// the WLS problem through its weight alone).
#[derive(Clone)]
pub(crate) struct Values {
    z: Vec<f64>,
    sigma: Vec<f64>,
    on: Vec<bool>,
}

/// A measured value supplied per estimate: `None` keeps the model's value, `Some(NaN)` is a
/// missing reading.
pub(crate) type Reading = Option<f64>;

/// The estimator of a grid in one mode: unknowns, measurement rows, constraints and the KKT
/// pattern, built once.
pub(crate) struct Estimator {
    /// The network without controls (an estimate takes generator powers as measured or
    /// scheduled), with its admittance factorisation for the starting power flow.
    pub prep: std::sync::Arc<Prepared>,
    n: usize,
    free: usize,
    rows: Vec<Row>,
    /// Runs of consecutive rows that read the same unknowns (a connection's P and Q), as
    /// boundaries into `rows`: one run's gain entries are summed before they are stored.
    runs: Vec<usize>,
    /// Constraint terms: (complex row = free pin, unknown, coefficient).
    kcl: Vec<(usize, usize, C)>,
    /// Unknown of each source's magnitude, with its fixed pins.
    sources: Vec<Emf>,
    /// Entries of the lower triangle of the Lagrangian matrix, and the LU pattern of the whole
    /// matrix, ordered on first use (normalized residuals, or a step the `LDLᵀ` cannot refine).
    entries: Vec<(usize, usize)>,
    pattern: OnceLock<Result<Pattern, Error>>,
    /// The same pattern for the block `LDLᵀ` of the Gauss–Newton steps.
    symmetric: Option<Symmetric>,
    /// Whether some energized node has a voltage magnitude measurement.
    voltage_measured: bool,
    /// Connections measured alone: (injection, P row, Q row, row factor). The starting power
    /// flow takes their measured powers.
    metered: Vec<(usize, usize, Option<usize>, f64)>,
    /// (schedule row, reading row) of connections measured alone: a schedule is in the fit
    /// only while none of its readings is.
    cover: Vec<(usize, usize)>,
    /// Generators that hold a voltage and whose reactive power is not measured: (appliance,
    /// id).
    unmetered_holds: Vec<(usize, Id)>,
    /// Estimated taps, their prior rows and their Kirchhoff terms.
    taps: Vec<taps::TapVar>,
    tap_rows: Vec<usize>,
    tap_terms: Vec<taps::TapTerm>,
}

/// The unknowns' layout while building.
struct Layout<'a> {
    net: &'a Network,
    free: usize,
    /// Unknown of the source magnitude per fixed pin.
    /// Per fixed pin: the unknowns of its source and their coefficients.
    fixed_terms: Vec<Lin>,
}

impl Layout<'_> {
    fn pin(&self, p: Pin) -> Lin {
        match p {
            Pin::Free(i) => vec![(2 * i, C::new(1.0, 0.0)), (2 * i + 1, C::new(0.0, 1.0))],
            Pin::Fixed(f) => self.fixed_terms.get(f).cloned().unwrap_or_default(),
            Pin::Earth | Pin::Open => Vec::new(),
        }
    }
    fn current(&self, j: usize) -> Lin {
        let v = 2 * self.free + 2 * j;
        vec![(v, C::new(1.0, 0.0)), (v + 1, C::new(0.0, 1.0))]
    }
    fn across(&self, j: usize) -> Lin {
        let inj = &self.net.injections[j];
        let mut a = self.pin(inj.from);
        a.extend(self.pin(inj.to).into_iter().map(|(v, c)| (v, -c)));
        a
    }
    /// Current into stamp `k` at its pin `row`.
    fn stamp_current(&self, k: usize, row: usize) -> Lin {
        let s = &self.net.stamps[k];
        let mut out = Lin::new();
        for (l, &p) in s.pins.iter().enumerate() {
            let y = s.y.get(row, l);
            if y != C::new(0.0, 0.0) {
                out.extend(self.pin(p).into_iter().map(|(v, c)| (v, c * y)));
            }
        }
        out
    }
}

/// The pivot blocks of the Lagrangian system in elimination order, from the fill-reducing
/// order of the free pins (unknowns: voltage of pin `p` at `2p`, current of connection `j` at
/// `2(free + j)`, source unknowns from `2(free + injections)` to `n`, multipliers of pin `p`
/// at `n + 2p`). Per pin, the currents of the connections first eliminated there, two
/// connections to a block, then one block of its voltage and its multipliers; connections at
/// no free pin first, the source unknowns, which couple to every source pin, last. The blocks
/// follow the admittance pattern, so the fill is that of the admittance matrix's factor, block
/// by block (George & Liu 1981, *Computer Solution of Large Sparse Positive Definite
/// Systems*, ch. 6, ordering by a quotient graph), and no minimum-degree ordering of the
/// larger system is needed.
///
/// A pin's voltage and multipliers share a pivot: Kirchhoff's law binds the voltage through
/// the pin's own admittance, so the block is invertible even at a junction, where the voltage
/// has no gain of its own.
///
/// An estimated tap (`taps`: its unknown and the free pins of its transformer) is eliminated
/// just before the first of its pins: it couples only to the transformer's pins, which the
/// stamp already couples, so it adds no fill; its prior keeps the pivot invertible.
fn kkt_blocks(net: &Network, pins: &[usize], n: usize, taps: &[(usize, Vec<usize>)]) -> Vec<Slots> {
    let free = net.free_base.len();
    let mut at = vec![usize::MAX; free];
    for (k, &p) in pins.iter().enumerate() {
        if let Some(slot) = at.get_mut(p) {
            *slot = k;
        }
    }
    let pair = |u: usize| [Some(u), Some(u + 1)];
    let currents = |js: &[usize], blocks: &mut Vec<Slots>| {
        for two in js.chunks(2) {
            let [a, b] = pair(2 * (free + two[0]));
            let [c, d] = two.get(1).map_or([None, None], |&j| pair(2 * (free + j)));
            blocks.push([a, b, c, d]);
        }
    };
    let mut first: Vec<Vec<usize>> = vec![Vec::new(); free];
    let mut orphans = Vec::new();
    for (j, inj) in net.injections.iter().enumerate() {
        let home = [inj.from, inj.to]
            .into_iter()
            .filter_map(|pin| if let Pin::Free(p) = pin { at.get(p).copied() } else { None })
            .min();
        match home {
            Some(k) if k < free => first[pins[k]].push(j),
            _ => orphans.push(j),
        }
    }
    let mut tapped: Vec<Vec<usize>> = vec![Vec::new(); free];
    for (var, own) in taps {
        if let Some(k) = own.iter().filter_map(|&p| at.get(p).copied()).filter(|&k| k < free).min() {
            tapped[pins[k]].push(*var);
        }
    }
    let singles = |vars: &[usize], blocks: &mut Vec<Slots>| {
        for four in vars.chunks(4) {
            let mut block = [None; 4];
            for (slot, &u) in block.iter_mut().zip(four) {
                *slot = Some(u);
            }
            blocks.push(block);
        }
    };
    let mut blocks = Vec::with_capacity(free + net.injections.len() / 2 + 2);
    currents(&orphans, &mut blocks);
    for &p in pins.iter().filter(|&&p| p < free) {
        singles(&tapped[p], &mut blocks);
        currents(&first[p], &mut blocks);
        let [a, b] = pair(2 * p);
        let [c, d] = pair(n + 2 * p);
        blocks.push([a, b, c, d]);
    }
    // The source unknowns, which couple to every source pin, and taps at no free pin, last.
    let mut placed = vec![false; n];
    for &v in tapped.iter().flatten() {
        placed[v] = true;
    }
    let rest: Vec<usize> = (2 * (free + net.injections.len())..n).filter(|&v| !placed[v]).collect();
    singles(&rest, &mut blocks);
    blocks
}

fn terminal_matches(symmetric: bool, port: Terminal, wanted: Option<Terminal>) -> bool {
    match wanted {
        None => true,
        Some(t) if symmetric => t != Terminal::N && port == Terminal::A,
        Some(t) => port == t,
    }
}

fn phase_shift(t: Terminal) -> f64 {
    -2.0 * PI / 3.0 * t.phase_index().unwrap_or(0) as f64
}

impl Estimator {
    pub fn new(model: &Model, topology: &Topology, mode: Mode) -> Result<Estimator, Error> {
        Estimator::with_taps(model, topology, mode, Some(&[]))
    }

    /// The estimator with the taps of transformers `wanted` as unknowns (`None`: every
    /// transformer whose tap can be estimated).
    pub fn with_taps(
        model: &Model,
        topology: &Topology,
        mode: Mode,
        wanted: Option<&[Id]>,
    ) -> Result<Estimator, Error> {
        let mut net = network::build(model, topology, mode)?;
        net.controls.clear();
        let holds = core::mem::take(&mut net.holds);
        let prep = Arc::new(Prepared::new(net));
        let net = &prep.network;
        let symmetric = net.symmetric;
        let free = net.free_base.len();
        let ninj = net.injections.len();
        // Per source: its magnitude, and in an asymmetric estimate negative- and zero-sequence
        // EMFs.
        let mut fixed_terms = vec![Lin::new(); net.fixed.len()];
        let mut sources = Vec::new();
        let mut next = 2 * free + 2 * ninj;
        for a in net.appliances.iter().filter(|a| a.kind == ElementKind::Source && a.stamp.is_some()) {
            let emf = Emf {
                id: a.id,
                fixed: a.fixed.clone(),
                magnitude: next,
                negative: (!symmetric).then_some(next + 1),
            };
            next += if symmetric { 1 } else { 5 };
            for (k, f) in a.fixed.clone().enumerate() {
                let e = net.fixed[f];
                fixed_terms[f].push((emf.magnitude, e));
                if let Some(v) = emf.negative {
                    for (s, phasor) in
                        [(0, emf.sequence(&net.fixed, k, 2)), (2, emf.sequence(&net.fixed, k, 0))]
                    {
                        fixed_terms[f].extend([(v + s, phasor), (v + s + 1, phasor * C::new(0.0, 1.0))]);
                    }
                }
            }
            sources.push(emf);
        }
        let selected = taps::select(model, net, wanted).map_err(Error::Invalid)?;
        let layout = Layout { net, free, fixed_terms };
        let mut tap_vars = Vec::with_capacity(selected.len());
        let mut tap_terms = Vec::new();
        for (tap, &k) in selected.iter().enumerate() {
            let (v, terms) = taps::terms(model, net, k, next + tap, tap, &|p| layout.pin(p));
            tap_vars.push(v);
            tap_terms.extend(terms);
        }
        let n = next + tap_vars.len();

        let appliance: IdMap<Id, usize> = net.appliances.iter().enumerate().map(|(k, a)| (a.id, k)).collect();
        let line: IdMap<Id, usize> = model.lines.iter().enumerate().map(|(k, l)| (l.id, k)).collect();
        let transformer: IdMap<Id, usize> =
            model.transformers.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
        let base_of = |node: Id| {
            topology
                .index
                .get(&node)
                .and_then(|&i| model.nodes.get(i))
                .map_or(1.0, |n| n.u_rated.0 / 3f64.sqrt())
        };
        let branch_stamp = |element: Id| -> Option<usize> {
            line.get(&element).and_then(|&k| net.line_stamps.get(k).copied().flatten()).or_else(|| {
                transformer.get(&element).and_then(|&k| net.transformer_stamps.get(k).copied().flatten())
            })
        };

        let mut rows_of: IdMap<Id, Vec<usize>> = IdMap::default();
        for (k, r) in net.rows.iter().enumerate() {
            rows_of.entry(r.node).or_default().push(k);
        }
        let mut rows: Vec<(Form, f64, Origin)> = Vec::new();
        // Per injection: covered alone by a P (and a Q) measurement.
        let mut covered = vec![(false, false); ninj];
        let mut metered = Vec::new();
        // Per injection: the rows of its P and Q schedule, once placed next to a reading.
        let mut scheduled: Vec<[Option<usize>; 2]> = vec![[None; 2]; ninj];
        // A connection measured alone keeps its schedule out of the fit while its own reading
        // is in it, and falls back to the schedule when that reading is held out or missing; a
        // switched-off appliance keeps its schedule in the fit (at zero).
        let mut in_service = vec![false; ninj];
        for a in &net.appliances {
            for j in a.injections.clone() {
                in_service[j] = a.status;
            }
        }
        let mut cover: Vec<(usize, usize)> = Vec::new();
        let mut voltage_measured = false;
        for (index, m) in model.measurements.iter().enumerate() {
            match *m {
                Measurement::Voltage { node, terminal, connection, angle_rad, .. } => {
                    let node_rows: Vec<_> = rows_of
                        .get(&node)
                        .map_or(&[][..], Vec::as_slice)
                        .iter()
                        .map(|&k| &net.rows[k])
                        .collect();
                    let neutral = if symmetric {
                        Lin::new()
                    } else {
                        node_rows
                            .iter()
                            .find(|r| r.terminal == Terminal::N)
                            .map(|r| layout.pin(r.pin))
                            .unwrap_or_default()
                    };
                    let base = node_rows.first().map_or(1.0, |r| r.base);
                    voltage_measured |= node_rows.iter().any(|r| r.energized);
                    let phases: Vec<Terminal> = match terminal {
                        Some(t) => vec![t],
                        None if symmetric => vec![Terminal::A],
                        None => node_rows
                            .iter()
                            .map(|r| r.terminal)
                            .filter(|t| t.phase_index().is_some())
                            .collect(),
                    };
                    let of = |t: Terminal| {
                        let row = if symmetric {
                            node_rows.first()
                        } else {
                            node_rows.iter().find(|r| r.terminal == t)
                        };
                        layout.pin(row.map_or(Pin::Open, |r| r.pin))
                    };
                    let line = connection == Connection::Delta;
                    for t in phases {
                        // Line to line: u_t − u_next, symmetric (1 − a²)·u_a with a = 1∠120°.
                        let mut a = of(t);
                        if !line {
                            a.extend(neutral.iter().map(|&(v, c)| (v, -c)));
                        } else if symmetric {
                            for (_, c) in &mut a {
                                *c *= C::new(1.5, 0.5 * 3f64.sqrt());
                            }
                        } else if let Some(next) = t.next_phase() {
                            a.extend(of(next).into_iter().map(|(v, c)| (v, -c)));
                        }
                        let shown = terminal.map(|_| t).or((!symmetric).then_some(t));
                        rows.push((
                            Form::Magnitude(a.clone()),
                            1.0,
                            Origin::Measured {
                                index,
                                quantity: if line { Quantity::Ull } else { Quantity::U },
                                terminal: shown,
                                unit: base,
                                shift: 0.0,
                            },
                        ));
                        if angle_rad.is_some() {
                            // Symmetric: the pin is phase a, so a stated phase is a's angle shifted.
                            let (offset, shift) = if symmetric {
                                (phase_shift(t), 0.0)
                            } else if terminal.is_some() {
                                (0.0, 0.0)
                            } else {
                                (0.0, phase_shift(t))
                            };
                            rows.push((
                                Form::Angle(a, offset),
                                1.0,
                                Origin::Measured {
                                    index,
                                    quantity: Quantity::Angle,
                                    terminal: shown,
                                    unit: 1.0,
                                    shift,
                                },
                            ));
                        }
                    }
                }
                Measurement::Power { element, side, terminal, q, .. } => {
                    let total = if symmetric && terminal.is_none() { 3.0 } else { 1.0 };
                    let mut alone = None;
                    let mut pairs: Vec<(Lin, Lin)> = Vec::new();
                    let mut sign = 1.0;
                    if let Some(&k) = appliance.get(&element) {
                        let a = &net.appliances[k];
                        match a.kind {
                            ElementKind::Load | ElementKind::Generator => {
                                if a.kind == ElementKind::Generator {
                                    sign = -1.0;
                                }
                                let own: Vec<usize> = a
                                    .injections
                                    .clone()
                                    .filter(|&j| {
                                        terminal_matches(symmetric, net.injections[j].at.0, terminal)
                                    })
                                    .collect();
                                if let [j] = own[..] {
                                    covered[j].0 = true;
                                    covered[j].1 |= q.is_some();
                                    let row = rows.len();
                                    metered.push((j, row, q.map(|_| row + 1), sign * total));
                                    alone = Some(j);
                                }
                                pairs = own.iter().map(|&j| (layout.across(j), layout.current(j))).collect();
                            }
                            _ => {
                                if a.kind == ElementKind::Source {
                                    sign = -1.0;
                                }
                                if let Some(si) = a.stamp {
                                    pairs = stamp_pairs(&layout, si, None, terminal, symmetric);
                                }
                            }
                        }
                    } else if let Some(si) = branch_stamp(element) {
                        pairs = stamp_pairs(&layout, si, side, terminal, symmetric);
                    }
                    let factor = sign * total;
                    let unit = S_BASE;
                    rows.push((
                        Form::Power { pairs: pairs.clone(), imag: false },
                        factor,
                        Origin::Measured { index, quantity: Quantity::P, terminal, unit, shift: 0.0 },
                    ));
                    let p_row = rows.len() - 1;
                    if q.is_some() {
                        rows.push((
                            Form::Power { pairs, imag: true },
                            factor,
                            Origin::Measured { index, quantity: Quantity::Q, terminal, unit, shift: 0.0 },
                        ));
                    }
                    // The connection's schedule next to its reading (one run of gain entries):
                    // out of the fit while the reading is in it.
                    if let Some(j) = alone {
                        let readings = [Some(p_row), q.map(|_| p_row + 1)];
                        for (imag, reading) in [false, true].into_iter().zip(readings) {
                            let Some(reading) = reading else { continue };
                            let row = *scheduled[j][usize::from(imag)].get_or_insert_with(|| {
                                rows.push((
                                    Form::Power { pairs: vec![(layout.across(j), layout.current(j))], imag },
                                    1.0,
                                    Origin::Pseudo { injection: j, imag },
                                ));
                                rows.len() - 1
                            });
                            if in_service[j] {
                                cover.push((row, reading));
                            }
                        }
                    }
                }
                Measurement::Current { element, side, terminal, .. } => {
                    // (terminal shown, current form, base voltage)
                    let mut conductors: Vec<(Option<Terminal>, Lin, f64)> = Vec::new();
                    if let Some(&k) = appliance.get(&element) {
                        let a = &net.appliances[k];
                        let base = base_of(a.node);
                        let own = a.injections.clone();
                        let wanted: Vec<Terminal> = match terminal {
                            Some(t) => vec![t],
                            None if symmetric => vec![Terminal::A],
                            None => {
                                let mut ts: Vec<Terminal> = own
                                    .clone()
                                    .flat_map(|j| {
                                        let at = net.injections[j].at;
                                        [Some(at.0), at.1]
                                    })
                                    .flatten()
                                    .filter(|t| t.phase_index().is_some())
                                    .collect();
                                ts.sort_by_key(|t| t.phase_index());
                                ts.dedup();
                                ts
                            }
                        };
                        for t in wanted {
                            let mut form = Lin::new();
                            for j in own.clone() {
                                let at = net.injections[j].at;
                                let into = if symmetric { t != Terminal::N } else { at.0 == t };
                                if into {
                                    form.extend(layout.current(j));
                                } else if !symmetric && at.1 == Some(t) {
                                    form.extend(layout.current(j).into_iter().map(|(v, c)| (v, -c)));
                                }
                            }
                            let shown = terminal.or((!symmetric).then_some(t));
                            conductors.push((shown, form, base));
                        }
                    } else if let Some(si) = branch_stamp(element) {
                        let s = &net.stamps[si];
                        for (j, port) in s.ports.iter().enumerate() {
                            let Port::Conductor { side: ps, terminal: pt, .. } = *port else { continue };
                            if Some(ps) != side {
                                continue;
                            }
                            let take = match terminal {
                                Some(_) => terminal_matches(symmetric, pt, terminal),
                                None => pt != Terminal::N,
                            };
                            if take {
                                let shown = terminal.or((!symmetric).then_some(pt));
                                conductors.push((shown, layout.stamp_current(si, j), s.bases[j]));
                            }
                        }
                    }
                    for (shown, form, base) in conductors {
                        rows.push((
                            Form::Magnitude(form),
                            1.0,
                            Origin::Measured {
                                index,
                                quantity: Quantity::I,
                                terminal: shown,
                                unit: S_BASE / base,
                                shift: 0.0,
                            },
                        ));
                    }
                }
            }
        }
        for emf in &sources {
            if let Some(v) = emf.negative {
                for var in v..v + 4 {
                    rows.push((Form::Real(vec![(var, C::new(1.0, 0.0))]), 1.0, Origin::Unbalance));
                }
            }
        }
        let unmetered_holds = holds
            .iter()
            .flat_map(|h| &h.members)
            .filter(|m| m.injections.clone().any(|j| !covered[j].1))
            .map(|m| (m.appliance, m.id))
            .collect();
        let mut tap_rows = Vec::with_capacity(tap_vars.len());
        for (tap, v) in tap_vars.iter().enumerate() {
            tap_rows.push(rows.len());
            rows.push((Form::Real(vec![(v.var, C::new(1.0, 0.0))]), 1.0, Origin::TapPrior { tap }));
        }
        // Pseudo-measurements: the scheduled P and Q of every connection not placed next to its
        // reading above. A switched-off appliance keeps them (at zero, they hold its current at
        // zero).
        for (j, placed) in scheduled.iter().enumerate() {
            for imag in [false, true] {
                if placed[usize::from(imag)].is_some() {
                    continue;
                }
                rows.push((
                    Form::Power { pairs: vec![(layout.across(j), layout.current(j))], imag },
                    1.0,
                    Origin::Pseudo { injection: j, imag },
                ));
            }
        }

        // Kirchhoff's current law at every free pin.
        let mut kcl = Vec::new();
        for (&(r, c), &y) in net.y_entries.iter().zip(&net.y_values) {
            if y != C::new(0.0, 0.0) {
                kcl.push((r, 2 * c, y));
                kcl.push((r, 2 * c + 1, y * C::new(0.0, 1.0)));
            }
        }
        for &(r, f, y) in &net.ys {
            for (v, c) in layout.pin(Pin::Fixed(f)) {
                kcl.push((r, v, y * c));
            }
        }
        for (j, inj) in net.injections.iter().enumerate() {
            for (pin, sign) in [(inj.from, 1.0), (inj.to, -1.0)] {
                if let Pin::Free(p) = pin {
                    for (v, c) in layout.current(j) {
                        kcl.push((p, v, c * sign));
                    }
                }
            }
        }

        let rows: Vec<Row> = rows
            .into_iter()
            .map(|(mut form, factor, origin)| {
                let vars = form.locals();
                form.localize(&vars);
                Row { vars, form, factor, origin }
            })
            .collect();

        let size = n + 2 * free;
        // The lower triangle (row ≥ column): a row's unknowns are sorted, and a constraint's
        // row comes after every unknown.
        let mut entries = Vec::with_capacity(
            rows.iter().map(|r| r.vars.len() * (r.vars.len() + 1) / 2).sum::<usize>() + size + 2 * kcl.len(),
        );
        let mut runs = vec![0];
        runs.extend((1..rows.len()).filter(|&k| rows[k].vars != rows[k - 1].vars));
        runs.push(rows.len());
        for run in runs.windows(2) {
            let vars = &rows[run[0]].vars;
            for (a, &va) in vars.iter().enumerate() {
                entries.extend(vars[..=a].iter().map(|&vb| (va, vb)));
            }
        }
        entries.extend((0..size).map(|i| (i, i)));
        for &(p, v, _) in &kcl {
            entries.extend([(n + 2 * p, v), (n + 2 * p + 1, v)]);
        }
        for t in &tap_terms {
            let p = tap_vars[t.tap].var;
            entries.extend([
                (n + 2 * t.row, t.var),
                (n + 2 * t.row + 1, t.var),
                (n + 2 * t.row, p),
                (n + 2 * t.row + 1, p),
            ]);
        }

        let mut homes: Vec<(usize, Vec<usize>)> = tap_vars.iter().map(|t| (t.var, Vec::new())).collect();
        for t in &tap_terms {
            homes[t.tap].1.push(t.row);
        }
        let symmetric = prep
            .pin_order()
            .and_then(|pins| Symmetric::new(size, &entries, &kkt_blocks(net, pins, n, &homes)));
        Ok(Estimator {
            prep: Arc::clone(&prep),
            n,
            free,
            rows,
            runs,
            kcl,
            sources,
            entries,
            pattern: OnceLock::new(),
            symmetric,
            voltage_measured,
            metered,
            cover,
            unmetered_holds,
            taps: tap_vars,
            tap_rows,
            tap_terms,
        })
    }

    /// Measured values and standard deviations of a case (per unit). `overrides` replaces the
    /// model's value and reactive power of measurement `k` where `Some` (NaN: missing in this
    /// case); `held_out` marks measurements held out of the fit (empty: none).
    pub fn values(
        &self,
        model: &Model,
        case: &Case,
        pseudo_sigma: f64,
        overrides: &dyn Fn(usize) -> (Reading, Reading),
        held_out: &[bool],
    ) -> Values {
        let net = &self.prep.network;
        let mut z = Vec::with_capacity(self.rows.len());
        let mut sigma = Vec::with_capacity(self.rows.len());
        let mut active = Vec::with_capacity(self.rows.len());
        let floor = 100.0 / S_BASE;
        let on: Vec<bool> = {
            let mut on = vec![false; net.injections.len()];
            for (k, a) in net.appliances.iter().enumerate() {
                for j in a.injections.clone() {
                    on[j] = case.status.get(k).copied().unwrap_or(false);
                }
            }
            on
        };
        for r in &self.rows {
            let mut fit = true;
            let (value, s) = match r.origin {
                Origin::Measured { index, quantity, unit, shift, .. } => {
                    let Some(m) = model.measurements.get(index) else {
                        z.push(0.0);
                        sigma.push(1.0);
                        active.push(false);
                        continue;
                    };
                    let (over, over_q) = overrides(index);
                    let pick = |own: f64, o: Reading| o.unwrap_or(own);
                    fit = !held_out.get(index).copied().unwrap_or(false);
                    let (v, s) = match (*m, quantity) {
                        (Measurement::Voltage { u, sigma, .. }, Quantity::U | Quantity::Ull) => {
                            (pick(u.0, over), sigma.0)
                        }
                        (Measurement::Voltage { u, sigma, angle_rad, .. }, _) => {
                            let u = pick(u.0, over);
                            let angle =
                                if u.is_nan() { f64::NAN } else { angle_rad.unwrap_or_default() + shift };
                            (angle, sigma.0 / u.max(sigma.0))
                        }
                        (Measurement::Power { p, sigma_p, .. }, Quantity::P) => (pick(p.0, over), sigma_p.0),
                        (Measurement::Power { q, sigma_p, sigma_q, .. }, _) => {
                            (pick(q.map_or(0.0, |q| q.0), over_q), sigma_q.map_or(sigma_p.0, |s| s.0))
                        }
                        (Measurement::Current { i, sigma, .. }, _) => (pick(i.0, over), sigma.0),
                    };
                    if v.is_nan() {
                        fit = false;
                    }
                    (v / unit, s / unit)
                }
                Origin::Unbalance => (0.0, UNBALANCE),
                Origin::TapPrior { tap } => self.taps.get(tap).map_or((0.0, 1.0), |t| (t.given, t.prior)),
                Origin::Pseudo { injection, imag } => {
                    if on.get(injection).copied().unwrap_or(false) {
                        let s = case.s.get(injection).copied().unwrap_or_default();
                        (if imag { s.im } else { s.re }, (pseudo_sigma * math::abs(s)).max(floor))
                    } else {
                        // Switched off: no current, held to within 1 VA.
                        (0.0, 1.0 / S_BASE)
                    }
                }
            };
            z.push(value);
            sigma.push(s);
            active.push(fit);
        }
        for &(schedule, reading) in &self.cover {
            active[schedule] &= !active[reading];
        }
        Values { z, sigma, on: active }
    }

    /// Whether some energized node's voltage magnitude is in the fit of `values`.
    fn voltage_in_fit(&self, values: &Values) -> bool {
        self.voltage_measured
            && self.rows.iter().zip(&values.on).any(|(r, &on)| {
                on && matches!(r.origin, Origin::Measured { quantity, .. } if quantity.is_voltage())
            })
    }

    /// The right-hand side `[HᵀW·r; −α·C·x]` at `x` and, when `kkt` is given, the KKT values
    /// in pattern order, with the constraint scale `α` matched to the gain matrix (else
    /// `alpha` is used). Returns `α`.
    fn system(
        &self,
        x: &[f64],
        values: &Values,
        alpha: Option<f64>,
        rhs: &mut [f64],
        mut kkt: Option<&mut Vec<f64>>,
        scratch: &mut Scratch,
    ) -> f64 {
        let Scratch { local, grad, diag, cx, block } = scratch;
        rhs.fill(0.0);
        diag.clear();
        diag.resize(self.n, 0.0);
        if let Some(kkt) = kkt.as_deref_mut() {
            kkt.clear();
        }
        for run in self.runs.windows(2) {
            let vars = &self.rows[run[0]].vars;
            let m = vars.len();
            block.clear();
            block.resize(m * (m + 1) / 2, 0.0);
            for k in run[0]..run[1] {
                if !values.on[k] {
                    continue;
                }
                let (r, z, s) = (&self.rows[k], values.z[k], values.sigma[k]);
                local.clear();
                local.extend(vars.iter().map(|&v| x[v]));
                grad.resize(m, 0.0);
                let h = r.factor * r.form.value(local, Some(grad));
                for g in grad.iter_mut() {
                    *g *= r.factor;
                }
                let w = 1.0 / (s * s);
                let e = residual(&r.form, z, h);
                let mut at = 0;
                for (a, &va) in vars.iter().enumerate() {
                    let wa = w * grad[a];
                    rhs[va] += wa * e;
                    if kkt.is_some() {
                        for (entry, &gb) in block[at..=at + a].iter_mut().zip(&grad[..=a]) {
                            *entry += wa * gb;
                        }
                        diag[va] += wa * grad[a];
                        at += a + 1;
                    }
                }
            }
            if let Some(kkt) = kkt.as_deref_mut() {
                kkt.extend_from_slice(block);
            }
        }
        let c_max = self.kcl.iter().map(|t| t.2.re.abs().max(t.2.im.abs())).fold(0.0, f64::max).max(1e-300);
        let alpha = alpha.unwrap_or_else(|| diag.iter().copied().fold(0.0, f64::max).max(1.0) / c_max);
        if let Some(kkt) = kkt.as_deref_mut() {
            kkt.extend(core::iter::repeat_n(0.0, self.n + 2 * self.free));
        }
        if let Some(kkt) = kkt {
            for &(_, _, c) in &self.kcl {
                kkt.extend([alpha * c.re, alpha * c.im]);
            }
            for t in &self.tap_terms {
                let (f, df) = self.taps[t.tap].factor(x[self.taps[t.tap].var]);
                let value = t.coef * (taps::power(f, t.k) - 1.0);
                let slope = t.coef * (taps::power_slope(f, t.k) * df * x[t.var]);
                kkt.extend([alpha * value.re, alpha * value.im, alpha * slope.re, alpha * slope.im]);
            }
        }
        self.violation(x, cx);
        for (p, r) in cx.iter().enumerate() {
            rhs[self.n + 2 * p] = -alpha * r.re;
            rhs[self.n + 2 * p + 1] = -alpha * r.im;
        }
        alpha
    }

    /// Refuse an estimate in which a source's voltage magnitude is not determined: its
    /// variance, the diagonal entry of the inverse gain matrix (Schweppe & Wildes 1970), above
    /// (0.1 pu)². Source magnitudes are the only unknowns without a pseudo-measurement, so
    /// this is where a measurement set falls short (two sources and one voltage measurement).
    fn sources_determined(&self, solver: &mut Solver<'_>, kkt: &[f64]) -> Result<(), Error> {
        let open: Vec<String> = self.undetermined(solver, kkt)?.iter().map(ToString::to_string).collect();
        if open.is_empty() {
            return Ok(());
        }
        Err(Error::NotObservable {
            message: format!(
                "the voltage of {} {} not determined by the measurements; measure a voltage near each source or its power",
                if open.len() == 1 { "source" } else { "sources" },
                open.join(", ") + if open.len() == 1 { " is" } else { " are" }
            ),
        })
    }

    /// Sources whose voltage magnitude has a variance above (0.1 pu)².
    fn undetermined(&self, solver: &mut Solver<'_>, kkt: &[f64]) -> Result<Vec<Id>, Error> {
        let mut open = Vec::new();
        for emf in &self.sources {
            let variance = self.variance(solver, kkt, emf.magnitude)?;
            // A singular gain can leave any sign here, so the magnitude counts.
            if !(variance.is_finite() && variance.abs() <= 0.01) {
                open.push(emf.id);
            }
        }
        Ok(open)
    }

    /// The variance of unknown `var`: its diagonal entry of the inverse KKT matrix, the
    /// covariance of the estimate (Schweppe & Wildes 1970).
    fn variance(&self, solver: &mut Solver<'_>, kkt: &[f64], var: usize) -> Result<f64, Error> {
        let mut e = vec![0.0; self.n + 2 * self.free];
        e[var] = 1.0;
        solver.solve_exact(&mut e, self, kkt)?;
        Ok(e[var])
    }

    /// The factorised KKT matrix at `x`.
    fn factorise(&self, x: &[f64], values: &Values, kkt: &mut Vec<f64>) -> Result<Solver<'_>, Error> {
        let mut scratch = Scratch::default();
        let mut rhs = vec![0.0; self.n + 2 * self.free];
        self.system(x, values, None, &mut rhs, Some(kkt), &mut scratch);
        Ok(match self.symmetric.as_ref().and_then(|p| p.factor(kkt).ok()) {
            Some(ldlt) => Solver::Ldlt(ldlt),
            None => Solver::Lu(self.lu(kkt)?),
        })
    }

    /// The standard deviation of each estimated tap at `x`, with the priors of `values`.
    pub fn tap_sigmas(&self, x: &[f64], values: &Values) -> Result<Vec<f64>, Error> {
        let mut kkt = Vec::new();
        let mut solver = self.factorise(x, values, &mut kkt)?;
        let sigma = |v: f64| if v > 0.0 { v.sqrt() } else { f64::INFINITY };
        if let Solver::Ldlt(ldlt) = &solver {
            let vars: Vec<usize> = self.taps.iter().map(|t| t.var).collect();
            return Ok(ldlt.inverse_diagonal(&vars).into_iter().map(sigma).collect());
        }
        self.taps.iter().map(|t| self.variance(&mut solver, &kkt, t.var).map(sigma)).collect()
    }

    /// Sources the measurements leave undetermined and the standard deviation of each
    /// estimated tap, at the starting point of an estimate.
    pub fn observability(
        &self,
        case: &Case,
        values: &Values,
        options: &Options,
    ) -> Result<(Vec<Id>, Vec<f64>), Error> {
        if !self.voltage_in_fit(values) {
            return Ok((self.sources.iter().map(|e| e.id).collect(), vec![f64::INFINITY; self.taps.len()]));
        }
        let (_, x) = self.start(case, values, options);
        let mut kkt = Vec::new();
        let mut solver = self.factorise(&x, values, &mut kkt).map_err(|_| not_observable())?;
        let sources = if self.sources.len() > 1 { self.undetermined(&mut solver, &kkt)? } else { Vec::new() };
        drop(solver);
        Ok((sources, self.tap_sigmas(&x, values)?))
    }

    /// The estimated taps.
    pub(crate) fn taps(&self) -> &[taps::TapVar] {
        &self.taps
    }

    /// The starting point: the power flow of the measured or else scheduled powers, else the
    /// no-load state; taps at their given positions.
    fn start(&self, case: &Case, values: &Values, options: &Options) -> (Case, Vec<f64>) {
        let prep = &self.prep;
        let net = &prep.network;
        let (n, free) = (self.n, self.free);
        let case = self.measured_case(case, values);
        let start_tolerance = START;
        #[cfg(test)]
        let start_tolerance = START_OVERRIDE.with(core::cell::Cell::get).unwrap_or(start_tolerance);
        let pf = Options {
            method: crate::solve::Method::Auto,
            tolerance: options.tolerance.max(start_tolerance),
            ..*options
        };
        let v0 = crate::solve::run(prep, &case, &pf)
            .map(|c| c.v)
            .or_else(|_| crate::solve::no_load(prep, &case).ok_or(()))
            .unwrap_or_else(|()| vec![C::new(1.0, 0.0); free]);
        let mut x = vec![0.0; n];
        for (i, v) in v0.iter().enumerate() {
            x[2 * i] = v.re;
            x[2 * i + 1] = v.im;
        }
        for (j, inj) in net.injections.iter().enumerate() {
            let u = pin_voltage(inj.from, &v0, &case.fixed) - pin_voltage(inj.to, &v0, &case.fixed);
            let i = load_current(inj.k, inj.vn, case.s.get(j).copied().unwrap_or_default(), u);
            x[2 * free + 2 * j] = i.re;
            x[2 * free + 2 * j + 1] = i.im;
        }
        for emf in &self.sources {
            x[emf.magnitude] = 1.0;
        }
        for t in &self.taps {
            x[t.var] = t.given;
        }
        (case, x)
    }

    /// `case` with the measured powers of connections measured alone.
    fn measured_case(&self, case: &Case, values: &Values) -> Case {
        let mut start = case.clone();
        for &(j, p, q, factor) in &self.metered {
            if let Some(s) = start.s.get_mut(j) {
                if values.on[p] {
                    s.re = values.z[p] / factor;
                }
                if let Some(q) = q.filter(|&q| values.on[q]) {
                    s.im = values.z[q] / factor;
                }
            }
        }
        start
    }

    /// The LU of the Lagrangian matrix with `kkt` values of its lower triangle.
    fn lu(&self, kkt: &[f64]) -> Result<Factor<f64>, Error> {
        let mirrored = |e: &(usize, usize)| e.0 != e.1;
        let pattern = self
            .pattern
            .get_or_init(|| {
                let full: Vec<(usize, usize)> = self
                    .entries
                    .iter()
                    .copied()
                    .chain(self.entries.iter().filter(|e| mirrored(e)).map(|&(r, c)| (c, r)))
                    .collect();
                Pattern::new(self.n + 2 * self.free, &full)
                    .map_err(|_| Error::Unsupported { what: "a state estimation system this large".into() })
            })
            .as_ref()
            .map_err(Clone::clone)?;
        let values: Vec<f64> = kkt
            .iter()
            .copied()
            .chain(self.entries.iter().zip(kkt).filter(|(e, _)| mirrored(e)).map(|(_, &v)| v))
            .collect();
        pattern.factor::<f64>(&values).map_err(|_| not_observable())
    }

    /// `‖c(x)‖₁` over the real and imaginary parts of Kirchhoff's law at every free pin, the
    /// residuals left in `cx`.
    fn violation(&self, x: &[f64], cx: &mut Vec<C>) -> f64 {
        cx.clear();
        cx.resize(self.free, C::new(0.0, 0.0));
        for &(p, v, c) in &self.kcl {
            cx[p] += c * x[v];
        }
        for t in &self.tap_terms {
            let (f, _) = self.taps[t.tap].factor(x[self.taps[t.tap].var]);
            cx[t.row] += t.coef * ((taps::power(f, t.k) - 1.0) * x[t.var]);
        }
        cx.iter().map(|r| r.re.abs() + r.im.abs()).sum()
    }

    /// The ℓ₁ merit `J + μ·‖c(x)‖₁` (Han 1977, JOTA 22(3); Nocedal & Wright 2006, §15.4): `J`
    /// alone without estimated taps, whose constraints are linear and stay satisfied.
    fn merit(&self, x: &[f64], values: &Values, mu: f64, scratch: &mut Scratch) -> f64 {
        let j = self.objective(x, values, &mut scratch.local);
        if self.taps.is_empty() || mu == 0.0 {
            return j;
        }
        j + mu * self.violation(x, &mut scratch.cx)
    }

    fn objective(&self, x: &[f64], values: &Values, local: &mut Vec<f64>) -> f64 {
        self.rows
            .iter()
            .zip(values.z.iter().zip(&values.sigma))
            .zip(&values.on)
            .filter(|(_, on)| **on)
            .map(|((r, (&z, &s)), _)| {
                local.clear();
                local.extend(r.vars.iter().map(|&v| x[v]));
                let h = r.factor * r.form.value(local, None);
                let e = residual(&r.form, z, h);
                (e / s) * (e / s)
            })
            .sum()
    }

    /// Estimate the state of `case` (scheduled powers, statuses) from `values`.
    pub fn run(
        &self,
        model: &Model,
        case: &Case,
        values: &Values,
        options: &Options,
    ) -> Result<Outcome, Error> {
        self.run_from(model, case, values, options, None)
    }

    /// [`Self::run`] from the state `from` (a converged state of a neighbouring problem on
    /// the same network) instead of the power flow of the measured powers.
    pub(crate) fn run_from(
        &self,
        model: &Model,
        case: &Case,
        values: &Values,
        options: &Options,
        from: Option<&[f64]>,
    ) -> Result<Outcome, Error> {
        self.run_kept(model, case, values, options, from).map(|(out, _)| out)
    }

    /// [`Self::run_from`] with the last factorised gain (fresh when taps are estimated) and its
    /// values.
    fn run_kept(
        &self,
        model: &Model,
        case: &Case,
        values: &Values,
        options: &Options,
        from: Option<&[f64]>,
    ) -> Result<(Outcome, Option<Kept<'_>>), Error> {
        if !self.voltage_measured {
            return Err(Error::NotObservable {
                message: "no voltage is measured, so the voltage level is unknown; measure the voltage at the source (transformer secondary) or any node".into(),
            });
        }
        if !self.voltage_in_fit(values) {
            return Err(Error::NotObservable {
                message: "every voltage reading is held out or missing, so the voltage level is unknown; keep at least one voltage reading in the fit".into(),
            });
        }
        let unknown: Vec<Problem> = self
            .unmetered_holds
            .iter()
            .filter(|(a, _)| case.status.get(*a).copied().unwrap_or(false))
            .map(|&(_, id)| {
                Problem::new(
                    ElementKind::Generator,
                    Some(id),
                    Some("control"),
                    "unmeasured_reactive_power",
                    "holds a voltage, so it has no scheduled reactive power to estimate from",
                    "measure its active and reactive power, or give q_var instead of the voltage control",
                )
            })
            .collect();
        if !unknown.is_empty() {
            return Err(Error::Invalid(unknown));
        }
        let (n, free) = (self.n, self.free);
        let (start, mut x) = match from {
            Some(x) => (self.measured_case(case, values), x.to_vec()),
            None => self.start(case, values, options),
        };
        let case = &start;
        // Taps held at a limit get a tight prior there.
        let mut values = values.clone();
        let values = &mut values;
        let mut clamped = vec![false; self.taps.len()];
        // The weight of the constraint violation in the merit (Han 1977).
        let mut mu = 0.0f64;

        let size = n + 2 * free;
        let limit = options.limit(SolveMethod::Wls);
        let mut steps = Vec::new();
        let mut scratch = Scratch::default();
        let mut rhs = vec![0.0; size];
        let mut step = vec![0.0; size];
        let mut trial = vec![0.0; n];
        let mut kkt = Vec::new();
        let mut gain: Option<(Solver<'_>, f64)> = None;
        let mut refresh = true;
        let mut previous = f64::INFINITY;
        let mut j_now = self.merit(&x, values, mu, &mut scratch);
        let mut restored = false;
        for iteration in 1..=limit {
            let fresh = refresh || gain.is_none();
            let solver = if let Some((solver, alpha)) = gain.as_mut().filter(|_| !refresh) {
                self.system(&x, values, Some(*alpha), &mut rhs, None, &mut scratch);
                solver
            } else {
                let alpha = self.system(&x, values, None, &mut rhs, Some(&mut kkt), &mut scratch);
                let solver = match self.symmetric.as_ref().and_then(|p| p.factor(&kkt).ok()) {
                    Some(ldlt) => Solver::Ldlt(ldlt),
                    None => Solver::Lu(self.lu(&kkt)?),
                };

                let first = gain.is_none();
                let solver = &mut gain.insert((solver, alpha)).0;
                // One source is determined by any voltage measurement (checked above).
                if first && self.sources.len() > 1 {
                    self.sources_determined(solver, &kkt)?;
                }
                solver
            };
            step.copy_from_slice(&rhs);
            solver.solve(&mut step, self, &kkt)?;
            if !self.taps.is_empty() {
                // Multipliers of the scaled constraints `α·c` for `J/2`: those of `c` for `J`
                // are `2α·λ`.
                let alpha = gain.as_ref().map_or(1.0, |g| g.1);
                let lambda = step[n..].iter().fold(0.0f64, |m, l| m.max(l.abs()));
                if lambda.is_finite() && 2.5 * alpha * lambda > mu {
                    mu = 2.5 * alpha * lambda;
                    j_now = self.merit(&x, values, mu, &mut scratch);
                }
            }
            let dx = &step[..n];
            let largest = dx.iter().fold(0.0f64, |m, d| m.max(d.abs()));
            if !largest.is_finite() || largest > 1e6 {
                if refresh {
                    return Err(not_observable());
                }
                refresh = true;
                continue;
            }
            // Backtracking on J, valid while x satisfies Kirchhoff's law: the constraints are
            // linear, so every step from a feasible point keeps them. The first step may start
            // infeasible, so it is tried at full length only.
            let mut t = 1.0;
            let mut j_new;
            let mut halvings = 0;
            let rises = loop {
                for (xi, (x0, d)) in trial.iter_mut().zip(x.iter().zip(dx)) {
                    *xi = x0 + t * d;
                }
                for (tap, &row) in self.taps.iter().zip(&self.tap_rows) {
                    if values.sigma[row] > series::PIN {
                        trial[tap.var] = trial[tap.var].clamp(tap.low, tap.high);
                    }
                }
                j_new = self.merit(&trial, values, mu, &mut scratch);
                let rises = j_new > j_now * (1.0 + 1e-12) + 1e-18;
                if !rises || !restored || halvings == 10 {
                    break rises;
                }
                t *= 0.5;
                halvings += 1;
            };
            if rises && !restored {
                // The full step raises J from a start that violates Kirchhoff's law (a power
                // flow not fully converged, or none): a damped step would keep violating it.
                // Restore feasibility first with the least change in the gain's metric,
                // `min ‖Δx‖_G s.t. C·Δx = −C·x` (the same system with the fit's right-hand side
                // zero; Nocedal & Wright 2006, *Numerical Optimization*, §18.5, the normal step
                // of composite-step methods), then continue from the feasible point.
                restored = true;
                let alpha = gain.as_ref().map_or(1.0, |g| g.1);
                let solver = &mut gain.as_mut().ok_or_else(not_observable)?.0;
                step.fill(0.0);
                self.violation(&x, &mut scratch.cx);
                for (p, r) in scratch.cx.iter().enumerate() {
                    step[n + 2 * p] = -alpha * r.re;
                    step[n + 2 * p + 1] = -alpha * r.im;
                }
                solver.solve(&mut step, self, &kkt)?;
                for (xi, d) in x.iter_mut().zip(&step[..n]) {
                    *xi += d;
                }
                j_now = self.merit(&x, values, mu, &mut scratch);
                refresh = true;
                continue;
            }
            restored = true;
            // A tap whose step runs past its range on two steps in a row is held at the limit
            // (an active-set step; Nocedal & Wright 2006, §16.5), and the step it would have
            // taken does not count towards convergence.
            let mut largest = largest;
            let mut held = false;
            if !self.taps.is_empty() {
                // Tap unknowns follow the sources, at the end of the state.
                let first = self.taps[0].var;
                largest = dx[..first].iter().fold(0.0f64, |m, d| m.max(d.abs()));
                for (k, tap) in self.taps.iter().enumerate() {
                    let wanted = x[tap.var] + t * dx[tap.var];
                    // A tap pinned by a series estimate is held by its prior, not clamped: the
                    // series keeps the range.
                    let pinned = values.sigma[self.tap_rows[k]] <= series::PIN;
                    let over = !pinned && (wanted < tap.low - 1e-9 || wanted > tap.high + 1e-9);
                    if over && clamped[k] {
                        let row = self.tap_rows[k];
                        values.z[row] = trial[tap.var];
                        values.sigma[row] = HELD;
                        held = true;
                    }
                    clamped[k] = over;
                    let taken =
                        if over { (trial[tap.var] - x[tap.var]).abs() / t } else { dx[tap.var].abs() };
                    largest = largest.max(taken);
                }
            }
            core::mem::swap(&mut x, &mut trial);
            j_now = j_new;
            steps.push(t * largest);
            // With estimated taps Kirchhoff's law is bilinear in tap and voltage: from a stale
            // gain the chord iteration is slow in the taps' direction, and its steps fall below
            // the tolerance while a tap is still off its optimum. There only a step from a
            // fresh gain ends the iteration.
            if largest <= options.tolerance && (fresh || self.taps.is_empty()) {
                let out = self.outcome(model, case, values, x, j_now, steps, iteration);
                return Ok((out, gain.map(|g| (g.0, kkt))));
            }
            // Keep the gain while the steps contract fast (the chord method; Kelley 1995,
            // *Iterative Methods for Linear and Nonlinear Equations*, ch. 5); refresh it when
            // they stall or need damping.
            refresh = held || t < 1.0 || largest > 0.25 * previous || largest <= options.tolerance;
            previous = largest;
        }
        let residual = steps.last().copied().unwrap_or(f64::INFINITY);
        Err(Error::NotConverged(Box::new(NotConverged {
            tolerance: options.tolerance,
            attempts: vec![Attempt {
                method: SolveMethod::Wls,
                reason: StopReason::IterationLimit,
                iterations: limit,
                residual,
                worst: None,
                controls: Vec::new(),
                mismatch: None,
                at_limit: Vec::new(),
            }],
        })))
    }

    #[allow(clippy::too_many_arguments)]
    fn outcome(
        &self,
        model: &Model,
        case: &Case,
        values: &Values,
        x: Vec<f64>,
        objective: f64,
        steps: Vec<f64>,
        iterations: u32,
    ) -> Outcome {
        let net = &self.prep.network;
        let free = self.free;
        let v: Vec<C> = (0..free).map(|i| C::new(x[2 * i], x[2 * i + 1])).collect();
        let mut fixed = net.fixed.clone();
        for emf in &self.sources {
            for (k, f) in emf.fixed.clone().enumerate() {
                let mut e = net.fixed[f] * x[emf.magnitude];
                if let Some(v) = emf.negative {
                    e += emf.sequence(&net.fixed, k, 2) * C::new(x[v], x[v + 1])
                        + emf.sequence(&net.fixed, k, 0) * C::new(x[v + 2], x[v + 3]);
                }
                fixed[f] = e;
            }
        }
        // Connection powers that reproduce the estimated currents under each ZIP model.
        let s: Vec<C> = net
            .injections
            .iter()
            .enumerate()
            .map(|(j, inj)| {
                let u = pin_voltage(inj.from, &v, &fixed) - pin_voltage(inj.to, &v, &fixed);
                let i = C::new(x[2 * free + 2 * j], x[2 * free + 2 * j + 1]);
                let r = math::abs(u);
                if r == 0.0 {
                    C::new(0.0, 0.0)
                } else {
                    u * i.conj() * math::powi(inj.vn / r, i32::from(inj.k))
                }
            })
            .collect();
        let mut estimated = Case {
            s,
            fixed,
            sn_va: Vec::new(),
            q_max_var: Vec::new(),
            b: Vec::new(),
            status: case.status.clone(),
            set: Vec::new(),
            drawn: None,
        };
        estimated.update_b(net);

        let mut table = MeasurementTable::default();
        let mut local = Vec::new();
        let mut grad = Vec::new();
        for (k, r) in self.rows.iter().enumerate() {
            let Origin::Measured { index, quantity, terminal, unit, .. } = r.origin else { continue };
            local.clear();
            local.extend(r.vars.iter().map(|&v| x[v]));
            grad.resize(local.len(), 0.0);
            let h = r.factor * r.form.value(&local, Some(&mut grad));
            let (z, s) = (values.z[k], values.sigma[k]);
            let e = residual(&r.form, z, h);
            table.held_out.push(!values.on[k] && !z.is_nan());
            table.id.push(model.measurements.get(index).map_or(0, Measurement::id));
            table.quantity.push(quantity);
            table.terminal.push(terminal);
            table.measured.push(z * unit);
            table.estimated.push(h * unit);
            table.sigma.push(s * unit);
            table.residual.push(e * unit);
            table.normalized.push(f64::NAN);
        }
        let measured_rows = values.on.iter().filter(|&&on| on).count();
        let unknowns = self.n - 2 * free;
        Outcome {
            case: estimated,
            converged: crate::solve::Converged { v, method: SolveMethod::Wls, iterations, residuals: steps },
            table,
            x,
            objective,
            degrees_of_freedom: measured_rows.saturating_sub(unknowns),
        }
    }
}

/// What the residual covariance `Ω = R − H·E·Hᵀ` at an estimate needs (Handschin et al.
/// 1975): the estimator, the estimated unknowns and the measured values.
pub(crate) struct Gain {
    pub estimator: Arc<Estimator>,
    pub x: Vec<f64>,
    pub values: Values,
}

impl core::fmt::Debug for Gain {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Gain").field("unknowns", &self.x.len()).finish_non_exhaustive()
    }
}

impl Gain {
    /// `r / √Ω_ii` per measurement, in table order (`residual` in the table's units), from the
    /// KKT matrix factorised at the estimate; NaN where `Ω_ii` vanishes (a critical
    /// measurement). Blocks of right-hand sides are solved in parallel.
    pub fn normalized(&self, residual: &[f64]) -> Vec<f64> {
        let est = &*self.estimator;
        let size = est.n + 2 * est.free;
        let mut scratch = Scratch::default();
        let mut kkt = Vec::new();
        let mut rhs = vec![0.0; size];
        est.system(&self.x, &self.values, None, &mut rhs, Some(&mut kkt), &mut scratch);
        let Ok(factor) = est.lu(&kkt) else { return vec![f64::NAN; residual.len()] };
        let mut columns = Vec::new();
        for (k, r) in est.rows.iter().enumerate() {
            let Origin::Measured { unit, .. } = r.origin else { continue };
            if !self.values.on[k] {
                columns.push((Vec::new(), 0.0, unit));
                continue;
            }
            let local: Vec<f64> = r.vars.iter().map(|&v| self.x[v]).collect();
            let mut grad = vec![0.0; local.len()];
            r.form.value(&local, Some(&mut grad));
            let g: Vec<(usize, f64)> = r.vars.iter().zip(&grad).map(|(&v, &g)| (v, g * r.factor)).collect();
            columns.push((g, self.values.sigma[k] * self.values.sigma[k], unit));
        }
        crate::solve::batch::par_blocks(columns.len(), None, |range| {
            let mut rhs = vec![0.0; size * range.len()];
            for (c, (g, ..)) in columns[range.clone()].iter().enumerate() {
                for &(v, gv) in g {
                    rhs[c * size + v] += gv;
                }
            }
            factor.solve(&mut rhs);
            range
                .enumerate()
                .map(|(c, k)| {
                    let (g, s2, unit) = &columns[k];
                    let q: f64 = g.iter().map(|&(v, gv)| gv * rhs[c * size + v]).sum();
                    let omega = s2 - q;
                    if omega > 1e-6 * s2 { residual[k] / (omega.sqrt() * unit) } else { f64::NAN }
                })
                .collect()
        })
    }
}

/// The factorised Lagrangian system of a Gauss–Newton step: the block `LDLᵀ`, or the LU
/// when refinement of the former does not converge.
/// A factorised gain and the values it was factorised from.
type Kept<'a> = (Solver<'a>, Vec<f64>);

enum Solver<'a> {
    Ldlt(Ldlt<'a>),
    Lu(Factor<f64>),
}

impl Solver<'_> {
    /// Solve a Gauss–Newton step in place, to the forcing term; `kkt` are the values the
    /// solver was factorised from.
    fn solve(&mut self, b: &mut [f64], estimator: &Estimator, kkt: &[f64]) -> Result<(), Error> {
        self.solve_to(b, estimator, kkt, FORCING)
    }

    /// Solve in place to a backward error of `1e-12` (no forcing term): for covariances,
    /// whose entries are read, not iterated.
    fn solve_exact(&mut self, b: &mut [f64], estimator: &Estimator, kkt: &[f64]) -> Result<(), Error> {
        self.solve_to(b, estimator, kkt, 0.0)
    }

    fn solve_to(
        &mut self,
        b: &mut [f64],
        estimator: &Estimator,
        kkt: &[f64],
        forcing: f64,
    ) -> Result<(), Error> {
        if let Solver::Ldlt(ldlt) = self {
            let rhs = b.to_vec();
            if ldlt.solve_vec(b, forcing) {
                return Ok(());
            }
            b.copy_from_slice(&rhs);
            #[cfg(test)]
            FALLBACKS.with(|f| f.set(f.get() + 1));
            *self = Solver::Lu(estimator.lu(kkt)?);
        }
        if let Solver::Lu(lu) = self {
            lu.solve(b);
        }
        Ok(())
    }
}

#[cfg(test)]
std::thread_local! {
    /// Solves on this thread that fell back from the `LDLᵀ` factor to the LU factor.
    static FALLBACKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    /// The tolerance of the starting power flow, in place of [`START`].
    static START_OVERRIDE: core::cell::Cell<Option<f64>> = const { core::cell::Cell::new(None) };
}

/// The tolerance of the power flow that gives the estimate its starting point: a start only
/// needs to lie in the region where the Gauss–Newton steps contract, and the estimate itself
/// converges to the stated tolerance.
const START: f64 = 1e-3;

/// The forcing term of the Gauss–Newton steps: a step is solved to a residual of this
/// fraction of its right-hand side. The steps converge to the same optimum, as fast as with
/// exact solves while the term is far below the contraction of the iteration (Dembo,
/// Eisenstat & Steihaug 1982, SIAM J. Numer. Anal. 19(2)).
const FORCING: f64 = 1e-6;

/// Reused buffers of one estimate.
#[derive(Default)]
struct Scratch {
    local: Vec<f64>,
    grad: Vec<f64>,
    diag: Vec<f64>,
    cx: Vec<C>,
    /// The gain entries of one run of rows.
    block: Vec<f64>,
}

/// The standard deviation of the prior of a tap held at a limit (positions).
const HELD: f64 = 1e-6;

fn residual(form: &Form, z: f64, h: f64) -> f64 {
    let e = z - h;
    if matches!(form, Form::Angle(..)) { e - 2.0 * PI * (e / (2.0 * PI)).round() } else { e }
}

fn not_observable() -> Error {
    Error::NotObservable {
        message: "the measurements do not determine the state; give every part of the grid fed by a source a voltage measurement, and a power measurement between sources that feed the same part".into(),
    }
}

/// The power pairs (voltage, current into the element) of a stamp's conductor ports.
fn stamp_pairs(
    layout: &Layout<'_>,
    si: usize,
    side: Option<Side>,
    terminal: Option<Terminal>,
    symmetric: bool,
) -> Vec<(Lin, Lin)> {
    let s = &layout.net.stamps[si];
    let mut out = Vec::new();
    for (j, port) in s.ports.iter().enumerate() {
        let Port::Conductor { side: ps, terminal: pt, .. } = *port else { continue };
        if side.is_some_and(|x| x != ps) || !terminal_matches(symmetric, pt, terminal) {
            continue;
        }
        out.push((layout.pin(s.pins[j]), layout.stamp_current(si, j)));
    }
    out
}

/// Standard deviation of a source's negative- and zero-sequence EMF (per unit of its
/// voltage): the voltage unbalance a public supply keeps within (EN 50160:2010, supply
/// voltage unbalance, 2 %).
const UNBALANCE: f64 = 0.02;

/// The estimated EMF of a source: `E_k = m·E⁰_k + e₂·N_k + e₀·Z_k` with `E⁰` its set-point
/// voltages, `N` and `Z` the negative- and zero-sequence sets of the same magnitude
/// (Fortescue 1918, AIEE Trans. 37), `m` real and `e₂`, `e₀` complex: the angle of `E⁰` is the
/// reference. A symmetric estimate has `m` only.
#[derive(Clone, Debug)]
struct Emf {
    id: Id,
    fixed: core::ops::Range<usize>,
    magnitude: usize,
    /// The first of the unknowns Re e₂, Im e₂, Re e₀, Im e₀ (asymmetric only).
    negative: Option<usize>,
}

impl Emf {
    /// Phase `k` of the negative (`sequence` 2: `E⁰_a·e^{+j2πk/3}`) or zero (`E⁰_a`) sequence.
    fn sequence(&self, fixed: &[C], k: usize, sequence: u8) -> C {
        let a = fixed.get(self.fixed.start).copied().unwrap_or_default();
        if sequence == 0 { a } else { a * math::polar(1.0, 2.0 * PI / 3.0 * k as f64) }
    }
}

/// A finished estimate before it becomes tables.
pub(crate) struct Outcome {
    pub case: Case,
    pub converged: crate::solve::Converged,
    pub table: MeasurementTable,
    /// The estimated unknowns.
    pub x: Vec<f64>,
    pub objective: f64,
    pub degrees_of_freedom: usize,
}

#[cfg(test)]
mod tests {
    use crate::math;
    use crate::model::{Measurement, Model};
    use crate::units::{v, var, w};
    use crate::{Grid, Options, Symmetry, Terminal};

    /// A four-wire LV feeder of 20 segments and 40 households behind a Dyn5 transformer,
    /// metered by the phase voltages at its head and, when `meters`, every household phase at
    /// its schedule.
    fn feeder(meters: bool) -> Grid {
        let k = 0.25;
        let (r, rm, x, xm) = (0.0254 * k, 0.006 * k, 0.0096 * k, 0.0036 * k);
        let line = |id: u32, from: u32, to: u32| {
            format!(
                r#"{{"id": {id}, "from": {from}, "to": {to}, "matrix": {{"conductors": ["a","b","c","n"],
                "r_ohm": [[{r},{rm},{rm},{rm}],[{rm},{r},{rm},{rm}],[{rm},{rm},{r},{rm}],[{rm},{rm},{rm},{r}]],
                "x_ohm": [[{x},{xm},{xm},{xm}],[{xm},{x},{xm},{xm}],[{xm},{xm},{x},{xm}],[{xm},{xm},{xm},{x}]]}}}}"#
            )
        };
        let lines: Vec<String> = (0..20).map(|k| line(100 + k, 2 + k, 3 + k)).collect();
        let nodes: Vec<String> = (2..=22)
            .map(|k| {
                let earth = if k == 2 { r#", "earthing": {"n": {}}"# } else { "" };
                format!(r#"{{"id": {k}, "u_rated_v": 400, "terminals": ["a","b","c","n"]{earth}}}"#)
            })
            .collect();
        let loads: Vec<String> = (0..40)
            .map(|h| {
                let p = 300 + 37 * (h % 9);
                format!(
                    r#"{{"id": {}, "node": {}, "p_w": [{p}, 500, 700], "q_var": [99, 165, 231]}}"#,
                    200 + h,
                    3 + h / 2
                )
            })
            .collect();
        let text = format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {}],
            "sources": [{{"id": 90, "node": 1}}],
            "transformers": [{{"id": 91, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
              "uk": 0.06, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
            "lines": [{}], "loads": [{}]}}"#,
            nodes.join(","),
            lines.join(","),
            loads.join(",")
        );
        let mut model: Model = serde_json::from_str(&text).unwrap();
        for (i, t) in Terminal::PHASES.into_iter().enumerate() {
            model.measurements.push(Measurement::voltage(5000 + i as i64, 2, v(231.0), v(0.5)).terminal(t));
        }
        if meters {
            for h in 0..40i64 {
                let p = [300.0 + 37.0 * (h % 9) as f64, 500.0, 700.0];
                let q = [99.0, 165.0, 231.0];
                for (k, t) in Terminal::PHASES.into_iter().enumerate() {
                    model.measurements.push(Measurement::Power {
                        id: 6000 + 3 * h + k as i64,
                        element: 200 + h,
                        side: None,
                        terminal: Some(t),
                        p: w(p[k]),
                        q: Some(var(q[k])),
                        sigma_p: w(1.0),
                        sigma_q: Some(var(1.0)),
                    });
                }
            }
        }
        Grid::new(model).unwrap()
    }

    /// The block factor solves every step of the feeder without the LU fallback.
    #[test]
    fn a_feeder_estimate_needs_no_lu_fallback() {
        let grid = feeder(false);
        super::FALLBACKS.with(|f| f.set(0));
        let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
        grid.estimate(&options).unwrap();
        assert_eq!(super::FALLBACKS.with(core::cell::Cell::get), 0);
    }

    /// Every household metered at its schedule, so the starting power flow fits the
    /// measurements but, stopped at 0.1 pu, violates Kirchhoff's law: the estimate still
    /// converges to the state of a converged start.
    #[test]
    fn a_rough_start_converges_to_the_same_estimate() {
        let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
        let good = feeder(true).estimate(&options).unwrap();
        super::START_OVERRIDE.with(|s| s.set(Some(0.1)));
        let rough = feeder(true).estimate(&options);
        super::START_OVERRIDE.with(|s| s.set(None));
        let rough = rough.unwrap();
        let (a, b) = (&good.solution().nodes().voltage, &rough.solution().nodes().voltage);
        let gap = a.iter().zip(b).map(|(x, y)| math::abs(x - y)).fold(0.0, f64::max);
        assert!(gap < 1e-4, "{gap} V");
    }

    /// A 10 kV radial tree of `nodes` nodes (lines of 0.1–0.6 km), a load at every node but
    /// the root, a voltage sensor at the root and a power sensor on every load at its
    /// schedule, read from Power Grid Model input.
    fn metered_tree(nodes: usize) -> Grid {
        let mut seed = 1u64;
        let mut uniform = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut node = vec![r#"{"id": 0, "u_rated": 10000.0}"#.to_string()];
        let (mut lines, mut loads, mut sensors) = (Vec::new(), Vec::new(), Vec::new());
        for k in 1..nodes {
            node.push(format!(r#"{{"id": {k}, "u_rated": 10000.0}}"#));
            let parent =
                (k.saturating_sub(40) as f64 + uniform() * (k - k.saturating_sub(40)) as f64) as usize;
            let len = 0.1 + 0.5 * uniform();
            lines.push(format!(
                r#"{{"id": {}, "from_node": {parent}, "to_node": {k}, "from_status": 1, "to_status": 1, "r1": {}, "x1": {}, "c1": {}, "tan1": 0.0, "i_n": 300.0}}"#,
                nodes + k,
                0.2 * len,
                0.1 * len,
                0.25e-6 * len
            ));
            let p = 2e3 + 1e4 * uniform();
            loads.push(format!(
                r#"{{"id": {}, "node": {k}, "status": 1, "type": 0, "p_specified": {p}, "q_specified": {}}}"#,
                3 * nodes + k,
                0.3 * p
            ));
            sensors.push(format!(
                r#"{{"id": {}, "measured_object": {}, "measured_terminal_type": 4, "power_sigma": 200.0, "p_measured": {p}, "q_measured": {}}}"#,
                4 * nodes + k,
                3 * nodes + k,
                0.3 * p
            ));
        }
        let text = format!(
            r#"{{"version": "1.0", "type": "input", "is_batch": false, "attributes": {{}}, "data": {{
            "node": [{}], "line": [{}], "sym_load": [{}],
            "source": [{{"id": {}, "node": 0, "status": 1, "u_ref": 1.03}}],
            "sym_voltage_sensor": [{{"id": {}, "measured_object": 0, "u_sigma": 20.0, "u_measured": 10300.0}}],
            "sym_power_sensor": [{}]}}}}"#,
            node.join(","),
            lines.join(","),
            loads.join(","),
            2 * nodes,
            4 * nodes,
            sensors.join(",")
        );
        Grid::from_pgm_json(&text).unwrap()
    }

    /// Every load metered at its schedule, so the starting power flow fits the measurements
    /// but, stopped at 0.1 pu, violates Kirchhoff's law: the estimate still converges, to the
    /// state of a converged start.
    #[test]
    fn a_tree_estimate_from_a_rough_start_converges() {
        let options = Options { symmetry: Symmetry::Symmetric, ..Options::default() };
        let good = metered_tree(1000).estimate(&options).unwrap();
        super::START_OVERRIDE.with(|s| s.set(Some(0.1)));
        let rough = metered_tree(1000).estimate(&options);
        super::START_OVERRIDE.with(|s| s.set(None));
        let rough = rough.unwrap();
        let (a, b) = (&good.solution().nodes().voltage, &rough.solution().nodes().voltage);
        let gap = a.iter().zip(b).map(|(x, y)| math::abs(x - y)).fold(0.0, f64::max);
        assert!(gap < 1e-3, "{gap} V");
    }
}

//! Sensitivities: how phase voltages and branch loadings change with power added at a node
//! and with the position of a tap changer, at the solved operating point.
//!
//! The converged state satisfies `F(V, S) = 0` with `F` the current balance of the Newton
//! solver (see `solve::newton`). By the implicit function theorem, a change `dS` of a load
//! moves the state by `J·dV = ∂i/∂S·dS`, `J` the Jacobian at the solution (Peschon, Piercy,
//! Tinney & Tveit 1968, IEEE Trans. PAS 87(8)). One factorization of `J` serves every site,
//! two right-hand sides each (P and Q). Phase voltages and branch currents follow from `dV`
//! (Christakou, Le Boudec, Paolone & Tomozei 2013, IEEE Trans. Smart Grid 4(2), for voltage and
//! current coefficients of unbalanced networks).
//!
//! A tap position `p` moves the state by `J·dV = −∂Y/∂p·V` by the same theorem (Peschon et al.
//! 1968), `∂Y/∂p` the derivative of the transformer's own admittance.
//!
//! The added power is a constant-power load, wye to the node's neutral (to earth without
//! one), on one phase or spread evenly over the node's phases, as in hosting capacity.
//! Inverter controls respond through their derivatives in `J`, held voltages stay held while
//! their generator is within its limits; tap positions are held, their effect has columns of its
//! own.

use crate::dense::Dense;
use crate::error::{Error, Problem};
use crate::hosting::{phase_rows, site_problems};
use crate::model::{ElementKind, Id, Model, Node, Side, Tap, Terminal};
use crate::network::{Network, Pin, S_BASE, hold};
use crate::results::loading_slopes;
use crate::solve::{Options, Symmetry, newton, pin_voltage};
use crate::units::Volts;
use crate::{Complex64 as C, Grid, Solution};
use faer::MatMut;

/// On which phases a site's power is added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SitePhase {
    /// Spread evenly over the node's phases.
    #[default]
    Spread,
    /// On one phase (a, b or c).
    One(Terminal),
    /// On each phase of the node in turn: one column per node and phase.
    Each,
}

/// Options of a sensitivity calculation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensitivityOptions {
    /// The nodes where power is added (default `None`: every energized node that has the
    /// phase).
    pub nodes: Option<Vec<Id>>,
    /// The phases the power is added on. One or each phase needs an asymmetric solve, which
    /// `Auto` then chooses.
    pub phase: SitePhase,
    /// The transformers whose taps get a column (default `None`: every transformer with a tap).
    pub transformers: Option<Vec<Id>>,
    /// Options of the power flow at the operating point.
    pub solve: Options,
}

/// Sensitivities at an operating point: per site (a column), the derivative of every phase
/// voltage and every branch loading with respect to the active and reactive power consumed
/// at the site. Generation is negative consumption: a watt of feed-in moves a voltage by
/// `−du_dp`. Per transformer with a tap, the derivative with respect to its position.
///
/// Matrices are stored column by column: the entry of row `r` and column `c` is at
/// `c·rows + r`, e.g. `du_dp[c * s.rows() + r]`.
#[derive(Clone, Debug)]
pub struct Sensitivities {
    /// The node of each site column.
    pub site: Vec<Id>,
    /// The phase of each site column; `None` where the power is spread over the phases.
    pub site_phase: Vec<Option<Terminal>>,
    /// The transformer of each tap column.
    pub transformer: Vec<Id>,
    /// The tap position at the operating point.
    pub position: Vec<i32>,
    /// The node of each voltage row.
    pub node: Vec<Id>,
    /// The phase of each voltage row.
    pub terminal: Vec<Terminal>,
    /// Phase voltage at the operating point, to the neutral where the node has one (V).
    pub u: Vec<f64>,
    /// `∂u/∂P` (V/W).
    pub du_dp: Vec<f64>,
    /// `∂u/∂Q` (V/var).
    pub du_dq: Vec<f64>,
    /// `∂u/∂p` (V per tap position), one column per transformer.
    pub du_dtap: Vec<f64>,
    /// The branch of each loading row, in the rows of [`Solution::branches`].
    pub branch: Vec<Id>,
    /// Loading at the operating point (NaN for links and branches without a rating).
    pub loading: Vec<f64>,
    /// `∂loading/∂P` (1/W), the derivative of the conductor that carries the loading.
    pub dloading_dp: Vec<f64>,
    /// `∂loading/∂Q` (1/var).
    pub dloading_dq: Vec<f64>,
    /// `∂loading/∂p` (per tap position), one column per transformer.
    pub dloading_dtap: Vec<f64>,
    /// The power flow at the operating point.
    pub solution: Solution,
}

impl Sensitivities {
    /// Number of voltage rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.node.len()
    }
    /// Number of branch rows.
    #[must_use]
    pub fn branches(&self) -> usize {
        self.branch.len()
    }
    /// The column of a site: of its power spread over the phases (`None`) or on one phase.
    #[must_use]
    pub fn column(&self, site: Id, phase: Option<Terminal>) -> Option<usize> {
        (0..self.site.len()).find(|&c| self.site[c] == site && self.site_phase[c] == phase)
    }
    /// The tap column of a transformer.
    #[must_use]
    pub fn tap_column(&self, transformer: Id) -> Option<usize> {
        self.transformer.iter().position(|&t| t == transformer)
    }
    /// The voltage row of a node phase.
    #[must_use]
    pub fn row(&self, node: Id, terminal: Terminal) -> Option<usize> {
        (0..self.rows()).find(|&r| self.node[r] == node && self.terminal[r] == terminal)
    }
}

/// Most entries of the voltage and loading rows times the columns: about 3 GB. Choose `nodes`
/// and `transformers` for larger grids.
const MAX_ENTRIES: usize = 100_000_000;

/// Right-hand sides per block: bounds the dense workspace (`2·pins × BLOCK`).
const BLOCK: usize = 64;

/// What moves the state: a watt or var at a site, or a tap position.
struct Drive {
    /// The change of the current balance at the free pins, per unit, with its sign turned.
    rhs: Vec<(usize, C)>,
    /// The transformer whose admittance changes: its stamp and the derivative.
    admittance: Option<(usize, Dense)>,
}

/// Per drive: the derivatives of the phase voltages and of the loadings.
type Columns = (Vec<f64>, Vec<f64>);

/// The transformers with a tap, or the chosen ones, by index, with the position of the operating
/// point.
fn positions(model: &Model, chosen: Option<&[Id]>, solution: &Solution) -> Vec<(usize, i32)> {
    let regulators = solution.regulators();
    let regulated = |id: Id| regulators.transformer.iter().position(|&t| t == id).map(|k| regulators.tap[k]);
    let position = |k: usize| {
        let t = model.transformers.get(k)?;
        Some((k, regulated(t.id).unwrap_or(t.tap?.pos)))
    };
    match chosen {
        None => (0..model.transformers.len()).filter_map(position).collect(),
        Some(ids) => ids
            .iter()
            .filter_map(|&id| position(model.transformers.iter().position(|t| t.id == id)?))
            .collect(),
    }
}

/// Chosen transformers that do not exist, have no tap or are given twice.
fn tap_problems(model: &Model, chosen: &[Id]) -> Vec<Problem> {
    let mut seen = std::collections::HashSet::new();
    let problem = |id, rule, message: String, fix| {
        Some(Problem::new(ElementKind::Transformer, Some(id), None, rule, message, fix))
    };
    let check = |&id: &Id| {
        if !seen.insert(id) {
            let message = format!("transformer {id} is given twice");
            return problem(id, "duplicate", message, "give each transformer once");
        }
        match model.transformers.iter().find(|t| t.id == id) {
            None => problem(
                id,
                "unknown_transformer",
                format!("transformer {id} does not exist"),
                "give the id of a transformer of the grid",
            ),
            Some(t) if t.tap.is_none() => problem(
                id,
                "missing_tap",
                format!("transformer {id} has no tap"),
                "give it a tap, or leave it out",
            ),
            Some(_) => None,
        }
    };
    chosen.iter().filter_map(check).collect()
}

/// The change of each tapped transformer's admittance per position: a central difference, at
/// 1e-5 of the rated voltage exact to about 1e-10. A stamp depends on its own tap only, so one
/// network with every tap moved serves all.
fn tap_admittances(
    grid: &Grid,
    net: &Network,
    taps: &[(usize, i32)],
) -> Result<Vec<Option<(usize, Dense)>>, Error> {
    const STEP: f64 = 1e-5;
    let moved = |sign: f64| {
        let mut model = grid.model().clone();
        for &(k, position) in taps {
            let t = &mut model.transformers[k];
            if let Some(tap) = &mut t.tap {
                let rated = if tap.side == Side::From { t.u1 } else { t.u2 };
                let size = Volts(tap.shift_at(position) + sign * STEP * rated.0);
                *tap = Tap { pos: 1, nom: 0, min: 0, max: 1, size, ..*tap };
            }
        }
        grid.network_of(&model, net.symmetric)
    };
    if taps.is_empty() {
        return Ok(Vec::new());
    }
    let (up, down) = (moved(1.0)?, moved(-1.0)?);
    let derivative = |&(k, position): &(usize, i32)| {
        let t = &grid.model().transformers[k];
        let stamp = net.transformer_stamps[k]?;
        let tap = t.tap?;
        let rated = if tap.side == Side::From { t.u1 } else { t.u2 };
        let step = (tap.shift_at(position + 1) - tap.shift_at(position)) / (2.0 * STEP * rated.0);
        let (a, b) = (&up.stamps[stamp].y, &down.stamps[stamp].y);
        Some((stamp, Dense::from_fn(a.rows, a.cols, |i, j| (a.get(i, j) - b.get(i, j)) * step)))
    };
    Ok(taps.iter().map(derivative).collect())
}

pub(crate) fn sensitivities(grid: &Grid, options: &SensitivityOptions) -> Result<Sensitivities, Error> {
    let model = grid.model();
    let one = if let SitePhase::One(phase) = options.phase { Some(phase) } else { None };
    let mut problems = site_problems(model, options.nodes.as_deref(), one);
    problems.extend(tap_problems(model, options.transformers.as_deref().unwrap_or_default()));
    let mut solve = options.solve;
    if options.phase != SitePhase::Spread {
        match solve.symmetry {
            Symmetry::Auto => solve.symmetry = Symmetry::Asymmetric,
            Symmetry::Symmetric => problems.push(Problem::new(
                ElementKind::Grid,
                None,
                Some("phase"),
                "needs_asymmetric",
                "a single-phase site needs an asymmetric solve",
                "leave the symmetry automatic or choose asymmetric",
            )),
            Symmetry::Asymmetric => {}
        }
    }
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    let state = grid.solve_state(&solve)?;
    let solution = grid.solution_of(&state, solve.tolerance);
    let (prep, case, x) = (&state.prep, &state.case, &state.converged.v);
    let net = &prep.network;
    let nodes = solution.nodes();

    let energized = |id: Id| (0..nodes.len()).any(|r| nodes.node[r] == id && nodes.energized[r]);
    // Each site as node and phase (`None`: spread), with the phases that carry the power.
    let mut sites: Vec<(Id, Option<Terminal>)> = Vec::new();
    let mut probes: Vec<Vec<Terminal>> = Vec::new();
    let chosen: Vec<&Node> = match &options.nodes {
        Some(list) => list.iter().filter_map(|id| model.nodes.iter().find(|n| n.id == *id)).collect(),
        None => model.nodes.iter().filter(|n| energized(n.id)).collect(),
    };
    for n in chosen {
        let phases: Vec<_> = n.terminals.iter().copied().filter(|t| t.phase_index().is_some()).collect();
        match options.phase {
            SitePhase::Spread => {
                sites.push((n.id, None));
                probes.push(if net.symmetric { vec![Terminal::A] } else { phases });
            }
            _ => {
                for p in phases.into_iter().filter(|&p| one.is_none_or(|one| one == p)) {
                    sites.push((n.id, Some(p)));
                    probes.push(vec![p]);
                }
            }
        }
    }
    let taps = positions(model, options.transformers.as_deref(), &solution);

    // The Jacobian at the solution, factorized once.
    let n = prep.size();
    let unknowns = newton::size(prep);
    let singular = || Error::Unsupported {
        what:
            "sensitivities at an operating point whose Jacobian is singular (at the voltage-collapse point)"
                .into(),
    };
    let factor = if n == 0 {
        None
    } else {
        let pattern = prep.jacobian().ok_or_else(singular)?;
        let mut values = Vec::new();
        let targets = hold::targets(net, &case.set, &case.status)?;
        newton::values_at(
            prep,
            case,
            &targets,
            x,
            &newton::admittance_values(prep),
            &mut Vec::new(),
            &mut values,
        );
        Some(pattern.factor(&values).map_err(|_| singular())?)
    };

    // Voltage rows: every energized phase, to its neutral.
    let phases = phase_rows(nodes);
    let row_voltage = |v: &[C], fixed: &[C], r: usize| {
        let row = &net.rows[r];
        pin_voltage(row.pin, v, fixed) * row.base * row.rotation
    };
    let zero_fixed = vec![C::new(0.0, 0.0); case.fixed.len()];
    let u: Vec<C> = phases
        .iter()
        .map(|&(_, _, r, nr)| {
            row_voltage(x, &case.fixed, r) - nr.map_or(C::new(0.0, 0.0), |nr| row_voltage(x, &case.fixed, nr))
        })
        .collect();
    let mut loading = Vec::new();
    crate::results::loadings(net, model, &case.fixed, x, &mut loading);
    // The matrices are dense: bound them before allocating.
    crate::Limits::check(
        "sensitivity entries",
        MAX_ENTRIES,
        (phases.len() + loading.len()).saturating_mul(sites.len() + taps.len()),
    )?;

    // The currents per watt and per var at each site: `I = conj(dS)/conj(u)` per connection,
    // drawn from the phase pin and returned through the reference.
    let pin_of = |node: Id, t: Terminal| {
        net.rows.iter().find(|r| r.node == node && r.terminal == t && r.energized).map(|r| r.pin)
    };
    let mut drives = Vec::with_capacity(2 * sites.len() + taps.len());
    for (&(site, _), phases) in sites.iter().zip(&probes) {
        let reference = if net.symmetric { None } else { pin_of(site, Terminal::N) };
        let reference = reference.unwrap_or(Pin::Earth);
        let share = if net.symmetric { 3.0 } else { phases.len() as f64 };
        let (mut active, mut reactive) = (Vec::new(), Vec::new());
        for from in phases.iter().filter_map(|&t| pin_of(site, t)) {
            let u = pin_voltage(from, x, &case.fixed) - pin_voltage(reference, x, &case.fixed);
            if u.norm() > 0.0 {
                let i = 1.0 / (share * S_BASE) / u.conj();
                for (pin, sign) in [(from, -1.0), (reference, 1.0)] {
                    if let Pin::Free(a) = pin {
                        active.push((a, sign * i));
                        reactive.push((a, sign * C::new(i.im, -i.re))); // conj(j)·i
                    }
                }
            }
        }
        drives.extend([active, reactive].map(|rhs| Drive { rhs, admittance: None }));
    }
    for admittance in tap_admittances(grid, net, &taps)? {
        let mut rhs = Vec::new();
        if let Some((stamp, dy)) = &admittance {
            let pins = &net.stamps[*stamp].pins;
            for (row, &pin) in dy.data.chunks(pins.len().max(1)).zip(pins) {
                if let Pin::Free(a) = pin {
                    let i: C = row.iter().zip(pins).map(|(y, &q)| y * pin_voltage(q, x, &case.fixed)).sum();
                    rhs.push((a, -i));
                }
            }
        }
        drives.push(Drive { rhs, admittance });
    }

    let columns: Vec<Option<Columns>> =
        crate::solve::batch::par_blocks(drives.len(), solve.threads, |range| {
            drives[range]
                .chunks(BLOCK)
                .flat_map(|block| {
                    let mut rhs = vec![0.0f64; unknowns * block.len()];
                    for (col, drive) in rhs.chunks_mut(unknowns.max(1)).zip(block) {
                        for &(a, i) in &drive.rhs {
                            col[2 * a] += i.re;
                            col[2 * a + 1] += i.im;
                        }
                    }
                    if let Some(f) = &factor {
                        f.solve(MatMut::from_column_major_slice_mut(&mut rhs, unknowns, block.len()));
                    }
                    if rhs.iter().any(|v| !v.is_finite()) {
                        return vec![None; block.len()];
                    }
                    let column = |(k, drive): (usize, &Drive)| {
                        let col = &rhs[k * unknowns..];
                        let dv: Vec<C> = (0..n).map(|i| C::new(col[2 * i], col[2 * i + 1])).collect();
                        let slope = |(&(_, _, r, nr), &u): (&(Id, Terminal, usize, Option<usize>), &C)| {
                            let du = row_voltage(&dv, &zero_fixed, r)
                                - nr.map_or(C::new(0.0, 0.0), |nr| row_voltage(&dv, &zero_fixed, nr));
                            if u.norm() > 0.0 { (u.conj() * du).re / u.norm() } else { 0.0 }
                        };
                        let mut loadings = Vec::with_capacity(loading.len());
                        let changed = drive.admittance.as_ref().map(|(stamp, dy)| (*stamp, dy));
                        loading_slopes(net, model, &case.fixed, x, &dv, changed, &mut loadings);
                        Some((phases.iter().zip(&u).map(slope).collect(), loadings))
                    };
                    block.iter().enumerate().map(column).collect::<Vec<_>>()
                })
                .collect()
        });
    if columns.len() < drives.len() {
        return Err(Error::Unsupported { what: "a worker thread stopped".into() });
    }
    // An ill-conditioned Jacobian can factorize and still give non-finite derivatives.
    let Some(columns) = columns.into_iter().collect::<Option<Vec<Columns>>>() else { return Err(singular()) };
    let [mut du_dp, mut du_dq, mut du_dtap] = [const { Vec::new() }; 3];
    let [mut dloading_dp, mut dloading_dq, mut dloading_dtap] = [const { Vec::new() }; 3];
    for (k, (voltages, loadings)) in columns.into_iter().enumerate() {
        let (du, dl) = match (k < 2 * sites.len(), k % 2) {
            (true, 0) => (&mut du_dp, &mut dloading_dp),
            (true, _) => (&mut du_dq, &mut dloading_dq),
            _ => (&mut du_dtap, &mut dloading_dtap),
        };
        du.extend(voltages);
        dl.extend(loadings);
    }
    Ok(Sensitivities {
        site: sites.iter().map(|s| s.0).collect(),
        site_phase: sites.iter().map(|s| s.1).collect(),
        transformer: taps.iter().map(|&(k, _)| model.transformers[k].id).collect(),
        position: taps.iter().map(|t| t.1).collect(),
        node: phases.iter().map(|p| p.0).collect(),
        terminal: phases.iter().map(|p| p.1).collect(),
        u: u.iter().map(|u| u.norm()).collect(),
        du_dp,
        du_dq,
        du_dtap,
        branch: solution.branches().id.clone(),
        loading,
        dloading_dp,
        dloading_dq,
        dloading_dtap,
        solution,
    })
}

//! Sensitivities: how phase voltages and branch loadings change with power added at a node,
//! at the solved operating point.
//!
//! The converged state satisfies `F(V, S) = 0` with `F` the current balance of the Newton
//! solver (see `solve::newton`). By the implicit function theorem, a change `dS` of a load
//! moves the state by `J·dV = ∂i/∂S·dS`, `J` the Jacobian at the solution (Peschon, Piercy,
//! Tinney & Tveit 1968, IEEE Trans. PAS 87(8)). One factorization of `J` serves every site,
//! two right-hand sides each (P and Q). Phase voltages and branch currents follow from `dV`
//! (Christakou, Le Boudec, Paolone & Tomozei 2013, IEEE Trans. Smart Grid 4(2), for voltage and
//! current coefficients of unbalanced networks).
//!
//! The added power is a constant-power load, wye to the node's neutral (to earth without
//! one), on one phase or spread evenly over the node's phases, as in hosting capacity.
//! Inverter controls respond through their derivatives in `J`, held voltages stay held while
//! their generator is within its limits; tap positions are held.

use crate::error::{Error, Problem};
use crate::hosting::{phase_rows, site_problems};
use crate::model::{ElementKind, Id, Terminal};
use crate::network::{Pin, S_BASE, hold};
use crate::results::loading_slopes;
use crate::solve::{Options, Symmetry, newton, pin_voltage};
use crate::{Complex64 as C, Grid, Solution};
use faer::MatMut;

/// Options of a sensitivity calculation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensitivityOptions {
    /// The nodes where power is added, one column each (default `None`: every energized
    /// node that has the phase).
    pub nodes: Option<Vec<Id>>,
    /// A single phase (a, b or c); `None` (default) spreads the power evenly over the node's
    /// phases. A single phase needs an asymmetric solve, which `Auto` then chooses.
    pub phase: Option<Terminal>,
    /// Options of the power flow at the operating point.
    pub solve: Options,
}

/// Sensitivities at an operating point: per site (a column), the derivative of every phase
/// voltage and every branch loading with respect to the active and reactive power consumed
/// at the site. Generation is negative consumption: a watt of feed-in moves a voltage by
/// `−du_dp`.
///
/// Matrices are stored column by column: the entry of row `r` and site column `c` is at
/// `c·rows + r`, e.g. `du_dp[c * s.rows() + r]`.
#[derive(Clone, Debug)]
pub struct Sensitivities {
    /// The node of each column.
    pub site: Vec<Id>,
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
    /// The branch of each loading row, in the rows of [`Solution::branches`].
    pub branch: Vec<Id>,
    /// Loading at the operating point (NaN for links and branches without a rating).
    pub loading: Vec<f64>,
    /// `∂loading/∂P` (1/W), the derivative of the conductor that carries the loading.
    pub dloading_dp: Vec<f64>,
    /// `∂loading/∂Q` (1/var).
    pub dloading_dq: Vec<f64>,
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
    /// The column of a site.
    #[must_use]
    pub fn column(&self, site: Id) -> Option<usize> {
        self.site.iter().position(|&s| s == site)
    }
    /// The voltage row of a node phase.
    #[must_use]
    pub fn row(&self, node: Id, terminal: Terminal) -> Option<usize> {
        (0..self.rows()).find(|&r| self.node[r] == node && self.terminal[r] == terminal)
    }
}

/// Most entries of the voltage and loading rows times the sites: about 3 GB for the four
/// matrices. Choose fewer sites (`nodes`) for larger grids.
const MAX_ENTRIES: usize = 100_000_000;

/// Sites per block of right-hand sides: bounds the dense workspace (`2·pins × 2·SITES`).
const SITES: usize = 32;

/// Per site column: `du_dp`, `du_dq`, `dloading_dp`, `dloading_dq`.
type Columns = [Vec<f64>; 4];

pub(crate) fn sensitivities(grid: &Grid, options: &SensitivityOptions) -> Result<Sensitivities, Error> {
    let model = grid.model();
    let mut problems = site_problems(model, options.nodes.as_deref(), options.phase);
    let mut solve = options.solve;
    if options.phase.is_some() {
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
    let has_phase = |id: Id| {
        model
            .nodes
            .iter()
            .find(|n| n.id == id)
            .is_some_and(|n| options.phase.is_none_or(|p| n.terminals.contains(&p)))
    };
    let sites: Vec<Id> = match &options.nodes {
        Some(list) => list.clone(),
        None => model.nodes.iter().map(|n| n.id).filter(|&id| energized(id) && has_phase(id)).collect(),
    };

    // The probe currents per watt and per var at each site: `I = conj(dS)/conj(u)` per
    // connection, drawn from the phase pin and returned through the reference.
    let pin_of = |node: Id, t: Terminal| {
        net.rows.iter().find(|r| r.node == node && r.terminal == t && r.energized).map(|r| r.pin)
    };
    let probes: Vec<Vec<(Pin, Pin, C)>> = sites
        .iter()
        .map(|&site| {
            let phases: Vec<Terminal> = match options.phase {
                Some(p) => vec![p],
                None if net.symmetric => vec![Terminal::A],
                None => model
                    .nodes
                    .iter()
                    .find(|n| n.id == site)
                    .map(|n| n.terminals.iter().copied().filter(|t| t.phase_index().is_some()).collect())
                    .unwrap_or_default(),
            };
            let reference = if net.symmetric { None } else { pin_of(site, Terminal::N) };
            let reference = reference.unwrap_or(Pin::Earth);
            let share = if net.symmetric { 3.0 } else { phases.len() as f64 };
            phases
                .iter()
                .filter_map(|&t| {
                    let from = pin_of(site, t)?;
                    let u = pin_voltage(from, x, &case.fixed) - pin_voltage(reference, x, &case.fixed);
                    (u.norm() > 0.0).then(|| (from, reference, 1.0 / (share * S_BASE) / u.conj()))
                })
                .collect()
        })
        .collect();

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
        (phases.len() + loading.len()).saturating_mul(sites.len()),
    )?;

    let columns: Vec<Option<Columns>> =
        crate::solve::batch::par_blocks(sites.len(), solve.threads, |range| {
            range
                .clone()
                .collect::<Vec<_>>()
                .chunks(SITES)
                .flat_map(|chunk| {
                    let cols = 2 * chunk.len();
                    let mut rhs = vec![0.0f64; unknowns * cols];
                    for (k, &s) in chunk.iter().enumerate() {
                        for &(from, to, i) in &probes[s] {
                            // Per watt: `i`; per var: `conj(j)·i = −j·i`.
                            for (c, di) in [(2 * k, i), (2 * k + 1, C::new(i.im, -i.re))] {
                                let col = &mut rhs[c * unknowns..(c + 1) * unknowns];
                                if let Pin::Free(a) = from {
                                    col[2 * a] -= di.re;
                                    col[2 * a + 1] -= di.im;
                                }
                                if let Pin::Free(b) = to {
                                    col[2 * b] += di.re;
                                    col[2 * b + 1] += di.im;
                                }
                            }
                        }
                    }
                    if let Some(f) = &factor {
                        f.solve(MatMut::from_column_major_slice_mut(&mut rhs, unknowns, cols));
                    }
                    if rhs.iter().any(|v| !v.is_finite()) {
                        return vec![None; chunk.len()];
                    }
                    let mut dv = vec![C::new(0.0, 0.0); n];
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(k, _)| {
                            let mut out: Columns = Default::default();
                            for (which, c) in [(0, 2 * k), (1, 2 * k + 1)] {
                                let col = &rhs[c * unknowns..(c + 1) * unknowns];
                                for (i, d) in dv.iter_mut().enumerate() {
                                    *d = C::new(col[2 * i], col[2 * i + 1]);
                                }
                                out[which] = phases
                                    .iter()
                                    .zip(&u)
                                    .map(|(&(_, _, r, nr), &u)| {
                                        let du = row_voltage(&dv, &zero_fixed, r)
                                            - nr.map_or(C::new(0.0, 0.0), |nr| {
                                                row_voltage(&dv, &zero_fixed, nr)
                                            });
                                        if u.norm() > 0.0 { (u.conj() * du).re / u.norm() } else { 0.0 }
                                    })
                                    .collect();
                                loading_slopes(net, model, &case.fixed, x, &dv, &mut out[2 + which]);
                            }
                            Some(out)
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        });
    if columns.len() < sites.len() {
        return Err(Error::Unsupported { what: "a worker thread stopped".into() });
    }
    // An ill-conditioned Jacobian can factorize and still give non-finite derivatives.
    let Some(columns) = columns.into_iter().collect::<Option<Vec<Columns>>>() else { return Err(singular()) };
    let (mut du_dp, mut du_dq, mut dloading_dp, mut dloading_dq) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for [a, b, c, d] in columns {
        du_dp.extend(a);
        du_dq.extend(b);
        dloading_dp.extend(c);
        dloading_dq.extend(d);
    }
    Ok(Sensitivities {
        site: sites,
        node: phases.iter().map(|p| p.0).collect(),
        terminal: phases.iter().map(|p| p.1).collect(),
        u: u.iter().map(|u| u.norm()).collect(),
        du_dp,
        du_dq,
        branch: solution.branches().id.clone(),
        loading,
        dloading_dp,
        dloading_dq,
        solution,
    })
}

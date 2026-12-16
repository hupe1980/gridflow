//! Solving: options, the automatic choice of symmetry and method, and the solve itself.

pub(crate) mod anderson;
pub(crate) mod batch;
pub(crate) mod fixed_point;
pub(crate) mod newton;

use crate::error::{Attempt, Error, NotConverged, SolveMethod, StopReason};
use crate::lu::{Factor, Pattern};
use crate::math;
use crate::model::{Connection, Model, PowerSpec, Terminal};
use crate::network::{Network, Owner, Pin, hold};
use fixed_point::{Column, State};
use num_complex::Complex64 as C;
use std::sync::OnceLock;

/// Symmetric (positive sequence, one conductor per node) or asymmetric (every conductor).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Symmetry {
    /// Asymmetric when the grid has a node with a neutral, without all three phases or with
    /// an earthing, a matrix line, or an unbalanced load or generator; symmetric otherwise.
    #[default]
    Auto,
    /// Balanced positive sequence: every load is spread evenly over the three phases.
    Symmetric,
    /// Every conductor, unbalanced loads, neutral and earthing.
    Asymmetric,
}

impl Symmetry {
    /// `auto`, `symmetric` or `asymmetric`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Symmetry::Auto => "auto",
            Symmetry::Symmetric => "symmetric",
            Symmetry::Asymmetric => "asymmetric",
        }
    }

    /// The symmetry `Auto` resolves to for `model`.
    #[must_use]
    pub fn resolve(self, model: &Model) -> Symmetry {
        match self {
            Symmetry::Auto if needs_asymmetric(model) => Symmetry::Asymmetric,
            Symmetry::Auto => Symmetry::Symmetric,
            s => s,
        }
    }
}

fn needs_asymmetric(model: &Model) -> bool {
    let balanced = |spec: &PowerSpec| match spec {
        PowerSpec::Total(_) => true,
        PowerSpec::PerPhase(v) => v.windows(2).all(|w| w.first() == w.get(1)) && v.len() == 3,
    };
    // Any earthing at a node: on a neutral it needs the conductor model; on a phase it is an
    // unbalanced connection to earth that a symmetric solve cannot represent.
    model.nodes.iter().any(|n| {
        n.has_neutral() || !n.earthing.is_empty() || !Terminal::PHASES.iter().all(|t| n.terminals.contains(t))
    }) || model.lines.iter().any(|l| l.matrix.is_some())
        || model.loads.iter().chain(&model.generators).any(|l| {
            !balanced(&l.p)
                || !balanced(&l.q)
                || l.phases.as_ref().is_some_and(|p| p.len() != 3)
                || (l.connection == Connection::Delta && l.phases.as_ref().is_some_and(|p| p.len() != 3))
        })
}

/// Which numerical method to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Method {
    /// Fixed point (accelerated); Newton when it does not converge, or at once when a
    /// generator holds a voltage.
    #[default]
    Auto,
    /// Fixed point only. It cannot hold a voltage: refused with a generator that does.
    FixedPoint,
    /// Newton only.
    Newton,
}

/// How tap regulators choose positions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Taps {
    /// A position whose controlled voltage lies in the band, the one nearest the given
    /// position.
    #[default]
    Band,
    /// The position with the lowest controlled voltage in the band.
    Lowest,
    /// The position with the highest controlled voltage in the band.
    Highest,
    /// No regulation: every tap stays at its given position.
    Hold,
}

impl Taps {
    /// `band`, `lowest`, `highest` or `hold`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Taps::Band => "band",
            Taps::Lowest => "lowest",
            Taps::Highest => "highest",
            Taps::Hold => "hold",
        }
    }
}

/// How to solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Symmetric, asymmetric or automatic (default).
    pub symmetry: Symmetry,
    /// Fixed point, Newton or automatic (default).
    pub method: Method,
    /// Largest voltage change per iteration at convergence, per unit (default 1e-8).
    pub tolerance: f64,
    /// Iteration limit per method (default 100 for the fixed point, 20 for Newton).
    pub max_iterations: Option<u32>,
    /// Anderson acceleration of the fixed point (default on).
    pub acceleration: bool,
    /// Worker threads for batches (default: all cores). Results do not depend on it.
    pub threads: Option<usize>,
    /// State estimation: relative standard deviation of the scheduled power of loads and
    /// generators without a power measurement (default 0.5; at least 100 VA per connection).
    pub pseudo_sigma: f64,
    /// How tap regulators choose positions (default [`Taps::Band`]).
    pub taps: Taps,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            symmetry: Symmetry::Auto,
            method: Method::Auto,
            tolerance: 1e-8,
            max_iterations: None,
            acceleration: true,
            threads: None,
            pseudo_sigma: 0.5,
            taps: Taps::Band,
        }
    }
}

impl Options {
    /// These options with the given symmetry.
    #[must_use]
    pub fn symmetry(self, symmetry: Symmetry) -> Options {
        Options { symmetry, ..self }
    }

    /// These options with the given method.
    #[must_use]
    pub fn method(self, method: Method) -> Options {
        Options { method, ..self }
    }

    /// These options with the given tap strategy.
    #[must_use]
    pub fn taps(self, taps: Taps) -> Options {
        Options { taps, ..self }
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(Error::invalid(crate::error::Problem::new(
                crate::model::ElementKind::Grid,
                None,
                Some("tolerance"),
                "not_positive",
                format!("tolerance {} is not a positive number", self.tolerance),
                "give a tolerance in per unit, e.g. 1e-8",
            )));
        }
        if !(self.pseudo_sigma.is_finite() && self.pseudo_sigma > 0.0) {
            return Err(Error::invalid(crate::error::Problem::new(
                crate::model::ElementKind::Grid,
                None,
                Some("pseudo_sigma"),
                "not_positive",
                format!("pseudo_sigma {} is not a positive number", self.pseudo_sigma),
                "give the relative uncertainty of scheduled powers, e.g. 0.5",
            )));
        }
        if self.max_iterations == Some(0) {
            return Err(Error::invalid(crate::error::Problem::new(
                crate::model::ElementKind::Grid,
                None,
                Some("max_iterations"),
                "not_positive",
                "max_iterations 0 allows no iteration",
                "give at least 1, or none for the defaults (100 fixed point, 20 Newton)",
            )));
        }
        Ok(())
    }

    pub(crate) fn limit(&self, method: SolveMethod) -> u32 {
        self.max_iterations.unwrap_or(match method {
            SolveMethod::FixedPoint => 100,
            SolveMethod::Newton => 20,
            SolveMethod::Wls => 30,
            SolveMethod::ShortCircuit | SolveMethod::Given => 1,
        })
    }
}

/// A network with its factorisations, built once per grid and mode.
pub(crate) struct Prepared {
    pub network: Network,
    pattern: Option<Pattern>,
    factor: Option<Factor<C>>,
    jacobian: OnceLock<Option<Pattern>>,
}

impl Prepared {
    pub fn new(network: Network) -> Prepared {
        let n = network.free_base.len();
        let pattern = Pattern::new(n, &network.y_entries).ok();
        let factor = pattern.as_ref().and_then(|p| p.factor(&network.y_values).ok());
        Prepared { network, pattern, factor, jacobian: OnceLock::new() }
    }

    /// A network derived from `like`'s by switching or taps: eliminated in `like`'s order
    /// restricted to the pins both share, the others last. Removing pins from an elimination
    /// order adds no fill on a radial grid and little on a meshed one, and saves the
    /// minimum-degree ordering per switching state. Pins are matched by owner in one pass
    /// (switching keeps the relative order of the pins that remain).
    pub fn like(network: Network, like: &Prepared) -> Prepared {
        let Some(order) = like.pattern.as_ref().map(Pattern::order) else {
            return Prepared::new(network);
        };
        let (base, new) = (&like.network.free_owner, &network.free_owner);
        // The new pin of each base pin, if any.
        let mut new_of_base = vec![usize::MAX; base.len()];
        let mut j = 0;
        for (i, owner) in new.iter().enumerate() {
            while j < base.len() && base[j] != *owner {
                j += 1;
            }
            if j == base.len() {
                return Prepared::new(network);
            }
            new_of_base[j] = i;
            j += 1;
        }
        let order: Vec<usize> = order.iter().map(|&p| new_of_base[p]).filter(|&i| i != usize::MAX).collect();
        let pattern = Pattern::with_order(network.free_base.len(), &network.y_entries, order).ok();
        let factor = pattern.as_ref().and_then(|p| p.factor(&network.y_values).ok());
        if factor.is_none() {
            return Prepared::new(network);
        }
        Prepared { network, pattern, factor, jacobian: OnceLock::new() }
    }

    pub fn factor(&self) -> Option<&Factor<C>> {
        let _ = &self.pattern;
        self.factor.as_ref()
    }

    pub fn jacobian(&self) -> Option<&Pattern> {
        self.jacobian.get_or_init(|| newton::pattern(self)).as_ref()
    }

    pub fn size(&self) -> usize {
        self.network.free_base.len()
    }

    /// The fill-reducing order of the free pins (the `k`-th pin eliminated first is
    /// `order[k]`), when the admittance pattern could be ordered.
    pub fn pin_order(&self) -> Option<&[usize]> {
        self.pattern.as_ref().map(Pattern::order)
    }
}

/// The inputs that change between scenarios: load powers, source voltages, statuses.
#[derive(Clone, Debug)]
pub(crate) struct Case {
    /// Power per injection (per unit).
    pub s: Vec<C>,
    /// Fixed pin voltages (per unit).
    pub fixed: Vec<C>,
    /// `−Y_LS·V_S`.
    pub b: Vec<C>,
    /// Per appliance: switched on.
    pub status: Vec<bool>,
    /// Positive overrides by model generator index. Empty or zero keeps the prepared rating.
    pub sn_va: Vec<f64>,
    pub q_max_var: Vec<f64>,
    /// Set points of the generators that hold a voltage (per unit), see
    /// [`crate::network::hold`].
    pub set: Vec<f64>,
    /// Given current drawn per injection (per unit) in place of its power: the units that
    /// feed a short circuit.
    pub drawn: Option<Vec<C>>,
}

impl Case {
    pub fn base(net: &Network, model: &Model) -> Case {
        let _ = model;
        let status = net.appliances.iter().map(|a| a.status).collect();
        let mut case = Case {
            s: net.injections.iter().map(|i| i.s).collect(),
            fixed: net.fixed.clone(),
            b: Vec::new(),
            status,
            sn_va: Vec::new(),
            q_max_var: Vec::new(),
            set: crate::network::hold::set_points(net),
            drawn: None,
        };
        crate::network::control::apply_p_controls(net, &mut case);
        case.update_b(net);
        case
    }

    pub fn update_b(&mut self, net: &Network) {
        self.b = vec![C::new(0.0, 0.0); net.free_base.len()];
        for &(r, c, y) in &net.ys {
            self.b[r] -= y * self.fixed[c];
        }
    }
}

#[inline]
pub(crate) fn pin_voltage(pin: Pin, v: &[C], fixed: &[C]) -> C {
    match pin {
        Pin::Free(i) => v.get(i).copied().unwrap_or_default(),
        Pin::Fixed(i) => fixed.get(i).copied().unwrap_or_default(),
        Pin::Earth | Pin::Open => C::new(0.0, 0.0),
    }
}

/// Current drawn by a load connection at across-voltage `u` (per unit), ZIP model
/// `I = conj(S_n)·(|u|/u_n)^k / ū` (IEEE Task Force on Load Representation 1993, IEEE TPWRS
/// 8(2)).
#[inline]
pub(crate) fn load_current(k: u8, vn: f64, s: C, u: C) -> C {
    if u == C::new(0.0, 0.0) {
        return C::new(0.0, 0.0);
    }
    let i = s.conj() / u.conj();
    match k {
        0 => i,
        1 => i * (math::abs(u) / vn),
        _ => i * (u.norm_sqr() / (vn * vn)),
    }
}

/// Currents injected into the free pins by all load connections at voltages `v`.
pub(crate) fn inject(net: &Network, case: &Case, v: &[C], out: &mut [C]) {
    let fixed = &case.fixed;
    let controlled;
    let s: &[C] = if crate::network::control::has_dynamic(net) {
        let mut e = Vec::with_capacity(case.s.len());
        crate::network::control::effective(net, case, v, &mut e);
        controlled = e;
        &controlled
    } else {
        &case.s
    };
    out.fill(C::new(0.0, 0.0));
    for (inj, &s) in net.injections.iter().zip(s) {
        if s == C::new(0.0, 0.0) {
            continue;
        }
        let u = pin_voltage(inj.from, v, fixed) - pin_voltage(inj.to, v, fixed);
        let i = load_current(inj.k, inj.vn, s, u);
        if let Pin::Free(a) = inj.from {
            out[a] -= i;
        }
        if let Pin::Free(b) = inj.to {
            out[b] += i;
        }
    }
}

/// A converged state and how it was reached.
#[derive(Clone, Debug)]
pub(crate) struct Converged {
    /// The free pin voltages, then the reactive power of every [`crate::network::hold::Hold`].
    pub v: Vec<C>,
    pub method: SolveMethod,
    pub iterations: u32,
    pub residuals: Vec<f64>,
}

pub(crate) fn attempt(
    net: &Network,
    method: SolveMethod,
    state: State,
    iterations: u32,
    residual: f64,
    worst: usize,
    mismatch: Option<(usize, f64)>,
) -> Attempt {
    let reason = match state {
        State::Failed(r) => r,
        _ => StopReason::IterationLimit,
    };
    let worst = match net.free_owner.get(worst) {
        Some(Owner::Node(id, t)) => Some((*id, *t)),
        _ => None,
    };
    let controls = worst
        .map(|(node, _)| {
            net.controls
                .iter()
                .filter(|c| c.dynamic())
                .filter_map(|c| net.appliances.get(c.appliance))
                .filter(|a| a.node == node)
                .map(|a| a.id)
                .chain(
                    net.holds
                        .iter()
                        .flat_map(|h| &h.members)
                        .filter(|m| net.appliances.get(m.appliance).is_some_and(|a| a.node == node))
                        .map(|m| m.id),
                )
                .collect()
        })
        .unwrap_or_default();
    let mismatch = mismatch.and_then(|(pin, pu)| match (net.free_owner.get(pin), net.free_base.get(pin)) {
        (Some(Owner::Node(id, t)), Some(base)) => Some((pu * crate::network::S_BASE / base, *id, *t)),
        _ => None,
    });
    Attempt { method, reason, iterations, residual, worst, controls, mismatch, at_limit: Vec::new() }
}

/// The no-load solution `Y_LL⁻¹·b`.
pub(crate) fn no_load(prep: &Prepared, case: &Case) -> Option<Vec<C>> {
    let mut x = case.b.clone();
    prep.factor()?.solve(&mut x);
    x.iter().all(|z| z.re.is_finite() && z.im.is_finite()).then_some(x)
}

fn singular(options: &Options, method: SolveMethod) -> Error {
    Error::NotConverged(Box::new(NotConverged {
        tolerance: options.tolerance,
        attempts: vec![Attempt {
            method,
            reason: StopReason::Singular,
            iterations: 0,
            residual: f64::INFINITY,
            worst: None,
            controls: Vec::new(),
            mismatch: None,
            at_limit: Vec::new(),
        }],
    }))
}

/// Whether only Newton can solve the network: a generator holds a voltage, an equation the
/// fixed point does not have.
///
/// # Errors
/// [`Error::Unsupported`] when the options ask for the fixed point.
pub(crate) fn newton_only(net: &Network, options: &Options) -> Result<bool, Error> {
    if net.holds.is_empty() {
        return Ok(options.method == Method::Newton);
    }
    if options.method == Method::FixedPoint {
        return Err(Error::Unsupported {
            what: "the fixed point on a grid whose generators hold a voltage; use the automatic method or Newton"
                .into(),
        });
    }
    Ok(true)
}

/// Newton for one case, after `attempts` failed.
pub(crate) fn newton_attempt(
    prep: &Prepared,
    case: &Case,
    options: &Options,
    mut attempts: Vec<Attempt>,
) -> Result<Converged, Error> {
    let targets = hold::targets(&prep.network, &case.set, &case.status)?;
    let net = &prep.network;
    let mut x0 = if targets.is_empty() {
        no_load(prep, case).unwrap_or_else(|| vec![C::new(1.0, 0.0); prep.size()])
    } else {
        // Turned with the first source, whose angle a scenario may set.
        let turn = match (case.fixed.first(), net.fixed.first()) {
            (Some(a), Some(b)) if math::abs(a * b.conj()) > 0.0 => a * b.conj() / math::abs(a * b.conj()),
            _ => C::new(1.0, 0.0),
        };
        net.flat.iter().map(|x| x * turn).collect()
    };
    let limit = options.limit(SolveMethod::Newton);
    let mut iterations = 0;
    let mut residuals = Vec::new();
    if let Some(open) = hold::open(&targets) {
        // The limits apply from the solution without them: where generators at their limits
        // leave two solutions, Newton from there finds the one with the high voltage.
        let mut free = x0.clone();
        free.extend(hold::start(&open));
        let out = newton::solve(prep, case, &open, free, options.tolerance, limit);
        if out.state == State::Converged {
            (x0, iterations, residuals) = (out.x, out.iterations, out.residuals);
            if hold::within(&targets, &x0, prep.size()) {
                return Ok(Converged { v: x0, method: SolveMethod::Newton, iterations, residuals });
            }
        }
    }
    if x0.len() == prep.size() {
        x0.extend(hold::start(&targets));
    }
    let mut out = newton::solve(prep, case, &targets, x0, options.tolerance, limit);
    out.iterations += iterations;
    residuals.append(&mut out.residuals);
    out.residuals = residuals;
    if out.state == State::Converged {
        return Ok(Converged {
            v: out.x,
            method: SolveMethod::Newton,
            iterations: out.iterations,
            residuals: out.residuals,
        });
    }
    let last = out.residuals.last().copied().unwrap_or(f64::INFINITY);
    let mut failed =
        attempt(net, SolveMethod::Newton, out.state, out.iterations, last, out.worst, out.mismatch);
    failed.at_limit = hold::at_limit(net, &targets, &case.status, &out.x, &case.fixed);
    attempts.push(failed);
    Err(Error::NotConverged(Box::new(NotConverged { tolerance: options.tolerance, attempts })))
}

/// Solve one case.
pub(crate) fn run(prep: &Prepared, case: &Case, options: &Options) -> Result<Converged, Error> {
    if prep.size() == 0 {
        return Ok(Converged {
            v: Vec::new(),
            method: SolveMethod::FixedPoint,
            iterations: 0,
            residuals: Vec::new(),
        });
    }
    if newton_only(&prep.network, options)? {
        if prep.factor().is_none() && prep.jacobian().is_none() {
            return Err(singular(options, SolveMethod::Newton));
        }
        return newton_attempt(prep, case, options, Vec::new());
    }
    let Some(factor) = prep.factor() else {
        return if options.method == Method::Auto {
            newton_attempt(
                prep,
                case,
                options,
                vec![Attempt {
                    method: SolveMethod::FixedPoint,
                    reason: StopReason::Singular,
                    iterations: 0,
                    residual: f64::INFINITY,
                    worst: None,
                    controls: Vec::new(),
                    mismatch: None,
                    at_limit: Vec::new(),
                }],
            )
        } else {
            Err(singular(options, SolveMethod::FixedPoint))
        };
    };
    let Some(x0) = no_load(prep, case) else { return Err(singular(options, SolveMethod::FixedPoint)) };
    let mut column = Column::new(x0, options.acceleration);
    let limit = options.limit(SolveMethod::FixedPoint);
    let mut g = vec![C::new(0.0, 0.0); prep.size()];
    while column.state == State::Running {
        inject(&prep.network, case, &column.x, &mut g);
        for (gi, bi) in g.iter_mut().zip(&case.b) {
            *gi += *bi;
        }
        factor.solve(&mut g);
        column.advance(&g, options.tolerance, limit);
    }
    if column.state == State::Converged {
        return Ok(Converged {
            v: column.x,
            method: SolveMethod::FixedPoint,
            iterations: column.iterations,
            residuals: column.residuals,
        });
    }
    let failed = attempt(
        &prep.network,
        SolveMethod::FixedPoint,
        column.state,
        column.iterations,
        column.last_residual(),
        column.worst,
        None,
    );
    if options.method == Method::Auto {
        newton_attempt(prep, case, options, vec![failed])
    } else {
        Err(Error::NotConverged(Box::new(NotConverged {
            tolerance: options.tolerance,
            attempts: vec![failed],
        })))
    }
}

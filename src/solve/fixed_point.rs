//! The fixed-point iteration on the admittance matrix (implicit Z-bus).
//!
//! With the free block `Y_LL` factorised once, `V⁺ = Y_LL⁻¹·(b + i(V))`, `b = −Y_LS·V_S`,
//! where `i(V)` are the load currents at the present voltages (Bolognani & Zampieri 2016, IEEE
//! TPWRS 31(1), §III; multiphase: Bernstein, Wang, Dall'Anese, Le Boudec & Zhao 2018, IEEE
//! TPWRS 33(6), §III). The start is the no-load solution `Y_LL⁻¹·b`, which carries every
//! transformer phase shift exactly. One iteration state per column lets a batch run many
//! scenarios in lockstep.

use super::anderson::Anderson;
use crate::error::StopReason;
use crate::math;
use num_complex::Complex64 as C;

/// Iterations without a new best residual before the attempt counts as stagnating.
pub(crate) const STAGNATION: u32 = 15;

/// A voltage change in per unit that no converging iteration makes: the attempt diverges.
const DIVERGED: f64 = 100.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    Running,
    Converged,
    Failed(StopReason),
}

/// The iteration state of one scenario.
pub(crate) struct Column {
    pub x: Vec<C>,
    anderson: Option<Anderson>,
    pub iterations: u32,
    pub residuals: Vec<f64>,
    best: f64,
    since_best: u32,
    pub state: State,
    pub worst: usize,
}

impl Column {
    pub fn new(x0: Vec<C>, acceleration: bool) -> Column {
        let n = x0.len();
        Column {
            x: x0,
            anderson: acceleration.then(|| Anderson::new(5, n)),
            iterations: 0,
            residuals: Vec::new(),
            best: f64::INFINITY,
            since_best: 0,
            state: State::Running,
            worst: 0,
        }
    }

    /// Take the image `g = G(x)` of the current iterate and decide.
    pub fn advance(&mut self, g: &[C], tolerance: f64, limit: u32) {
        let mut residual: f64 = 0.0;
        let mut finite = true;
        for (i, (gi, xi)) in g.iter().zip(&self.x).enumerate() {
            let d = math::abs(gi - xi);
            if !d.is_finite() {
                finite = false;
            }
            if d > residual {
                residual = d;
                self.worst = i;
            }
        }
        self.iterations += 1;
        if !finite {
            self.residuals.push(f64::INFINITY);
            self.state = State::Failed(StopReason::NonFinite);
            return;
        }
        self.residuals.push(residual);
        if residual <= tolerance {
            self.x.copy_from_slice(g);
            self.state = State::Converged;
            return;
        }
        if self.iterations >= limit {
            self.state = State::Failed(StopReason::IterationLimit);
            return;
        }
        if residual > DIVERGED {
            self.state = State::Failed(StopReason::Divergence);
            return;
        }
        if residual < self.best {
            self.best = residual;
            self.since_best = 0;
        } else {
            self.since_best += 1;
            if self.since_best >= STAGNATION {
                self.state = State::Failed(StopReason::Stagnation);
                return;
            }
        }
        match &mut self.anderson {
            Some(a) => {
                if residual > 10.0 * self.best {
                    a.reset();
                }
                a.step(&mut self.x, g);
            }
            None => self.x.copy_from_slice(g),
        }
    }

    pub fn last_residual(&self) -> f64 {
        self.residuals.last().copied().unwrap_or(f64::INFINITY)
    }
}

//! Taps shared by every step of a series.
//!
//! The taps are unknowns common to all steps, each step keeps its own state (multi-snapshot
//! state augmentation; Mojumdar, Cano & Orcajo 2021, IEEE TPWRS 36(4), §III, with the
//! continuous bounded tap of Stieners, Numair & Vanin 2026, arXiv 2612.06052, §2.2.2–2.2.3).
//! The joint problem `min Σₛ Jₛ(xₛ, p) + ‖p − p₀‖²_P` is solved by variable projection
//! (Golub & Pereyra 2003, *Inverse Problems* 19(2), §2): each step's state is eliminated by
//! estimating the step with the taps held at the current `p`, which gives the step's reduced
//! gradient and its Gauss–Newton information on the taps (the Schur complement of its state
//! block); the K×K sum of those is one Gauss–Newton step on the taps alone. Memory is K²
//! however many steps the series has.

use super::{Estimator, Values};
use crate::Error;
use crate::model::Model;
use crate::solve::{Case, Options};

/// The standard deviation (positions) of the prior that holds a tap at the series estimate
/// in one step's fit. The step's tap moves off the pin by `g·PIN²`: far enough that the
/// step's tolerance leaves its gradient `g` its digits, near enough that the information
/// carries the gradient back to the pin.
pub(crate) const PIN: f64 = 1e-2;

/// A step's gradient on the taps, its information and its state.
type StepInformation = (Vec<f64>, Vec<f64>, Vec<f64>);

impl Estimator {
    /// What one step says about the taps at `at` (positions): the gradient of the step's
    /// objective minimised over its state, its Gauss–Newton Hessian
    /// (row-major K×K), both of `½·Σ r²/σ²`, and the step's state, to start from at the next
    /// `at`. The step is estimated with each tap held at `at` by a prior of
    /// σ = [`PIN`]; with `C` the tap block of that estimate's covariance and `p̂` its taps, the
    /// step's own information is `C⁻¹ − I/PIN²` and its gradient at `at` is `−C⁻¹(p̂ − at)`.
    ///
    /// # Errors
    /// The step's own estimation error.
    pub(crate) fn tap_information(
        &self,
        model: &Model,
        case: &Case,
        values: &mut Values,
        at: &[f64],
        options: &Options,
        from: Option<&[f64]>,
    ) -> Result<StepInformation, Error> {
        for (&row, &p) in self.tap_rows.iter().zip(at) {
            values.z[row] = p;
            values.sigma[row] = PIN;
        }
        let (out, gain) = self.run_kept(model, case, values, options, from)?;
        let k = self.taps.len();
        let w = 1.0 / (PIN * PIN);
        let moved: Vec<f64> = self.taps.iter().zip(at).map(|(t, &p)| out.x[t.var] - p).collect();
        // The information from the run's last gain, fresh and at the pinned taps: the tap block
        // `C` of its inverse is `(H + I/PIN²)⁻¹`.
        let vars: Vec<usize> = self.taps.iter().map(|t| t.var).collect();
        let (mut solver, kkt) = if let Some(g) = gain {
            g
        } else {
            let mut kkt = Vec::new();
            (self.factorise(&out.x, values, &mut kkt)?, kkt)
        };
        let cov = match &solver {
            super::Solver::Ldlt(ldlt) => ldlt.inverse_block(&vars),
            super::Solver::Lu(_) => {
                let mut cov = vec![0.0; k * k];
                let mut e = vec![0.0; self.n + 2 * self.free];
                for (a, &va) in vars.iter().enumerate() {
                    e.fill(0.0);
                    e[va] = 1.0;
                    solver.solve_exact(&mut e, self, &kkt)?;
                    for (b, &vb) in vars.iter().enumerate() {
                        cov[a * k + b] = e[vb];
                    }
                }
                cov
            }
        };
        let mut info = inverse(cov, k).ok_or_else(super::not_observable)?;
        for a in 0..k {
            info[a * k + a] -= w;
        }
        // Held at `at` by the pin, the step's own gradient at p̂ is `−(p̂ − at)/PIN²` (the
        // tap enters Kirchhoff's law, so this is the multipliers' share too); carried to `at`
        // along the information.
        let gradient =
            (0..k).map(|a| -w * moved[a] - (0..k).map(|b| info[a * k + b] * moved[b]).sum::<f64>()).collect();
        Ok((gradient, info, out.x))
    }
}

/// The Cholesky factor `L` (lower, row-major) of the symmetric positive definite `a` (n×n),
/// in place; `None` when `a` is not positive definite.
pub(crate) fn cholesky(mut a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for j in 0..n {
        let d = a[j * n + j] - (0..j).map(|k| a[j * n + k] * a[j * n + k]).sum::<f64>();
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let s = a[i * n + j] - (0..j).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>();
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            a[i * n + j] = 0.0;
        }
    }
    Some(a)
}

/// Solve `L·Lᵀ·x = b` in place with the factor of [`cholesky`].
pub(crate) fn cholesky_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        b[i] = (b[i] - (0..i).map(|k| l[i * n + k] * b[k]).sum::<f64>()) / l[i * n + i];
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - (i + 1..n).map(|k| l[k * n + i] * b[k]).sum::<f64>()) / l[i * n + i];
    }
}

/// The inverse of the symmetric positive definite `a` (n×n, row-major).
pub(crate) fn inverse(a: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    let l = cholesky(a, n)?;
    let mut out = vec![0.0; n * n];
    let mut e = vec![0.0; n];
    for j in 0..n {
        e.fill(0.0);
        e[j] = 1.0;
        cholesky_solve(&l, n, &mut e);
        for i in 0..n {
            out[i * n + j] = e[i];
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_and_inverts() {
        let a = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let inv = inverse(a.clone(), 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let p: f64 = (0..3).map(|k| a[i * 3 + k] * inv[k * 3 + j]).sum();
                assert!((p - f64::from(u8::from(i == j))).abs() < 1e-12);
            }
        }
        assert!(cholesky(vec![1.0, 2.0, 2.0, 1.0], 2).is_none());
    }
}

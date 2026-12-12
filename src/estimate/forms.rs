//! Measurement functions as complex linear forms over the real unknowns.
//!
//! Every quantity the estimator measures is built from complex linear forms
//! `a(x) = Σ c_j·x_j` with complex coefficients over the real unknowns (real and imaginary
//! parts of pin voltages and connection currents, source magnitudes): a magnitude `|a|`, an
//! angle `arg a`, or a power `Σ a·conj(b)`. Their gradients are those of the measurement
//! Jacobian `H` of weighted least squares (Abur & Gómez Expósito 2004, *Power System State
//! Estimation: Theory and Implementation*, ch. 2), here in rectangular coordinates:
//! `∂|a|/∂x_j = Re(conj(a)·c_j)/|a|`, `∂ arg a/∂x_j = Im(conj(a)·c_j)/|a|²`,
//! `∂(a·conj b)/∂x_j = c_j^a·conj(b) + a·conj(c_j^b)`.

use crate::math;
use num_complex::Complex64 as C;

/// A complex linear form over a row's local unknowns: (local index, coefficient).
pub(crate) type Lin = Vec<(usize, C)>;

/// A measured function of the state.
#[derive(Clone, Debug)]
pub(crate) enum Form {
    /// `|a|`.
    Magnitude(Lin),
    /// `Re a`: a linear measurement.
    Real(Lin),
    /// `arg a + offset`.
    Angle(Lin, f64),
    /// The real (P) or imaginary (Q) part of `Σ a·conj(b)`.
    Power { pairs: Vec<(Lin, Lin)>, imag: bool },
}

fn eval(a: &Lin, x: &[f64]) -> C {
    a.iter().map(|&(l, c)| c * x.get(l).copied().unwrap_or_default()).sum()
}

impl Form {
    /// Every local index the form reads.
    pub fn locals(&self) -> Vec<usize> {
        let mut out: Vec<usize> = match self {
            Form::Magnitude(a) | Form::Real(a) | Form::Angle(a, _) => a.iter().map(|t| t.0).collect(),
            Form::Power { pairs, .. } => {
                pairs.iter().flat_map(|(a, b)| a.iter().chain(b)).map(|t| t.0).collect()
            }
        };
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Rewrite global indices to positions in `vars` (sorted, containing all of them).
    pub fn localize(&mut self, vars: &[usize]) {
        let fix = |a: &mut Lin| {
            for t in a.iter_mut() {
                t.0 = vars.binary_search(&t.0).unwrap_or(0);
            }
        };
        match self {
            Form::Magnitude(a) | Form::Real(a) | Form::Angle(a, _) => fix(a),
            Form::Power { pairs, .. } => {
                for (a, b) in pairs {
                    fix(a);
                    fix(b);
                }
            }
        }
    }

    /// The value at local unknowns `x`, and its gradient into `grad` (same length as `x`)
    /// when given.
    pub fn value(&self, x: &[f64], grad: Option<&mut [f64]>) -> f64 {
        match self {
            Form::Magnitude(a) => {
                let s = eval(a, x);
                let r = math::abs(s);
                if let Some(g) = grad {
                    g.fill(0.0);
                    if r > 0.0 {
                        for &(l, c) in a {
                            g[l] += (s.conj() * c).re / r;
                        }
                    }
                }
                r
            }
            Form::Real(a) => {
                if let Some(g) = grad {
                    g.fill(0.0);
                    for &(l, c) in a {
                        g[l] += c.re;
                    }
                }
                eval(a, x).re
            }
            Form::Angle(a, offset) => {
                let s = eval(a, x);
                let r2 = s.norm_sqr();
                if let Some(g) = grad {
                    g.fill(0.0);
                    if r2 > 0.0 {
                        for &(l, c) in a {
                            g[l] += (s.conj() * c).im / r2;
                        }
                    }
                }
                math::arg(s) + offset
            }
            Form::Power { pairs, imag } => {
                let part = |z: C| if *imag { z.im } else { z.re };
                let mut total = C::new(0.0, 0.0);
                let mut g = grad;
                if let Some(g) = g.as_deref_mut() {
                    g.fill(0.0);
                }
                for (a, b) in pairs {
                    let (sa, sb) = (eval(a, x), eval(b, x));
                    total += sa * sb.conj();
                    if let Some(g) = g.as_deref_mut() {
                        for &(l, c) in a {
                            g[l] += part(c * sb.conj());
                        }
                        for &(l, c) in b {
                            g[l] += part(sa * c.conj());
                        }
                    }
                }
                part(total)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(form: &Form, x: &[f64]) {
        let mut g = vec![0.0; x.len()];
        let f0 = form.value(x, Some(&mut g));
        for j in 0..x.len() {
            let mut y = x.to_vec();
            let h = 1e-7;
            y[j] += h;
            let d = (form.value(&y, None) - f0) / h;
            assert!((d - g[j]).abs() < 1e-5, "component {j}: {d} vs {}", g[j]);
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let a: Lin = vec![(0, C::new(1.0, 0.0)), (1, C::new(0.0, 1.0)), (2, C::new(0.3, -0.2))];
        let b: Lin = vec![(3, C::new(1.0, 0.0)), (4, C::new(0.0, 1.0)), (2, C::new(-0.5, 0.1))];
        let x = [0.98, -0.12, 1.03, 0.02, -0.01];
        check(&Form::Magnitude(a.clone()), &x);
        check(&Form::Angle(a.clone(), 0.5), &x);
        check(&Form::Power { pairs: vec![(a.clone(), b.clone())], imag: false }, &x);
        check(&Form::Power { pairs: vec![(a, b)], imag: true }, &x);
    }
}

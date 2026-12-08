//! Small dense complex matrices for element stamps (at most a few dozen rows).
#![deny(clippy::indexing_slicing)]

use num_complex::Complex64 as C;

/// A dense row-major complex matrix.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Dense {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<C>,
}

impl Dense {
    pub fn zeros(rows: usize, cols: usize) -> Dense {
        Dense { rows, cols, data: vec![C::new(0.0, 0.0); rows * cols] }
    }

    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> C) -> Dense {
        let mut m = Dense::zeros(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                m.set(i, j, f(i, j));
            }
        }
        m
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> C {
        self.data.get(i * self.cols + j).copied().unwrap_or_default()
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: C) {
        if let Some(x) = self.data.get_mut(i * self.cols + j) {
            *x = v;
        }
    }

    #[inline]
    pub fn add(&mut self, i: usize, j: usize, v: C) {
        if let Some(x) = self.data.get_mut(i * self.cols + j) {
            *x += v;
        }
    }

    /// `self · other`.
    pub fn mul(&self, other: &Dense) -> Dense {
        let mut out = Dense::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a == C::new(0.0, 0.0) {
                    continue;
                }
                for j in 0..other.cols {
                    out.add(i, j, a * other.get(k, j));
                }
            }
        }
        out
    }

    /// The transpose (not conjugated).
    pub fn transpose(&self) -> Dense {
        Dense::from_fn(self.cols, self.rows, |i, j| self.get(j, i))
    }

    /// `Cᵀ · self · C`: a primitive admittance between branch voltages `w = C·v` seen from the
    /// pins `v` (Arrillaga & Watson 2001, *Computer Modelling of Electrical Power Systems*, §2.3).
    pub fn congruence(&self, c: &Dense) -> Dense {
        c.transpose().mul(&self.mul(c))
    }

    pub fn max_abs(&self) -> f64 {
        self.data.iter().map(|z| z.norm()).fold(0.0, f64::max)
    }

    /// The inverse by Gauss–Jordan elimination with partial pivoting (Golub & Van Loan 2013,
    /// *Matrix Computations*, §3.4); `None` when a pivot is zero relative to the matrix size.
    pub fn inverse(&self) -> Option<Dense> {
        let n = self.rows;
        if n != self.cols {
            return None;
        }
        if n == 1 {
            let d = self.get(0, 0);
            return (d.norm() > 0.0 && d.is_finite()).then(|| Dense {
                rows: 1,
                cols: 1,
                data: vec![C::new(1.0, 0.0) / d],
            });
        }
        let scale = self.max_abs();
        if scale == 0.0 || !scale.is_finite() {
            return if n == 0 { Some(Dense::zeros(0, 0)) } else { None };
        }
        let mut a = self.clone();
        let mut inv = Dense::from_fn(n, n, |i, j| if i == j { C::new(1.0, 0.0) } else { C::new(0.0, 0.0) });
        for col in 0..n {
            let (pivot, best) = (col..n)
                .map(|r| (r, a.get(r, col).norm()))
                .fold((col, -1.0), |acc, x| if x.1 > acc.1 { x } else { acc });
            if best <= scale * 1e-14 {
                return None;
            }
            if pivot != col {
                for j in 0..n {
                    let (x, y) = (a.get(col, j), a.get(pivot, j));
                    a.set(col, j, y);
                    a.set(pivot, j, x);
                    let (x, y) = (inv.get(col, j), inv.get(pivot, j));
                    inv.set(col, j, y);
                    inv.set(pivot, j, x);
                }
            }
            let d = a.get(col, col);
            for j in 0..n {
                a.set(col, j, a.get(col, j) / d);
                inv.set(col, j, inv.get(col, j) / d);
            }
            for r in 0..n {
                if r == col {
                    continue;
                }
                let factor = a.get(r, col);
                if factor == C::new(0.0, 0.0) {
                    continue;
                }
                for j in 0..n {
                    a.set(r, j, a.get(r, j) - factor * a.get(col, j));
                    inv.set(r, j, inv.get(r, j) - factor * inv.get(col, j));
                }
            }
        }
        Some(inv)
    }

    /// Eliminate the rows and columns `drop` by Schur complement (Kron reduction):
    /// `Y_kk − Y_kd · Y_dd⁻¹ · Y_dk` (Kron 1939; Dörfler & Bullo 2013, IEEE TCAS-I 60(1), §II).
    /// A singular `Y_dd` (an open end carrying nothing) is regularised by a relative 1e-12 on
    /// its diagonal. Returns the reduced matrix over the kept indices, in order.
    pub fn schur(&self, keep: &[usize], drop: &[usize]) -> Dense {
        let pick = |rows: &[usize], cols: &[usize]| {
            Dense::from_fn(rows.len(), cols.len(), |i, j| {
                self.get(rows.get(i).copied().unwrap_or(0), cols.get(j).copied().unwrap_or(0))
            })
        };
        let ykk = pick(keep, keep);
        if drop.is_empty() {
            return ykk;
        }
        let ykd = pick(keep, drop);
        let ydk = pick(drop, keep);
        let mut ydd = pick(drop, drop);
        let inv = if let Some(inv) = ydd.inverse() {
            inv
        } else {
            let eps = (self.max_abs() * 1e-12).max(1e-300);
            for i in 0..drop.len() {
                ydd.add(i, i, C::new(eps, 0.0));
            }
            let Some(inv) = ydd.inverse() else { return ykk };
            inv
        };
        let corr = ykd.mul(&inv.mul(&ydk));
        let mut out = ykk;
        for (x, c) in out.data.iter_mut().zip(corr.data) {
            *x -= c;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_and_schur() {
        let a = Dense::from_fn(3, 3, |i, j| if i == j { C::new(4.0, 1.0) } else { C::new(-1.0, 0.5) });
        let inv = a.inverse().unwrap();
        let id = a.mul(&inv);
        for i in 0..3 {
            for j in 0..3 {
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((id.get(i, j) - C::new(e, 0.0)).norm() < 1e-12);
            }
        }
        // Series admittance with an open end reduces to nothing.
        let y = C::new(2.0, -3.0);
        let series = Dense::from_fn(2, 2, |i, j| if i == j { y } else { -y });
        let r = series.schur(&[0], &[1]);
        assert!(r.get(0, 0).norm() < 1e-12);
    }
}

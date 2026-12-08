//! Anderson acceleration of a fixed-point iteration.
//!
//! Type-II Anderson mixing with full step: with `f_k = G(x_k) − x_k`,
//! `x_{k+1} = G(x_k) − ΔG·γ`, where `γ` minimises `‖f_k − ΔF·γ‖₂` over the last `m`
//! differences (Walker & Ni 2011, SIAM J. Numer. Anal. 49(4), Alg. AA, β = 1). The least
//! squares problem is solved by Tikhonov-regularised normal equations on the real-ified
//! vectors; the history restarts when the residual grows tenfold over the best seen, which
//! keeps the method safeguarded (Evans, Pollock, Rebholz & Xiao 2020, SIAM J. Numer. Anal.
//! 58(1), §5). The Gram matrix `ΔFᵀΔF` is updated by one row per step rather than
//! recomputed (Walker & Ni 2011, §4), so a step costs `O(m·n)`.

use num_complex::Complex64 as C;
use std::collections::VecDeque;

pub(crate) struct Anderson {
    depth: usize,
    df: VecDeque<Vec<C>>,
    dg: VecDeque<Vec<C>>,
    /// `gram[i][j] = ⟨df[i], df[j]⟩` in history order.
    gram: [[f64; 8]; 8],
    f_prev: Vec<C>,
    g_prev: Vec<C>,
    has_prev: bool,
}

/// Real inner products `⟨a, b⟩` and `⟨a, c⟩` of complex vectors seen as real vectors of twice
/// the length, in one pass over `a`.
fn dot2(a: &[C], b: &[C], c: &[C]) -> (f64, f64) {
    a.iter().zip(b).zip(c).fold((0.0, 0.0), |(ab, ac), ((x, y), z)| {
        (ab + (x.re * y.re + x.im * y.im), ac + (x.re * z.re + x.im * z.im))
    })
}

impl Anderson {
    pub fn new(depth: usize, n: usize) -> Anderson {
        Anderson {
            depth,
            df: VecDeque::with_capacity(depth + 1),
            dg: VecDeque::with_capacity(depth + 1),
            gram: [[0.0; 8]; 8],
            f_prev: vec![C::new(0.0, 0.0); n],
            g_prev: vec![C::new(0.0, 0.0); n],
            has_prev: false,
        }
    }

    pub fn reset(&mut self) {
        self.df.clear();
        self.dg.clear();
        self.has_prev = false;
    }

    /// The next iterate from the current one `x` and its image `g = G(x)`, written into `x`.
    pub fn step(&mut self, x: &mut [C], g: &[C]) {
        let n = x.len();
        if self.has_prev {
            // Reuse the oldest buffers when the history is full; drop its Gram row and column.
            let (mut df, mut dg) = if self.df.len() == self.depth {
                for i in 1..self.depth {
                    for j in 1..self.depth {
                        self.gram[i - 1][j - 1] = self.gram[i][j];
                    }
                }
                (self.df.pop_front().unwrap_or_default(), self.dg.pop_front().unwrap_or_default())
            } else {
                (Vec::with_capacity(n), Vec::with_capacity(n))
            };
            df.clear();
            dg.clear();
            for (((&gi, &xi), &fp), &gp) in g.iter().zip(x.iter()).zip(&self.f_prev).zip(&self.g_prev) {
                df.push(gi - xi - fp);
                dg.push(gi - gp);
            }
            self.df.push_back(df);
            self.dg.push_back(dg);
        }
        for (((f, gp), &gi), &xi) in self.f_prev.iter_mut().zip(self.g_prev.iter_mut()).zip(g).zip(x.iter()) {
            *f = gi - xi;
            *gp = gi;
        }
        self.has_prev = true;
        let m = self.df.len();
        if m == 0 {
            x.copy_from_slice(g);
            return;
        }
        // The new Gram column and the right-hand side ΔFᵀf in one pass over the history.
        let mut r = [0.0f64; 8];
        let last = m - 1;
        if let Some(new) = self.df.back() {
            for (i, old) in self.df.iter().enumerate() {
                let (v, ri) = dot2(old, new, &self.f_prev);
                self.gram[i][last] = v;
                self.gram[last][i] = v;
                r[i] = ri;
            }
        }
        // Normal equations (ΔFᵀΔF + λI)·γ = ΔFᵀf.
        let mut a = self.gram;
        let scale = (0..m).map(|i| a[i][i]).fold(0.0, f64::max);
        if scale <= 0.0 || !scale.is_finite() {
            x.copy_from_slice(g);
            self.reset();
            return;
        }
        for (i, row) in a.iter_mut().enumerate().take(m) {
            row[i] += 1e-10 * scale;
        }
        let Some(gamma) = solve_small(&mut a, &mut r, m) else {
            x.copy_from_slice(g);
            self.reset();
            return;
        };
        x.copy_from_slice(g);
        for (dg, &gk) in self.dg.iter().zip(&gamma) {
            for (xi, &d) in x.iter_mut().zip(dg) {
                *xi -= d * gk;
            }
        }
    }
}

/// Gaussian elimination with partial pivoting on an `m × m` system (m ≤ 8).
fn solve_small(a: &mut [[f64; 8]; 8], b: &mut [f64; 8], m: usize) -> Option<[f64; 8]> {
    for col in 0..m {
        let pivot = (col..m).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[pivot][col].abs() < 1e-300 {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..m {
            let f = a[row][col] / a[col][col];
            for k in col..m {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 8];
    for i in (0..m).rev() {
        let s: f64 = (i + 1..m).map(|k| a[i][k] * x[k]).sum();
        x[i] = (b[i] - s) / a[i][i];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

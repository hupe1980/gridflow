//! Sparse LU over `faer`: a fixed pattern with a fill-reducing ordering computed once,
//! refilled values, and solves with many right-hand sides at once.
//!
//! Admittance matrices are structurally symmetric and very sparse, so the columns are
//! ordered by approximate minimum degree on the pattern of `A + Aᵀ` (Amestoy, Davis & Duff
//! 1996, SIAM J. Matrix Anal. Appl. 17(4)) and factorised by left-looking sparse LU with
//! partial pivoting (Gilbert & Peierls 1988, SIAM J. Sci. Stat. Comput. 9(5)), the
//! combination KLU uses for circuit matrices (Davis & Palamadai Natarajan 2010, ACM TOMS
//! 37(3), Algorithm 907).

use core::cell::RefCell;
use core::mem::MaybeUninit;

use faer::dyn_stack::{MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::linalg::temp_mat_scratch;
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LdltRef, SymbolicCholesky, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::linalg::lu::simplicial::{
    SimplicialLu, factorize_simplicial_numeric_lu, factorize_simplicial_numeric_lu_scratch,
};
use faer::sparse::{Argsort, Pair, SparseColMat, SymbolicSparseColMat};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par, Spec};

std::thread_local! {
    /// Scratch memory of factorisations and solves, grown to the largest request of the thread
    /// and reused: an iterative solve calls the triangular solve hundreds of times.
    static SCRATCH: RefCell<Vec<MaybeUninit<u8>>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` with at least `req` of scratch memory.
fn with_scratch<R>(req: StackReq, f: impl FnOnce(&mut MemStack) -> R) -> R {
    let need = req.unaligned_bytes_required();
    SCRATCH.with(|cell| {
        if let Ok(mut buffer) = cell.try_borrow_mut() {
            if buffer.len() < need {
                buffer.resize(need, MaybeUninit::uninit());
            }
            return f(MemStack::new(&mut buffer[..need]));
        }
        // Re-entered (not expected): a buffer of its own.
        let mut buffer = vec![MaybeUninit::uninit(); need];
        f(MemStack::new(&mut buffer))
    })
}

/// The linear system could not be factorised: the matrix is singular (or memory ran out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Singular;

/// A square sparsity pattern with its column ordering, filled with values in entry order.
pub(crate) struct Pattern {
    n: usize,
    entries: usize,
    symbolic: SymbolicSparseColMat<usize>,
    argsort: Argsort<usize>,
    perm: Vec<usize>,
    perm_inv: Vec<usize>,
}

impl Pattern {
    /// A pattern of `n × n` with the given (row, column) entries; duplicates are summed.
    pub fn new(n: usize, entries: &[(usize, usize)]) -> Result<Pattern, Singular> {
        let pairs: Vec<Pair<usize, usize>> = entries.iter().map(|&(r, c)| Pair::new(r, c)).collect();
        let (symbolic, argsort) =
            SymbolicSparseColMat::try_new_from_indices(n, n, &pairs).map_err(|_| Singular)?;
        let mut perm = vec![0; n];
        let mut perm_inv = vec![0; n];
        if n > 0 {
            with_scratch(amd::order_scratch::<usize>(n, symbolic.compute_nnz()), |stack| {
                amd::order(&mut perm, &mut perm_inv, symbolic.as_ref(), amd::Control::default(), stack)
            })
            .map_err(|_| Singular)?;
        }
        Ok(Pattern { n, entries: entries.len(), symbolic, argsort, perm, perm_inv })
    }

    /// The numeric LU of the pattern filled with `values` (one per entry, in entry order).
    pub fn factor<T: ComplexField + Copy>(&self, values: &[T]) -> Result<Factor<T>, Singular> {
        if values.len() != self.entries {
            return Err(Singular);
        }
        let n = self.n;
        let matrix = SparseColMat::new_from_argsort(self.symbolic.clone(), &self.argsort, values)
            .map_err(|_| Singular)?;
        let mut lu = SimplicialLu::new();
        let mut row_perm = vec![0; n];
        let mut row_perm_inv = vec![0; n];
        with_scratch(factorize_simplicial_numeric_lu_scratch::<usize, T>(n, n), |stack| {
            factorize_simplicial_numeric_lu(
                &mut row_perm,
                &mut row_perm_inv,
                &mut lu,
                matrix.as_ref(),
                self.col_perm(),
                stack,
            )
        })
        .map_err(|_| Singular)?;
        // A zero pivot leaves a zero on the diagonal of U and non-finite entries in L.
        let (l, u) = (lu.l_factor_unsorted(), lu.u_factor_unsorted());
        let pivots_nonzero = (0..n).all(|j| {
            u.row_idx_of_col_raw(j).iter().zip(u.val_of_col(j)).any(|(&i, v)| {
                i == j && T::abs1_impl(v) > T::Real::from_f64_impl(0.0) && T::is_finite_impl(v)
            })
        });
        if !(pivots_nonzero && l.val().iter().all(T::is_finite_impl) && u.val().iter().all(T::is_finite_impl))
        {
            return Err(Singular);
        }
        Ok(Factor {
            n,
            lu,
            row_perm,
            row_perm_inv,
            col_perm: self.perm.clone(),
            col_perm_inv: self.perm_inv.clone(),
        })
    }

    fn col_perm(&self) -> PermRef<'_, usize> {
        PermRef::new_checked(&self.perm, &self.perm_inv, self.n)
    }
}

/// A numeric LU factorisation `P·A·Q = L·U`.
pub(crate) struct Factor<T: ComplexField> {
    n: usize,
    lu: SimplicialLu<usize, T>,
    row_perm: Vec<usize>,
    row_perm_inv: Vec<usize>,
    col_perm: Vec<usize>,
    col_perm_inv: Vec<usize>,
}

impl<T: ComplexField + Copy> Factor<T> {
    /// Solve in place for every column of `rhs` (`n` rows).
    pub fn solve(&self, rhs: MatMut<'_, T>) {
        let (n, k) = (self.n, rhs.ncols());
        if rhs.nrows() != n || n == 0 || k == 0 {
            return;
        }
        let req = StackReq::any_of(&[
            faer::perm::permute_rows_in_place_scratch::<usize, T>(n, k),
            temp_mat_scratch::<T>(n, k),
        ]);
        with_scratch(req, |stack| {
            self.lu.solve_in_place_with_conj(
                PermRef::new_checked(&self.row_perm, &self.row_perm_inv, n),
                PermRef::new_checked(&self.col_perm, &self.col_perm_inv, n),
                Conj::No,
                rhs,
                Par::Seq,
                stack,
            );
        });
    }

    /// Solve in place for one vector of length `n`.
    pub fn solve_vec(&self, x: &mut [T]) {
        if x.len() == self.n {
            let n = self.n;
            self.solve(faer::MatMut::from_column_major_slice_mut(x, n, 1));
        }
    }
}

/// A symmetric quasi-definite pattern `[[A, Bᵀ], [B, 0]]` (rows from `split` on are
/// constraints) factorised as `LDLᵀ` after a small diagonal shift, `+ε` on the first block and
/// `−ε` on the second, relative to each row's largest entry. The shifted matrix is
/// quasi-definite, so every symmetric ordering factorises without pivoting (Vanderbei 1995,
/// SIAM J. Optim. 5(1)); iterative refinement against the unshifted matrix removes the shift
/// from the solution (Wilkinson 1963, *Rounding Errors in Algebraic Processes*, ch. 3).
pub(crate) struct Symmetric {
    split: usize,
    /// Per entry: its slot in the compressed columns (duplicates share one).
    slot: Vec<usize>,
    /// Per row: the slot of its diagonal.
    diagonal: Vec<usize>,
    symbolic: SymbolicSparseColMat<usize>,
    cholesky: SymbolicCholesky<usize>,
}

impl Symmetric {
    /// The pattern of `n × n` entries, each row with a diagonal entry; rows from `split` on are
    /// constraints. `None` when the pattern cannot be ordered.
    pub fn new(n: usize, entries: &[(usize, usize)], split: usize) -> Option<Symmetric> {
        // Entries bucketed by column (a counting sort), then by row within each column.
        let mut start = vec![0usize; n + 1];
        for &(r, c) in entries {
            if r >= n || c >= n {
                return None;
            }
            start[c + 1] += 1;
        }
        for c in 0..n {
            start[c + 1] += start[c];
        }
        let mut order = vec![0usize; entries.len()];
        let mut fill = start.clone();
        for (k, &(_, c)) in entries.iter().enumerate() {
            order[fill[c]] = k;
            fill[c] += 1;
        }
        let mut slot = vec![0; entries.len()];
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        for c in 0..n {
            let column = &mut order[start[c]..start[c + 1]];
            column.sort_unstable_by_key(|&k| entries[k].0);
            let mut last = None;
            for &k in column.iter() {
                let r = entries[k].0;
                if last != Some(r) {
                    row_idx.push(r);
                    last = Some(r);
                }
                slot[k] = row_idx.len() - 1;
            }
            col_ptr[c + 1] = row_idx.len();
        }
        let mut diagonal = vec![usize::MAX; n];
        for (c, d) in diagonal.iter_mut().enumerate() {
            let start = col_ptr[c];
            if let Some(p) = row_idx[start..col_ptr[c + 1]].iter().position(|&r| r == c) {
                *d = start + p;
            }
        }
        if diagonal.contains(&usize::MAX) {
            return None;
        }
        let symbolic = SymbolicSparseColMat::new_checked(n, n, col_ptr, None, row_idx);
        let cholesky = factorize_symbolic_cholesky(
            symbolic.as_ref(),
            faer::Side::Lower,
            SymmetricOrdering::Amd,
            CholeskySymbolicParams::default(),
        )
        .ok()?;
        Some(Symmetric { split, slot, diagonal, symbolic, cholesky })
    }

    /// The shifted `LDLᵀ` of the pattern filled with `values` (entry order, symmetric).
    pub fn factor(&self, values: &[f64]) -> Result<Ldlt<'_>, Singular> {
        const SHIFT: f64 = 1e-13;
        if values.len() != self.slot.len() {
            return Err(Singular);
        }
        let mut exact = vec![0.0; self.symbolic.row_idx().len()];
        for (&p, v) in self.slot.iter().zip(values) {
            exact[p] += v;
        }
        // The matrix is symmetric: a column's largest entry is its row's.
        let mut shifted = exact.clone();
        let mut norm = 0.0f64;
        for (c, &d) in self.diagonal.iter().enumerate() {
            let range = self.symbolic.col_range(c);
            let m = exact[range].iter().fold(0.0f64, |m, v| m.max(v.abs()));
            norm = norm.max(m);
            let m = if m > 0.0 { m } else { 1.0 };
            shifted[d] += if c < self.split { SHIFT * m } else { -SHIFT * m };
        }
        let matrix = faer::sparse::SparseColMatRef::new(self.symbolic.as_ref(), &shifted);
        let mut l = vec![0.0; self.cholesky.len_val()];
        let regularization = LdltRegularization {
            dynamic_regularization_signs: None,
            dynamic_regularization_delta: 0.0,
            dynamic_regularization_epsilon: 0.0,
        };
        with_scratch(
            self.cholesky.factorize_numeric_ldlt_scratch::<f64>(Par::Seq, Spec::default()),
            |stack| {
                self.cholesky
                    .factorize_numeric_ldlt(
                        &mut l,
                        matrix,
                        faer::Side::Lower,
                        regularization,
                        Par::Seq,
                        stack,
                        Spec::default(),
                    )
                    .map(|_| ())
            },
        )
        .map_err(|_| Singular)?;
        if !l.iter().all(|v| v.is_finite()) {
            return Err(Singular);
        }
        Ok(Ldlt { pattern: self, exact, l, norm })
    }
}

/// A shifted `LDLᵀ` factorisation with the unshifted matrix it refines against.
pub(crate) struct Ldlt<'a> {
    pattern: &'a Symmetric,
    /// Unshifted values in compressed-column order.
    exact: Vec<f64>,
    l: Vec<f64>,
    /// The largest entry of the unshifted matrix.
    norm: f64,
}

impl Ldlt<'_> {
    fn solve_shifted(&self, x: &mut [f64]) {
        let n = x.len();
        let ldlt = LdltRef::new(&self.pattern.cholesky, &self.l);
        with_scratch(self.pattern.cholesky.solve_in_place_scratch::<f64>(1, Par::Seq), |stack| {
            ldlt.solve_in_place_with_conj(
                Conj::No,
                MatMut::from_column_major_slice_mut(x, n, 1),
                Par::Seq,
                stack,
            );
        });
    }

    /// Solve in place; `false` when refinement does not reach the unshifted solution, a
    /// backward error `‖b − A·x‖ ≤ 1e-12·(‖A‖·‖x‖ + ‖b‖)` (Rigal & Gaches 1967, J. ACM 14(3)).
    pub fn solve_vec(&self, b: &mut [f64]) -> bool {
        let symbolic = &self.pattern.symbolic;
        let rhs = b.to_vec();
        let scale = rhs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        self.solve_shifted(b);
        let mut r = vec![0.0; b.len()];
        for _ in 0..8 {
            r.copy_from_slice(&rhs);
            for (c, &xc) in b.iter().enumerate() {
                let range = symbolic.col_range(c);
                for (&i, v) in symbolic.row_idx()[range.clone()].iter().zip(&self.exact[range]) {
                    r[i] -= v * xc;
                }
            }
            let residual = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let x = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            if !(residual.is_finite() && x.is_finite()) {
                return false;
            }
            if residual <= 1e-12 * (self.norm * x + scale) {
                return true;
            }
            self.solve_shifted(&mut r);
            for (x, d) in b.iter_mut().zip(&r) {
                *x += d;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C;

    #[test]
    fn solves_complex_with_duplicates() {
        let entries = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 0)];
        let p = Pattern::new(2, &entries).unwrap();
        let v = [C::new(1.0, 1.0), C::new(-1.0, 0.0), C::new(-1.0, 0.0), C::new(2.0, 0.0), C::new(1.0, 0.0)];
        let f = p.factor(&v).unwrap();
        let mut x = [C::new(1.0, 0.0), C::new(0.0, 0.0)];
        f.solve_vec(&mut x);
        // [[2+j, -1], [-1, 2]] x = [1, 0]
        let r0 = C::new(2.0, 1.0) * x[0] - x[1];
        let r1 = -x[0] + C::new(2.0, 0.0) * x[1];
        assert!((r0 - C::new(1.0, 0.0)).norm() < 1e-14 && r1.norm() < 1e-14);
    }

    #[test]
    fn pivots_on_a_zero_diagonal_and_refuses_a_singular_matrix() {
        // [[0, 1], [1, 0]]: needs a row exchange.
        let p = Pattern::new(2, &[(0, 0), (0, 1), (1, 0), (1, 1)]).unwrap();
        let one = C::new(1.0, 0.0);
        let zero = C::new(0.0, 0.0);
        let f = p.factor(&[zero, one, one, zero]).unwrap();
        let mut x = [C::new(2.0, 0.0), C::new(3.0, 0.0)];
        f.solve_vec(&mut x);
        assert!((x[0] - C::new(3.0, 0.0)).norm() < 1e-15 && (x[1] - C::new(2.0, 0.0)).norm() < 1e-15);
        assert!(p.factor(&[one, one, one, one]).is_err());
    }
}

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
use faer::linalg::temp_mat_scratch;
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::lu::simplicial::{
    SimplicialLu, factorize_simplicial_numeric_lu, factorize_simplicial_numeric_lu_scratch,
};
use faer::sparse::{Argsort, Pair, SparseColMat, SymbolicSparseColMat};
use faer::traits::ComplexField;
use faer::{Conj, MatMut, Par};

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

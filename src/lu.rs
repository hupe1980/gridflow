//! Sparse LU: a fixed pattern with a fill-reducing order computed once, refilled values, and
//! solves with many right-hand sides at once.
//!
//! Admittance matrices are structurally symmetric and very sparse. The columns are ordered by
//! approximate minimum degree on the pattern of `A + Aᵀ` (Amestoy, Davis & Duff 1996, SIAM J.
//! Matrix Anal. Appl. 17(4), see [`minimum_degree`]) and factorised by left-looking sparse LU,
//! whose work is proportional to the arithmetic (Gilbert & Peierls 1988, SIAM J. Sci. Stat.
//! Comput. 9(5)). Pivots are chosen by threshold partial pivoting that prefers the diagonal,
//! which keeps the order's low fill (Duff, Erisman & Reid 2017, *Direct Methods for Sparse
//! Matrices*, 2nd ed., §5.2.3 and §7.2), as circuit simulators do (Davis & Palamadai Natarajan
//! 2010, ACM TOMS 37(3), §2).
//!
//! The arithmetic is plain `f64` in a fixed order, without fused multiply-add and without
//! asking the processor what it supports: the same inputs give the same bits for any number of
//! threads and right-hand sides, on every processor a build runs on.

use core::ops::{AddAssign, Div, Mul, Sub};
use num_complex::Complex64;

/// A diagonal entry is the pivot unless it is this much smaller than the largest candidate.
const PIVOT_THRESHOLD: f64 = 1e-3;

/// Right-hand sides solved together: the loops over them compile to vector instructions.
const LANES: usize = 8;

/// No row, no column.
const NONE: u32 = u32::MAX;

/// The linear system could not be factorised: the matrix is singular.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Singular;

/// The numbers of a matrix: real or complex.
pub(crate) trait Scalar:
    Copy + Default + PartialEq + AddAssign + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    /// [`LANES`] numbers, one per right-hand side.
    type Lanes: Copy + Default;

    const ONE: Self;

    /// `|re| + |im|`, the size pivots are compared by.
    fn size(self) -> f64;

    fn get(lanes: &Self::Lanes, k: usize) -> Self;

    fn set(lanes: &mut Self::Lanes, k: usize, value: Self);

    /// `y − a·x` per lane.
    fn sub_mul(y: &mut Self::Lanes, a: Self, x: &Self::Lanes);

    /// `x·a` per lane.
    fn scale(x: &mut Self::Lanes, a: Self);
}

impl Scalar for f64 {
    type Lanes = [f64; LANES];

    const ONE: f64 = 1.0;

    #[inline]
    fn size(self) -> f64 {
        self.abs()
    }

    #[inline]
    fn get(lanes: &Self::Lanes, k: usize) -> f64 {
        lanes[k]
    }

    #[inline]
    fn set(lanes: &mut Self::Lanes, k: usize, value: f64) {
        lanes[k] = value;
    }

    #[inline]
    fn sub_mul(y: &mut Self::Lanes, a: f64, x: &Self::Lanes) {
        for (y, x) in y.iter_mut().zip(x) {
            *y -= a * x;
        }
    }

    #[inline]
    fn scale(x: &mut Self::Lanes, a: f64) {
        for x in x {
            *x *= a;
        }
    }
}

impl Scalar for Complex64 {
    /// Real parts, imaginary parts.
    type Lanes = [[f64; LANES]; 2];

    const ONE: Complex64 = Complex64::new(1.0, 0.0);

    #[inline]
    fn size(self) -> f64 {
        self.re.abs() + self.im.abs()
    }

    #[inline]
    fn get(lanes: &Self::Lanes, k: usize) -> Complex64 {
        Complex64::new(lanes[0][k], lanes[1][k])
    }

    #[inline]
    fn set(lanes: &mut Self::Lanes, k: usize, value: Complex64) {
        (lanes[0][k], lanes[1][k]) = (value.re, value.im);
    }

    #[inline]
    fn sub_mul(y: &mut Self::Lanes, a: Complex64, x: &Self::Lanes) {
        let ([yr, yi], [xr, xi]) = (y, x);
        for k in 0..LANES {
            yr[k] -= a.re * xr[k] - a.im * xi[k];
            yi[k] -= a.re * xi[k] + a.im * xr[k];
        }
    }

    #[inline]
    fn scale(x: &mut Self::Lanes, a: Complex64) {
        let [xr, xi] = x;
        for (r, i) in xr.iter_mut().zip(xi) {
            (*r, *i) = (a.re * *r - a.im * *i, a.re * *i + a.im * *r);
        }
    }
}

/// A square sparsity pattern with its column order, filled with values in entry order.
pub(crate) struct Pattern {
    n: usize,
    /// By columns: the rows of column `c` are `rows[starts[c]..starts[c + 1]]`.
    starts: Vec<u32>,
    rows: Vec<u32>,
    /// Where each entry's value is added.
    slots: Vec<u32>,
    order: Vec<usize>,
}

impl Pattern {
    /// A pattern of `n × n` with the given (row, column) entries; duplicates are summed.
    pub fn new(n: usize, entries: &[(usize, usize)]) -> Result<Pattern, Singular> {
        let mut pattern = Pattern::columns(n, entries)?;
        pattern.order = minimum_degree(n, entries);
        Ok(pattern)
    }

    /// A pattern of `n × n` with the given entries, eliminated in `order` (a permutation of
    /// `0..n`; `order[k]` is the `k`-th column) instead of a fresh minimum-degree order.
    pub fn with_order(n: usize, entries: &[(usize, usize)], order: Vec<usize>) -> Result<Pattern, Singular> {
        let mut seen = vec![false; n];
        for &c in &order {
            match seen.get_mut(c) {
                Some(s) if !*s => *s = true,
                _ => return Err(Singular),
            }
        }
        if order.len() != n {
            return Err(Singular);
        }
        let mut pattern = Pattern::columns(n, entries)?;
        pattern.order = order;
        Ok(pattern)
    }

    /// The entries by columns, without an order.
    fn columns(n: usize, entries: &[(usize, usize)]) -> Result<Pattern, Singular> {
        if n >= NONE as usize || 2 * entries.len() >= NONE as usize {
            return Err(Singular);
        }
        let mut starts = vec![0u32; n + 1];
        for &(r, c) in entries {
            if r >= n || c >= n {
                return Err(Singular);
            }
            starts[c + 1] += 1;
        }
        for c in 0..n {
            starts[c + 1] += starts[c];
        }
        // Entries sorted by column, then duplicates of a row joined at its first slot.
        let mut next = starts.clone();
        let mut sorted = vec![0u32; entries.len()];
        for (k, &(_, c)) in entries.iter().enumerate() {
            sorted[next[c] as usize] = k as u32;
            next[c] += 1;
        }
        let mut rows: Vec<u32> = Vec::with_capacity(entries.len());
        let mut slots = vec![0u32; entries.len()];
        let mut slot_of_row = vec![NONE; n];
        for c in 0..n {
            let (from, to) = (starts[c] as usize, starts[c + 1] as usize);
            let first = rows.len() as u32;
            for &k in &sorted[from..to] {
                let r = entries[k as usize].0;
                if slot_of_row[r] == NONE || slot_of_row[r] < first {
                    slot_of_row[r] = rows.len() as u32;
                    rows.push(r as u32);
                }
                slots[k as usize] = slot_of_row[r];
            }
            starts[c] = first;
        }
        starts[n] = rows.len() as u32;
        Ok(Pattern { n, starts, rows, slots, order: Vec::new() })
    }

    /// The column order: `order()[k]` is the `k`-th column eliminated.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// The numeric LU of the pattern filled with `values` (one per entry, in entry order).
    pub fn factor<T: Scalar>(&self, values: &[T]) -> Result<Factor<T>, Singular> {
        if values.len() != self.slots.len() {
            return Err(Singular);
        }
        let n = self.n;
        let mut a = vec![T::default(); self.rows.len()];
        for (&slot, &v) in self.slots.iter().zip(values) {
            a[slot as usize] += v;
        }
        let mut f = Factor {
            n,
            l: Columns::new(n, 2 * a.len()),
            u: Columns::new(n, 2 * a.len()),
            inverse_diagonal: Vec::with_capacity(n),
            row_at: vec![0; n],
            column_at: self.order.iter().map(|&c| c as u32).collect(),
        };
        // The pivot step of each row, once it is one.
        let mut step_of = vec![NONE; n];
        let mut x = vec![T::default(); n];
        // Rows marked with the step whose column reaches them.
        let mut mark = vec![NONE; n];
        let mut reach = Reach::default();
        for (k, &column) in self.order.iter().enumerate() {
            let range = self.starts[column] as usize..self.starts[column + 1] as usize;
            reach.run(&self.rows[range.clone()], k as u32, &step_of, &f.l, &mut mark);
            for (&r, &v) in self.rows[range.clone()].iter().zip(&a[range]) {
                x[r as usize] = v;
            }
            // Earlier steps in topological order: their rows hold the entries of U.
            for &r in reach.eliminated.iter().rev() {
                let (r, step) = (r as usize, step_of[r as usize]);
                let v = core::mem::take(&mut x[r]);
                for (i, l) in f.l.column(step as usize) {
                    x[i as usize] = x[i as usize] - l * v;
                }
                f.u.push(step, v);
            }
            f.u.close();
            let mut pivot = (NONE, 0.0f64);
            let mut diagonal = None;
            for &r in &reach.open {
                let size = x[r as usize].size();
                if size.is_nan() {
                    return Err(Singular);
                }
                if size > pivot.1 {
                    pivot = (r, size);
                }
                if r as usize == column {
                    diagonal = Some(size);
                }
            }
            if pivot.0 == NONE || !pivot.1.is_finite() {
                return Err(Singular);
            }
            let row = match diagonal {
                Some(size) if size >= PIVOT_THRESHOLD * pivot.1 => column,
                _ => pivot.0 as usize,
            };
            let inverse = T::ONE / core::mem::take(&mut x[row]);
            if !inverse.size().is_finite() {
                return Err(Singular);
            }
            step_of[row] = k as u32;
            f.row_at[k] = row as u32;
            f.inverse_diagonal.push(inverse);
            for &r in &reach.open {
                if r as usize != row {
                    f.l.push(r, core::mem::take(&mut x[r as usize]) * inverse);
                }
            }
            f.l.close();
        }
        // The rows of L by pivot step.
        for r in &mut f.l.index {
            *r = step_of[*r as usize];
        }
        Ok(f)
    }
}

/// The rows a column of `A` reaches through the columns of `L` found so far (Gilbert & Peierls
/// 1988, §3).
#[derive(Default)]
struct Reach {
    /// Rows that are pivots, each after the rows it updates (reverse topological order).
    eliminated: Vec<u32>,
    /// Rows still without a pivot.
    open: Vec<u32>,
    /// The path followed: a row and the position of its next neighbour in `L`.
    path: Vec<(u32, u32)>,
}

impl Reach {
    fn run<T: Copy>(&mut self, from: &[u32], step: u32, step_of: &[u32], l: &Columns<T>, mark: &mut [u32]) {
        self.eliminated.clear();
        self.open.clear();
        for &start in from {
            let mut visit = Some(start);
            loop {
                if let Some(r) = visit.take() {
                    if mark[r as usize] != step {
                        mark[r as usize] = step;
                        match step_of[r as usize] {
                            NONE => self.open.push(r),
                            s => self.path.push((r, l.starts[s as usize])),
                        }
                    }
                }
                let Some((r, next)) = self.path.last_mut() else { break };
                if *next < l.starts[step_of[*r as usize] as usize + 1] {
                    visit = Some(l.index[*next as usize]);
                    *next += 1;
                } else {
                    self.eliminated.push(*r);
                    self.path.pop();
                }
            }
        }
    }
}

/// Sparse columns, filled one after another.
#[derive(Clone)]
struct Columns<T> {
    starts: Vec<u32>,
    index: Vec<u32>,
    value: Vec<T>,
}

impl<T: Copy> Columns<T> {
    fn new(n: usize, capacity: usize) -> Columns<T> {
        let mut starts = Vec::with_capacity(n + 1);
        starts.push(0);
        Columns { starts, index: Vec::with_capacity(capacity), value: Vec::with_capacity(capacity) }
    }

    fn push(&mut self, index: u32, value: T) {
        self.index.push(index);
        self.value.push(value);
    }

    fn close(&mut self) {
        self.starts.push(self.index.len() as u32);
    }

    #[inline]
    fn column(&self, j: usize) -> impl DoubleEndedIterator<Item = (u32, T)> + '_ {
        let range = self.starts[j] as usize..self.starts[j + 1] as usize;
        self.index[range.clone()].iter().copied().zip(self.value[range].iter().copied())
    }
}

/// A numeric LU factorisation `P·A·Q = L·U`, its indices pivot steps.
pub(crate) struct Factor<T> {
    n: usize,
    /// Below the unit diagonal.
    l: Columns<T>,
    /// Above the diagonal.
    u: Columns<T>,
    inverse_diagonal: Vec<T>,
    /// The row and the column of `A` at each step.
    row_at: Vec<u32>,
    column_at: Vec<u32>,
}

impl<T: Scalar> Factor<T> {
    /// Solve in place for every column of `rhs`, each of length `n`, one after another.
    pub fn solve(&self, rhs: &mut [T]) {
        let n = self.n;
        if n == 0 || rhs.len() % n != 0 {
            return;
        }
        let mut blocks = rhs.chunks_exact_mut(n * LANES);
        let mut work: Vec<T::Lanes> = Vec::new();
        for block in &mut blocks {
            work.resize(n, T::Lanes::default());
            self.solve_lanes(block, &mut work);
        }
        let rest = blocks.into_remainder();
        if rest.len() > 2 * n {
            // A few columns cost as much as a full block.
            work.resize(n, T::Lanes::default());
            self.solve_lanes(rest, &mut work);
        } else {
            let mut work = Vec::new();
            for x in rest.chunks_exact_mut(n) {
                self.solve_one(x, &mut work);
            }
        }
    }

    fn solve_one(&self, x: &mut [T], work: &mut Vec<T>) {
        work.clear();
        work.extend(self.row_at.iter().map(|&r| x[r as usize]));
        for j in 0..self.n {
            let v = work[j];
            for (i, l) in self.l.column(j) {
                work[i as usize] = work[i as usize] - l * v;
            }
        }
        for j in (0..self.n).rev() {
            let v = work[j] * self.inverse_diagonal[j];
            work[j] = v;
            for (i, u) in self.u.column(j) {
                work[i as usize] = work[i as usize] - u * v;
            }
        }
        for (&c, &v) in self.column_at.iter().zip(work.iter()) {
            x[c as usize] = v;
        }
    }

    /// At most [`LANES`] columns together.
    fn solve_lanes(&self, rhs: &mut [T], work: &mut [T::Lanes]) {
        let n = self.n;
        for (lanes, &r) in work.iter_mut().zip(&self.row_at) {
            for (k, column) in rhs.chunks_exact(n).enumerate() {
                T::set(lanes, k, column[r as usize]);
            }
        }
        for j in 0..n {
            let v = work[j];
            for (i, l) in self.l.column(j) {
                T::sub_mul(&mut work[i as usize], l, &v);
            }
        }
        for j in (0..n).rev() {
            T::scale(&mut work[j], self.inverse_diagonal[j]);
            let v = work[j];
            for (i, u) in self.u.column(j) {
                T::sub_mul(&mut work[i as usize], u, &v);
            }
        }
        for (lanes, &c) in work.iter().zip(&self.column_at) {
            for (k, column) in rhs.chunks_exact_mut(n).enumerate() {
                column[c as usize] = T::get(lanes, k);
            }
        }
    }
}

impl Factor<Complex64> {
    /// The factors rearranged for selected entries of the inverse.
    pub fn sparse_inverse(&self) -> SparseInverse {
        let n = self.n;
        let mut starts = vec![0u32; n + 1];
        for &i in &self.u.index {
            starts[i as usize + 1] += 1;
        }
        for i in 0..n {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut u_rows = Columns {
            starts,
            index: vec![0; self.u.index.len()],
            value: vec![Complex64::default(); self.u.index.len()],
        };
        for j in 0..n {
            for (i, u) in self.u.column(j) {
                let at = &mut next[i as usize];
                (u_rows.index[*at as usize], u_rows.value[*at as usize]) = (j as u32, u);
                *at += 1;
            }
        }
        let steps = |at: &[u32]| {
            let mut step = vec![0; n];
            for (k, &i) in at.iter().enumerate() {
                step[i as usize] = k;
            }
            step
        };
        SparseInverse {
            n,
            l: self.l.clone(),
            u_rows,
            inverse_diagonal: self.inverse_diagonal.clone(),
            step_of_row: steps(&self.row_at),
            step_of_column: steps(&self.column_at),
        }
    }
}

/// Selected entries of `A⁻¹` from `P·A·Q = L·U` by the sparse vector method (Tinney,
/// Brandwajn & Chan 1985, IEEE TPAS 104(2)): `(A⁻¹)_rc = (U⁻ᵀ·e_r')ᵀ·(L⁻¹·e_c')` with `r'`, `c'`
/// the permuted indices. Both vectors are sparse, so an entry costs the nonzeros on two
/// elimination paths rather than two full triangular solves; the paths are followed in
/// increasing order from a heap (the reach of Gilbert & Peierls 1988, SIAM J. Sci. Stat.
/// Comput. 9(5)).
pub(crate) struct SparseInverse {
    n: usize,
    /// `L` by columns and `U` by rows, both without their diagonals.
    l: Columns<Complex64>,
    u_rows: Columns<Complex64>,
    inverse_diagonal: Vec<Complex64>,
    /// The pivot step of each row and column of `A`.
    step_of_row: Vec<usize>,
    step_of_column: Vec<usize>,
}

/// Work vectors of [`SparseInverse::block`], reused across calls.
#[derive(Default)]
pub(crate) struct SparseScratch {
    columns: Vec<(Vec<Complex64>, Vec<usize>)>,
    row: (Vec<Complex64>, Vec<usize>),
    queued: Vec<bool>,
    heap: std::collections::BinaryHeap<core::cmp::Reverse<usize>>,
    next: Vec<usize>,
}

impl SparseInverse {
    /// The block `(A⁻¹)_ij` for `i`, `j` in `idx`, row-major.
    pub fn block(&self, idx: &[usize], scratch: &mut SparseScratch) -> Vec<Complex64> {
        type C = Complex64;
        let n = self.n;
        let m = idx.len();
        scratch.queued.resize(n, false);
        while scratch.columns.len() < m {
            scratch.columns.push((Vec::new(), Vec::new()));
        }
        // y_c = L⁻¹·e_c' (unit lower: scatter along the columns of L).
        for (k, &c) in idx.iter().enumerate() {
            let (y, touched) = &mut scratch.columns[k];
            y.resize(n, C::new(0.0, 0.0));
            let start = self.step_of_row[c];
            y[start] = C::new(1.0, 0.0);
            Self::reach(
                start,
                &mut scratch.queued,
                &mut scratch.heap,
                &mut scratch.next,
                touched,
                |j, next| {
                    let yj = y[j];
                    for (i, l) in self.l.column(j) {
                        y[i as usize] -= l * yj;
                        next.push(i as usize);
                    }
                },
            );
        }
        let mut out = vec![C::new(0.0, 0.0); m * m];
        for (a, &r) in idx.iter().enumerate() {
            // w = U⁻ᵀ·e_r' (Uᵀ lower: scatter along the rows of U).
            let (w, touched) = &mut scratch.row;
            w.resize(n, C::new(0.0, 0.0));
            let start = self.step_of_column[r];
            w[start] = C::new(1.0, 0.0);
            Self::reach(
                start,
                &mut scratch.queued,
                &mut scratch.heap,
                &mut scratch.next,
                touched,
                |j, next| {
                    w[j] *= self.inverse_diagonal[j];
                    let wj = w[j];
                    for (i, u) in self.u_rows.column(j) {
                        w[i as usize] -= u * wj;
                        next.push(i as usize);
                    }
                },
            );
            for (b, (y, _)) in scratch.columns[..m].iter().enumerate() {
                out[a * m + b] = touched.iter().map(|&k| w[k] * y[k]).sum();
            }
            for &k in touched.iter() {
                w[k] = C::new(0.0, 0.0);
            }
        }
        for (y, touched) in &mut scratch.columns[..m] {
            for &k in touched.iter() {
                y[k] = C::new(0.0, 0.0);
            }
        }
        out
    }

    /// Visit the indices reachable from `start` in increasing order; `visit(j, next)` updates
    /// index `j` and lists the indices it reaches in `next`. `touched` lists every index
    /// visited.
    fn reach(
        start: usize,
        queued: &mut [bool],
        heap: &mut std::collections::BinaryHeap<core::cmp::Reverse<usize>>,
        next: &mut Vec<usize>,
        touched: &mut Vec<usize>,
        mut visit: impl FnMut(usize, &mut Vec<usize>),
    ) {
        touched.clear();
        heap.clear();
        heap.push(core::cmp::Reverse(start));
        queued[start] = true;
        while let Some(core::cmp::Reverse(j)) = heap.pop() {
            touched.push(j);
            next.clear();
            visit(j, next);
            for &i in next.iter() {
                if !queued[i] {
                    queued[i] = true;
                    heap.push(core::cmp::Reverse(i));
                }
            }
        }
        for &j in touched.iter() {
            queued[j] = false;
        }
    }
}

/// Variables by degree: doubly linked lists, the last one put in first.
struct Buckets {
    first: Vec<u32>,
    next: Vec<u32>,
    previous: Vec<u32>,
    degree: Vec<u32>,
    /// No list below is filled.
    lowest: usize,
}

impl Buckets {
    fn put(&mut self, i: u32, degree: u32) {
        let (d, k) = (degree as usize, i as usize);
        let old = core::mem::replace(&mut self.first[d], i);
        (self.next[k], self.previous[k], self.degree[k]) = (old, NONE, degree);
        if old != NONE {
            self.previous[old as usize] = i;
        }
        self.lowest = self.lowest.min(d);
    }

    fn remove(&mut self, i: u32) {
        let (next, previous) = (self.next[i as usize], self.previous[i as usize]);
        match previous {
            NONE => self.first[self.degree[i as usize] as usize] = next,
            p => self.next[p as usize] = next,
        }
        if next != NONE {
            self.previous[next as usize] = previous;
        }
    }

    /// Takes a variable of the lowest degree.
    fn take(&mut self) -> Option<u32> {
        while *self.first.get(self.lowest)? == NONE {
            self.lowest += 1;
        }
        let i = self.first[self.lowest];
        self.remove(i);
        Some(i)
    }
}

/// The neighbours of every variable, duplicates and the diagonal left out: those of `i` are
/// `list[starts[i]..][..length[i]]`.
fn neighbours(n: usize, entries: &[(usize, usize)]) -> (Vec<usize>, Vec<u32>, Vec<u32>) {
    let mut starts = vec![0usize; n + 1];
    for &(r, c) in entries.iter().filter(|(r, c)| r != c) {
        starts[r + 1] += 1;
        starts[c + 1] += 1;
    }
    for i in 0..n {
        starts[i + 1] += starts[i];
    }
    let mut list = vec![0u32; starts[n]];
    let mut length = vec![0u32; n];
    for &(r, c) in entries.iter().filter(|(r, c)| r != c) {
        for (a, b) in [(r, c), (c, r)] {
            list[starts[a] + length[a] as usize] = b as u32;
            length[a] += 1;
        }
    }
    let mut seen = vec![NONE; n];
    for i in 0..n {
        let mut kept = 0;
        for k in starts[i]..starts[i] + length[i] as usize {
            let j = list[k];
            if seen[j as usize] != i as u32 {
                seen[j as usize] = i as u32;
                list[starts[i] + kept] = j;
                kept += 1;
            }
        }
        length[i] = kept as u32;
    }
    (starts, list, length)
}

/// Moves variable `i` and those merged into it to `order`.
fn eliminate(i: usize, order: &mut Vec<usize>, merged: &mut [Vec<u32>]) {
    let mut next = order.len();
    order.push(i);
    while let Some(&i) = order.get(next) {
        order.extend(core::mem::take(&mut merged[i]).into_iter().map(|j| j as usize));
        next += 1;
    }
}

/// A fill-reducing elimination order of the pattern of `A + Aᵀ` by approximate minimum degree
/// on the quotient graph (Amestoy, Davis & Duff 1996, SIAM J. Matrix Anal. Appl. 17(4)): an
/// eliminated variable becomes an element that stands for the clique of its neighbours; elements
/// next to a new one are absorbed (§2), degrees are bounded from above by the sizes of the
/// elements outside the new one (§4), and variables with the same neighbours are eliminated
/// together (§3).
fn minimum_degree(n: usize, entries: &[(usize, usize)]) -> Vec<usize> {
    let (starts, mut list, mut length) = neighbours(n, entries);
    // The elements next to a variable; the variables of an element.
    let mut elements: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n];
    // How many columns a variable stands for (0: eliminated or merged), and which others.
    let mut weight = vec![1u32; n];
    let mut merged: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut queue = Buckets {
        first: vec![NONE; n],
        next: vec![NONE; n],
        previous: vec![NONE; n],
        degree: vec![0; n],
        lowest: 0,
    };
    for i in (0..n).rev() {
        queue.put(i as u32, length[i]);
    }
    let mut mark = vec![NONE; n];
    // Per element: the pivot that measured it last, and its weight outside that pivot's element.
    let mut outside = vec![(NONE, 0u32); n];
    let mut keys: Vec<(u64, u32)> = Vec::new();
    let mut stamps = vec![0u64; n];
    let mut stamp = 0;
    let mut order = Vec::with_capacity(n);
    while let Some(p) = queue.take() {
        let pivot = p as usize;
        // The new element: the neighbours of the pivot and of the elements it absorbs.
        mark[pivot] = p;
        let mut element = Vec::new();
        let mut total = 0;
        let mut add = |from: &[u32], element: &mut Vec<u32>| {
            for &i in from {
                if weight[i as usize] > 0 && mark[i as usize] != p {
                    mark[i as usize] = p;
                    total += weight[i as usize];
                    element.push(i);
                }
            }
        };
        add(&list[starts[pivot]..][..length[pivot] as usize], &mut element);
        for e in core::mem::take(&mut elements[pivot]) {
            add(&core::mem::take(&mut members[e as usize]), &mut element);
        }
        eliminate(pivot, &mut order, &mut merged);
        weight[pivot] = 0;
        // The weight of each neighbouring element outside the new one; an absorbed one is empty.
        for &i in &element {
            for &e in &elements[i as usize] {
                let e = e as usize;
                if outside[e].0 != p {
                    outside[e] = (p, members[e].iter().map(|&j| weight[j as usize]).sum());
                }
                outside[e].1 = outside[e].1.saturating_sub(weight[i as usize]);
            }
        }
        keys.clear();
        for &v in &element {
            let i = v as usize;
            queue.remove(v);
            // The new element stands for the edges between its variables; an element with
            // nothing outside it is part of it.
            let own = &mut list[starts[i]..][..length[i] as usize];
            let (mut kept, mut beyond, mut hash) = (0, 0, 0u64);
            for k in 0..own.len() {
                let j = own[k];
                if weight[j as usize] > 0 && mark[j as usize] != p {
                    own[kept] = j;
                    kept += 1;
                    beyond += weight[j as usize];
                    hash = hash.wrapping_add(u64::from(j) + 1);
                }
            }
            length[i] = kept as u32;
            elements[i].retain(|&e| {
                let size = outside[e as usize].1;
                beyond += size;
                hash = hash.wrapping_add(if size > 0 { u64::from(e) + 1 } else { 0 });
                size > 0
            });
            if beyond == 0 {
                // Nothing but the new element: eliminating it now adds no fill.
                eliminate(i, &mut order, &mut merged);
                total -= weight[i];
                weight[i] = 0;
                continue;
            }
            queue.degree[i] = queue.degree[i].min(beyond);
            elements[i].push(p);
            keys.push((hash, v));
        }
        // Variables with the same neighbours become one.
        keys.sort_unstable();
        for a in 0..keys.len() {
            let (hash, i) = (keys[a].0, keys[a].1 as usize);
            if weight[i] == 0 {
                continue;
            }
            let mut compared = false;
            for &(_, j) in keys[a + 1..].iter().take_while(|(other, _)| *other == hash) {
                let j = j as usize;
                if weight[j] == 0 || length[j] != length[i] || elements[j].len() != elements[i].len() {
                    continue;
                }
                if !compared {
                    compared = true;
                    stamp += 1;
                    for &x in list[starts[i]..][..length[i] as usize].iter().chain(&elements[i]) {
                        stamps[x as usize] = stamp;
                    }
                }
                let same = |x: &u32| stamps[*x as usize] == stamp;
                if list[starts[j]..][..length[j] as usize].iter().chain(&elements[j]).all(same) {
                    weight[i] += weight[j];
                    weight[j] = 0;
                    merged[i].push(j as u32);
                    elements[j] = Vec::new();
                }
            }
        }
        element.retain(|&i| weight[i as usize] > 0);
        let left = (n - order.len()) as u32;
        for &i in &element {
            let k = i as usize;
            let within = total - weight[k];
            queue.put(i, (queue.degree[k] + within).min(left - weight[k]));
        }
        members[pivot] = element;
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math;
    use num_complex::Complex64 as C;

    #[test]
    fn solves_complex_with_duplicates() {
        let entries = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 0)];
        let p = Pattern::new(2, &entries).unwrap();
        let v = [C::new(1.0, 1.0), C::new(-1.0, 0.0), C::new(-1.0, 0.0), C::new(2.0, 0.0), C::new(1.0, 0.0)];
        let f = p.factor(&v).unwrap();
        let mut x = [C::new(1.0, 0.0), C::new(0.0, 0.0)];
        f.solve(&mut x);
        // [[2+j, -1], [-1, 2]] x = [1, 0]
        let r0 = C::new(2.0, 1.0) * x[0] - x[1];
        let r1 = -x[0] + C::new(2.0, 0.0) * x[1];
        assert!(math::abs(r0 - C::new(1.0, 0.0)) < 1e-14 && math::abs(r1) < 1e-14);
    }

    /// Selected entries of the inverse equal those of full solves, on a sparse non-symmetric
    /// matrix whose zero diagonal forces row exchanges.
    #[test]
    fn sparse_inverse_entries_agree_with_full_solves() {
        let n = 12;
        let mut entries = Vec::new();
        let mut values = Vec::new();
        for i in 0..n {
            let d = if i % 4 == 1 { 0.0 } else { 3.0 + i as f64 };
            entries.push((i, i));
            values.push(C::new(d, 0.5));
            for (j, v) in [((i + 1) % n, C::new(-1.0, 0.2)), ((i * 5 + 3) % n, C::new(0.3, -0.7))] {
                if j != i {
                    entries.push((i, j));
                    values.push(v);
                    entries.push((j, i));
                    values.push(v * 0.6);
                }
            }
        }
        let f = Pattern::new(n, &entries).unwrap().factor(&values).unwrap();
        let inverse = f.sparse_inverse();
        let mut scratch = SparseScratch::default();
        for idx in [vec![0usize, 1, 2], vec![7, 3], vec![11, 5, 9, 1]] {
            let block = inverse.block(&idx, &mut scratch);
            for (b, &c) in idx.iter().enumerate() {
                let mut x = vec![C::new(0.0, 0.0); n];
                x[c] = C::new(1.0, 0.0);
                f.solve(&mut x);
                for (a, &r) in idx.iter().enumerate() {
                    assert!(math::abs(block[a * idx.len() + b] - x[r]) < 1e-13, "({r}, {c})");
                }
            }
        }
    }

    #[test]
    fn pivots_on_a_zero_diagonal_and_refuses_a_singular_matrix() {
        // [[0, 1], [1, 0]]: needs a row exchange.
        let p = Pattern::new(2, &[(0, 0), (0, 1), (1, 0), (1, 1)]).unwrap();
        let one = C::new(1.0, 0.0);
        let zero = C::new(0.0, 0.0);
        let f = p.factor(&[zero, one, one, zero]).unwrap();
        let mut x = [C::new(2.0, 0.0), C::new(3.0, 0.0)];
        f.solve(&mut x);
        assert!(math::abs(x[0] - C::new(3.0, 0.0)) < 1e-15 && math::abs(x[1] - C::new(2.0, 0.0)) < 1e-15);
        assert!(p.factor(&[one, one, one, one]).is_err());
    }

    /// A small deterministic generator (`SplitMix64`; Steele, Lea & Flood 2014, OOPSLA).
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n as u64) as usize
        }

        fn number(&mut self) -> f64 {
            self.below(2001) as f64 / 1000.0 - 1.0
        }
    }

    /// Random matrices, from nearly empty to dense, without a symmetric structure, with
    /// duplicates and zeros on the diagonal: the residual is at rounding level, and a column's
    /// solution has the same bits alone and among others.
    #[test]
    fn solves_random_systems() {
        let mut rng = Rng(7);
        let mut solved = 0;
        for trial in 0..400 {
            let n = 1 + rng.below(60);
            let mut entries: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + trial) % n)).collect();
            let mut values: Vec<f64> = (0..n).map(|_| 1.0 + rng.number().abs()).collect();
            for _ in 0..rng.below(1 + n * (1 + trial % 12)) {
                entries.push((rng.below(n), rng.below(n)));
                values.push(rng.number());
            }
            let pattern = Pattern::new(n, &entries).unwrap();
            let mut order = pattern.order().to_vec();
            order.sort_unstable();
            assert!(order.into_iter().eq(0..n), "a permutation");
            let factor = pattern.factor(&values).unwrap();
            let columns = 1 + rng.below(20);
            let b: Vec<f64> = (0..n * columns).map(|_| rng.number()).collect();
            let mut x = b.clone();
            factor.solve(&mut x);
            for (x, b) in x.chunks(n).zip(b.chunks(n)) {
                let mut alone = b.to_vec();
                factor.solve(&mut alone);
                assert_eq!(x, alone);
                let mut r = b.to_vec();
                for (&(i, j), v) in entries.iter().zip(&values) {
                    r[i] -= v * x[j];
                }
                let size = x.iter().fold(1.0f64, |a, x| a.max(x.abs()));
                assert!(r.iter().all(|r| r.abs() < 1e-9 * size), "n {n}, trial {trial}");
                solved += 1;
            }
        }
        assert!(solved > 1000);
    }

    /// A tree is eliminated without fill (Tinney & Walker 1967, Proc. IEEE 55(11)): `L` and `U`
    /// hold one entry per edge each.
    #[test]
    fn a_radial_grid_fills_nothing() {
        let mut rng = Rng(3);
        let n = 500;
        let mut entries: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        for i in 1..n {
            let parent = rng.below(i);
            entries.extend([(i, parent), (parent, i)]);
        }
        let values: Vec<f64> = entries.iter().map(|(r, c)| if r == c { 50.0 } else { -1.0 }).collect();
        let f = Pattern::new(n, &entries).unwrap().factor(&values).unwrap();
        assert_eq!((f.l.index.len(), f.u.index.len()), (n - 1, n - 1));
    }

    #[test]
    fn refuses_what_is_no_system() {
        let one = |v: f64| Pattern::new(1, &[(0, 0)]).unwrap().factor(&[v]).err();
        assert_eq!(one(2.0), None);
        for v in [0.0, f64::NAN, f64::INFINITY, 1e-320] {
            assert_eq!(one(v), Some(Singular), "{v}");
        }
        assert!(Pattern::new(2, &[(0, 2)]).is_err());
        assert!(Pattern::new(2, &[(0, 0), (1, 1)]).unwrap().factor(&[1.0]).is_err(), "a value is missing");
        assert!(Pattern::new(2, &[(0, 0)]).unwrap().factor(&[1.0]).is_err(), "an empty column");
        for order in [vec![0, 0], vec![0], vec![0, 2], vec![0, 1, 1]] {
            assert!(Pattern::with_order(2, &[(0, 0), (1, 1)], order).is_err());
        }
        let nothing = Pattern::new(0, &[]).unwrap().factor::<f64>(&[]).unwrap();
        nothing.solve(&mut []);
    }
}

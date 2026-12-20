//! The block `LDLᵀ` of the Lagrangian system of a state estimation.

use crate::lu::Singular;
use core::cell::RefCell;

/// The unknowns per block.
const B: usize = 4;

/// A 4×4 block, row-major.
type Block = [f64; B * B];

/// A vector segment of one block.
type Segment = [f64; B];

/// `c −= a·b`.
fn sub_mul_block(c: &mut Block, a: &Block, b: &Block) {
    for i in 0..B {
        for k in 0..B {
            let aik = a[B * i + k];
            for j in 0..B {
                c[B * i + j] -= aik * b[B * k + j];
            }
        }
    }
}

/// `aᵀ·b`.
fn mul_t(a: &Block, b: &Block) -> Block {
    let mut c = [0.0; B * B];
    for k in 0..B {
        for i in 0..B {
            let aki = a[B * k + i];
            for j in 0..B {
                c[B * i + j] += aki * b[B * k + j];
            }
        }
    }
    c
}

fn transpose(a: &Block) -> Block {
    let mut t = [0.0; B * B];
    for i in 0..B {
        for j in 0..B {
            t[B * j + i] = a[B * i + j];
        }
    }
    t
}

/// `y −= a·x` (or `aᵀ·x`).
fn sub_mul(y: &mut Segment, a: &Block, x: &Segment, transposed: bool) {
    for i in 0..B {
        for j in 0..B {
            y[i] -= if transposed { a[B * j + i] } else { a[B * i + j] } * x[j];
        }
    }
}

/// The inverse of a symmetric block `[[P, Qᵀ], [Q, R]]` (2×2 parts) through the Schur
/// complement of `P` or `R`, whichever keeps the multipliers `Q·P⁻¹` small (bounded growth,
/// the criterion of Bunch & Kaufman 1977, Math. Comp. 31(137)); else through the coupling
/// block `Q` (the saddle-point pivot of Duff, Gould, Reid, Scott & Turner 1991, IMA J. Numer.
/// Anal. 11(2)) under the same bound; Gauss–Jordan elimination with partial pivoting when no
/// pivot bounds the growth.
fn inverse(m: &Block) -> Option<Block> {
    const GROWTH: f64 = 10.0;
    let pairs = [
        ([m[0], m[1], m[5]], [m[8], m[9], m[12], m[13]], [m[10], m[11], m[15]], true),
        ([m[10], m[11], m[15]], [m[2], m[3], m[6], m[7]], [m[0], m[1], m[5]], false),
    ];
    for (p, q, c, first) in pairs {
        let det = p[0] * p[2] - p[1] * p[1];
        if !(det.is_finite() && det != 0.0) {
            continue;
        }
        let pi = [p[2] / det, -p[1] / det, p[0] / det];
        // X = Q·P⁻¹ (2×2), S = C − X·Qᵀ.
        let x = [
            q[0] * pi[0] + q[1] * pi[1],
            q[0] * pi[1] + q[1] * pi[2],
            q[2] * pi[0] + q[3] * pi[1],
            q[2] * pi[1] + q[3] * pi[2],
        ];
        if !x.iter().all(|v| v.abs() <= GROWTH) {
            continue;
        }
        let s = [
            c[0] - (x[0] * q[0] + x[1] * q[1]),
            c[1] - (x[0] * q[2] + x[1] * q[3]),
            c[2] - (x[2] * q[2] + x[3] * q[3]),
        ];
        let det = s[0] * s[2] - s[1] * s[1];
        let si = [s[2] / det, -s[1] / det, s[0] / det];
        if !(det.is_finite() && det != 0.0) {
            continue;
        }
        // Lower right: S⁻¹; lower left: −S⁻¹·X; upper left: P⁻¹ + Xᵀ·S⁻¹·X.
        let sx = [
            si[0] * x[0] + si[1] * x[2],
            si[0] * x[1] + si[1] * x[3],
            si[1] * x[0] + si[2] * x[2],
            si[1] * x[1] + si[2] * x[3],
        ];
        let u = [
            pi[0] + x[0] * sx[0] + x[2] * sx[2],
            pi[1] + x[0] * sx[1] + x[2] * sx[3],
            pi[2] + x[1] * sx[1] + x[3] * sx[3],
        ];
        let (l, d) = ([-sx[0], -sx[1], -sx[2], -sx[3]], si);
        let inv = if first {
            [u[0], u[1], l[0], l[2], u[1], u[2], l[1], l[3], l[0], l[1], d[0], d[1], l[2], l[3], d[1], d[2]]
        } else {
            [d[0], d[1], l[0], l[1], d[1], d[2], l[2], l[3], l[0], l[2], u[0], u[1], l[1], l[3], u[1], u[2]]
        };
        if inv.iter().all(|v| v.is_finite()) {
            return Some(inv);
        }
    }
    if let Some(inv) = coupling_pivot(m, GROWTH) {
        return Some(inv);
    }
    gauss_jordan(m)
}

/// A 2×2 matrix, row-major.
type Two = [f64; 4];

fn mul2(a: &Two, b: &Two) -> Two {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

fn inv2(a: &Two) -> Option<Two> {
    let det = a[0] * a[3] - a[1] * a[2];
    (det.is_finite() && det != 0.0).then(|| [a[3] / det, -a[1] / det, -a[2] / det, a[0] / det])
}

/// The inverse of `[[P, Qᵀ], [Q, R]]` pivoting on the coupling `Q` (the block form of
/// eliminating with the rows of `Q`, as partial pivoting does when the coupling dominates the
/// diagonal): with `K = P·Q⁻¹` and `S = Qᵀ − K·R`, the inverse is
/// `[[−Q⁻¹·R·S⁻¹, Q⁻¹ + Q⁻¹·R·S⁻¹·K], [S⁻¹, −S⁻¹·K]]`. `None` unless the multipliers `K` stay
/// within `growth`.
fn coupling_pivot(m: &Block, growth: f64) -> Option<Block> {
    let p = [m[0], m[1], m[4], m[5]];
    let q = [m[8], m[9], m[12], m[13]];
    let qt = [m[8], m[12], m[9], m[13]];
    let r = [m[10], m[11], m[14], m[15]];
    let qi = inv2(&q)?;
    let k = mul2(&p, &qi);
    if !k.iter().all(|v| v.abs() <= growth) {
        return None;
    }
    let kr = mul2(&k, &r);
    let si = inv2(&[qt[0] - kr[0], qt[1] - kr[1], qt[2] - kr[2], qt[3] - kr[3]])?;
    let qr = mul2(&qi, &r);
    let qrs = mul2(&qr, &si);
    let qrsk = mul2(&qrs, &k);
    let sk = mul2(&si, &k);
    let tl = [-qrs[0], -qrs[1], -qrs[2], -qrs[3]];
    let tr = [qi[0] + qrsk[0], qi[1] + qrsk[1], qi[2] + qrsk[2], qi[3] + qrsk[3]];
    let br = [-sk[0], -sk[1], -sk[2], -sk[3]];
    // Symmetric in exact arithmetic: the upper right is the transpose of `S⁻¹`.
    let ur = [
        f64::midpoint(tr[0], si[0]),
        f64::midpoint(tr[1], si[2]),
        f64::midpoint(tr[2], si[1]),
        f64::midpoint(tr[3], si[3]),
    ];
    let (d0, d1) = (f64::midpoint(tl[1], tl[2]), f64::midpoint(br[1], br[2]));
    let inv =
        [tl[0], d0, ur[0], ur[1], d0, tl[3], ur[2], ur[3], ur[0], ur[2], br[0], d1, ur[1], ur[3], d1, br[3]];
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

/// The inverse of a symmetric block by Gauss–Jordan elimination with partial pivoting,
/// symmetrised; `None` when it is singular.
fn gauss_jordan(a: &Block) -> Option<Block> {
    // Rows of `[A | I]`.
    let mut m = [[0.0f64; 2 * B]; B];
    for (i, row) in m.iter_mut().enumerate() {
        row[..B].copy_from_slice(&a[B * i..B * i + B]);
        row[B + i] = 1.0;
    }
    for c in 0..B {
        let mut p = c;
        for r in c + 1..B {
            if m[r][c].abs() > m[p][c].abs() {
                p = r;
            }
        }
        m.swap(c, p);
        let pivot = m[c][c];
        if !(pivot.is_finite() && pivot != 0.0) {
            return None;
        }
        let scale = 1.0 / pivot;
        for v in &mut m[c] {
            *v *= scale;
        }
        let row = m[c];
        for (r, other) in m.iter_mut().enumerate() {
            if r != c {
                let f = other[c];
                for (v, w) in other.iter_mut().zip(&row) {
                    *v -= f * w;
                }
            }
        }
    }
    let mut inv = [0.0; B * B];
    for i in 0..B {
        for j in 0..B {
            inv[B * i + j] = if j < i { f64::midpoint(m[i][B + j], m[j][B + i]) } else { m[i][B + j] };
        }
    }
    for i in 0..B {
        for j in i + 1..B {
            inv[B * i + j] = inv[B * j + i];
        }
    }
    inv.iter().all(|v| v.is_finite()).then_some(inv)
}

/// A slot of a block: an unknown, or empty (an identity row of its own).
pub(crate) type Slots = [Option<usize>; B];

/// A sparse symmetric indefinite matrix factorised as `LDLᵀ` in blocks of four unknowns, in
/// an order fixed by the caller, with iterative refinement against rounding (Wilkinson 1963,
/// *Rounding Errors in Algebraic Processes*, ch. 3).
///
/// A block is the pivot: grouping a constraint with the unknowns it binds makes the pivot a
/// small saddle-point matrix that is invertible whatever the gain of those unknowns, where
/// single pivots would alternate between tiny and huge (the block pivots of sparse symmetric
/// indefinite factorisation; Duff, Gould, Reid, Scott & Turner 1991, IMA J. Numer. Anal.
/// 11(2)). Each pivot block is inverted densely. The order is fixed when the pattern is built,
/// so is the structure of `L`: the elimination tree (Liu 1990, SIAM J. Matrix Anal. Appl.
/// 11(1)) gives every block row's pattern once, and a numeric factorisation is the up-looking
/// algorithm, block row `k` of `L` from a sparse triangular solve with the rows above (Davis
/// 2006, *Direct Methods for Sparse Linear Systems*, SIAM, ch. 4), with no symbolic work left.
pub(crate) struct Symmetric {
    /// Blocks, in elimination order.
    n: usize,
    /// Unknowns.
    size: usize,
    /// Per unknown: its block · 4 + position.
    place: Vec<u32>,
    /// Per block position: empty (an identity row).
    empty: Vec<bool>,
    /// Per entry: its value slot in the permuted lower triangle (block · 16 + position),
    /// `u32::MAX` above the diagonal (the mirror of an entry below).
    slot: Vec<u32>,
    /// The permuted lower triangle by block rows: row `k` holds blocks of columns
    /// `cols[row_ptr[k]..]`, its diagonal block last.
    row_ptr: Vec<usize>,
    cols: Vec<u32>,
    /// Per block row `k` of `L`: its columns, ascending, and where each block sits in `L`'s
    /// columns.
    l_row_ptr: Vec<usize>,
    l_cols: Vec<u32>,
    l_at: Vec<u32>,
    /// `L` by block columns: start of each column, and the row of each block.
    l_col_ptr: Vec<usize>,
    l_rows: Vec<u32>,
}

impl Symmetric {
    /// The pattern of `size × size` entries (lower triangle: row ≥ column; an entry above is
    /// ignored). `blocks` are eliminated in order and hold every unknown once; `None` when they
    /// do not.
    pub fn new(size: usize, entries: &[(usize, usize)], blocks: &[Slots]) -> Option<Symmetric> {
        const FAR: u32 = u32::MAX;
        const NONE: u32 = u32::MAX;
        let n = blocks.len();
        u32::try_from(B * n).ok()?;
        if entries.iter().any(|&(r, c)| r >= size || c >= size) {
            return None;
        }
        let mut place = vec![u32::MAX; size];
        let mut empty = vec![true; B * n];
        for (k, block) in blocks.iter().enumerate() {
            for (i, &u) in block.iter().enumerate() {
                if let Some(u) = u {
                    let at = place.get_mut(u)?;
                    if *at != u32::MAX {
                        return None;
                    }
                    *at = (B * k + i) as u32;
                    empty[B * k + i] = false;
                }
            }
        }
        if place.contains(&u32::MAX) {
            return None;
        }
        // Per entry: its block (row ≥ column) and position in the block, below the diagonal of
        // the block order; one above is stored transposed. Consecutive entries mostly share a
        // block (a measurement's unknowns come in pairs), so the entries are grouped into runs
        // of one block, and the runs are bucketed by block row.
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut run_of: Vec<u32> = Vec::with_capacity(entries.len());
        let mut pos_of: Vec<u8> = Vec::with_capacity(entries.len());
        let mut start = vec![0usize; n + 1];
        for &(r, c) in entries {
            if r < c {
                run_of.push(FAR);
                pos_of.push(0);
                continue;
            }
            let (pr, pc) = (place[r] as usize, place[c] as usize);
            let (a, b, i, j) = (pr / B, pc / B, pr % B, pc % B);
            let (a, b, pos) = if (a, i) >= (b, j) { (a, b, B * i + j) } else { (b, a, B * j + i) };
            let block = (a as u32, b as u32);
            if runs.last() != Some(&block) {
                runs.push(block);
                start[a + 1] += 1;
            }
            run_of.push((runs.len() - 1) as u32);
            pos_of.push(pos as u8);
        }
        for k in 0..n {
            start[k + 1] += start[k];
        }
        let mut bucket = vec![0u32; runs.len()];
        let mut fill = start.clone();
        for (k, &(r, _)) in runs.iter().enumerate() {
            bucket[fill[r as usize]] = k as u32;
            fill[r as usize] += 1;
        }
        let mut block_of = vec![0u32; runs.len()];
        let mut row_ptr = vec![0usize; n + 1];
        let mut cols: Vec<u32> = Vec::with_capacity(runs.len() + n);
        let mut marker = vec![u32::MAX; n];
        let mut at = vec![0u32; n];
        for r in 0..n {
            let row = &bucket[start[r]..start[r + 1]];
            for &k in row {
                let c = runs[k as usize].1;
                if c as usize != r && marker[c as usize] != r as u32 {
                    marker[c as usize] = r as u32;
                    at[c as usize] = cols.len() as u32;
                    cols.push(c);
                }
            }
            // The diagonal block last; every block row has one.
            let d = cols.len() as u32;
            cols.push(r as u32);
            for &k in row {
                let c = runs[k as usize].1;
                block_of[k as usize] = if c as usize == r { d } else { at[c as usize] };
            }
            row_ptr[r + 1] = cols.len();
        }
        u32::try_from(B * B * cols.len()).ok()?;
        let slot: Vec<u32> = run_of
            .iter()
            .zip(&pos_of)
            .map(
                |(&run, &pos)| {
                    if run == FAR { FAR } else { (B * B) as u32 * block_of[run as usize] + u32::from(pos) }
                },
            )
            .collect();

        // The elimination tree: the parent of `j` is the first row below it that its column
        // of `L` reaches (path compression through `ancestor`).
        let mut parent = vec![NONE; n];
        let mut ancestor = vec![NONE; n];
        for k in 0..n {
            for &j in &cols[row_ptr[k]..row_ptr[k + 1] - 1] {
                let mut i = j;
                while i != NONE && (i as usize) < k {
                    let next = ancestor[i as usize];
                    ancestor[i as usize] = k as u32;
                    if next == NONE {
                        parent[i as usize] = k as u32;
                    }
                    i = next;
                }
            }
        }
        // Block row `k` of `L`: every node on the tree paths from the columns of row `k` of
        // the matrix up to `k`.
        let mut l_row_ptr = vec![0usize; n + 1];
        let mut l_cols: Vec<u32> = Vec::new();
        let mut seen = vec![NONE; n];
        let mut count = vec![0usize; n];
        for k in 0..n {
            seen[k] = k as u32;
            let first = l_cols.len();
            for &j in &cols[row_ptr[k]..row_ptr[k + 1] - 1] {
                let mut i = j;
                while i != NONE && seen[i as usize] != k as u32 {
                    seen[i as usize] = k as u32;
                    l_cols.push(i);
                    count[i as usize] += 1;
                    i = parent[i as usize];
                }
            }
            l_cols[first..].sort_unstable();
            l_row_ptr[k + 1] = l_cols.len();
        }
        let mut l_col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            l_col_ptr[j + 1] = l_col_ptr[j] + count[j];
        }
        u32::try_from(l_cols.len()).ok()?;
        let mut next = l_col_ptr.clone();
        let mut l_at = vec![0u32; l_cols.len()];
        let mut l_rows = vec![0u32; l_cols.len()];
        for k in 0..n {
            for p in l_row_ptr[k]..l_row_ptr[k + 1] {
                let j = l_cols[p] as usize;
                l_at[p] = next[j] as u32;
                l_rows[next[j]] = k as u32;
                next[j] += 1;
            }
        }
        Some(Symmetric {
            n,
            size,
            place,
            empty,
            slot,
            row_ptr,
            cols,
            l_row_ptr,
            l_cols,
            l_at,
            l_col_ptr,
            l_rows,
        })
    }

    /// The `LDLᵀ` of the pattern filled with `values` (entry order; an entry above
    /// the diagonal mirrors one below and is not read).
    pub fn factor(&self, values: &[f64]) -> Result<Ldlt<'_>, Singular> {
        let n = self.n;
        if values.len() != self.slot.len() {
            return Err(Singular);
        }
        let mut exact = pooled(self.cols.len());
        for (&p, &v) in self.slot.iter().zip(values) {
            let p = p as usize;
            if let Some(e) = exact.get_mut(p / (B * B)) {
                e[p % (B * B)] += v;
            }
        }
        let norm = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // A diagonal block is symmetric, an empty position an identity row.
        for k in 0..n {
            let e = &mut exact[self.row_ptr[k + 1] - 1];
            for i in 0..B {
                for j in 0..i {
                    e[B * j + i] = e[B * i + j];
                }
                if self.empty[B * k + i] {
                    e[B * i + i] = 1.0;
                }
            }
        }
        let mut l = pooled(self.l_rows.len());
        let mut dinv = pooled(n);
        let mut w = pooled(n);
        for k in 0..n {
            // Column `k` above the diagonal, as blocks `A_ik = A_kiᵀ`.
            for p in self.row_ptr[k]..self.row_ptr[k + 1] - 1 {
                w[self.cols[p] as usize] = transpose(&exact[p]);
            }
            let mut dk = exact[self.row_ptr[k + 1] - 1];
            for p in self.l_row_ptr[k]..self.l_row_ptr[k + 1] {
                let j = self.l_cols[p] as usize;
                let z = core::mem::replace(&mut w[j], [0.0; B * B]);
                // Column `j` of `L` above row `k`: the blocks placed before this one.
                let done = self.l_col_ptr[j]..self.l_at[p] as usize;
                for (&i, lij) in self.l_rows[done.clone()].iter().zip(&l[done]) {
                    sub_mul_block(&mut w[i as usize], lij, &z);
                }
                // L_kj = Zᵀ·D_j⁻¹, D_k −= L_kj·Z.
                let lkj = mul_t(&z, &dinv[j]);
                sub_mul_block(&mut dk, &lkj, &z);
                l[self.l_at[p] as usize] = lkj;
            }
            // Symmetric in exact arithmetic; rounding is not.
            for i in 0..B {
                for j in 0..i {
                    let v = f64::midpoint(dk[B * i + j], dk[B * j + i]);
                    dk[B * i + j] = v;
                    dk[B * j + i] = v;
                }
            }
            let Some(d) = inverse(&dk) else {
                recycle([exact, l, dinv, w]);
                return Err(Singular);
            };
            dinv[k] = d;
        }
        recycle([w]);
        if !l.iter().flatten().all(|v| v.is_finite()) {
            return Err(Singular);
        }
        Ok(Ldlt { pattern: self, exact, l, dinv, norm })
    }
}

std::thread_local! {
    /// Block buffers of dropped factorisations, reused by the next on the thread: a batch
    /// factorises the same pattern over and over, and fresh buffers of this size cost page
    /// faults that the factorisation itself does not.
    static POOL: RefCell<Vec<Vec<Block>>> = const { RefCell::new(Vec::new()) };
}

/// Return buffers to the pool, which keeps a few: the buffers of one factorisation.
fn recycle(buffers: impl IntoIterator<Item = Vec<Block>>) {
    POOL.with(|pool| {
        let mut pool = pool.borrow_mut();
        for b in buffers {
            if pool.len() < 4 {
                pool.push(b);
            }
        }
    });
}

/// `len` zero blocks, from the pool when it has a buffer.
fn pooled(len: usize) -> Vec<Block> {
    let mut v = POOL.with(|pool| pool.borrow_mut().pop()).unwrap_or_default();
    v.clear();
    v.resize(len, [0.0; B * B]);
    v
}

/// A block `LDLᵀ` factorisation with the matrix it refines against.
pub(crate) struct Ldlt<'a> {
    pattern: &'a Symmetric,
    /// Blocks of the permuted lower triangle.
    exact: Vec<Block>,
    l: Vec<Block>,
    /// `D⁻¹`, block by block.
    dinv: Vec<Block>,
    /// The largest entry of the matrix.
    norm: f64,
}

impl Drop for Ldlt<'_> {
    fn drop(&mut self) {
        recycle([&mut self.exact, &mut self.l, &mut self.dinv].map(core::mem::take));
    }
}

impl Ldlt<'_> {
    /// Solve with the factors in the block order, in place.
    fn solve_factor(&self, x: &mut [Segment]) {
        let p = self.pattern;
        for j in 0..p.n {
            let xj = x[j];
            if xj.iter().any(|&v| v != 0.0) {
                let range = p.l_col_ptr[j]..p.l_col_ptr[j + 1];
                for (&i, b) in p.l_rows[range.clone()].iter().zip(&self.l[range]) {
                    sub_mul(&mut x[i as usize], b, &xj, false);
                }
            }
        }
        for (xj, d) in x.iter_mut().zip(&self.dinv) {
            let v = *xj;
            *xj = [0.0; B];
            sub_mul(xj, d, &v, false);
            for e in xj.iter_mut() {
                *e = -*e;
            }
        }
        for j in (0..p.n).rev() {
            let range = p.l_col_ptr[j]..p.l_col_ptr[j + 1];
            let mut xj = x[j];
            for (&i, b) in p.l_rows[range.clone()].iter().zip(&self.l[range]) {
                sub_mul(&mut xj, b, &x[i as usize], true);
            }
            x[j] = xj;
        }
    }

    /// The diagonal entries of `A⁻¹` for unknowns `vars`: `eᵀ·A⁻¹·e = yᵀ·D⁻¹·y` with
    /// `y = L⁻¹·e`, whose nonzero blocks are the reach of the unknown's block, its path to the
    /// root of the elimination tree (Gilbert 1994, SIAM J. Matrix Anal. Appl. 15(1)), so each
    /// costs that path rather than a whole solve.
    pub fn inverse_diagonal(&self, vars: &[usize]) -> Vec<f64> {
        let p = self.pattern;
        let mut y = vec![[0.0; B]; p.n];
        let mut marked = vec![false; p.n];
        let mut touched = Vec::new();
        let mut pending = std::collections::BinaryHeap::new();
        vars.iter()
            .map(|&var| {
                let Some(&at) = p.place.get(var) else { return f64::NAN };
                let (k, i) = (at as usize / B, at as usize % B);
                y[k][i] = 1.0;
                marked[k] = true;
                touched.push(k);
                pending.push(core::cmp::Reverse(k));
                let mut total = 0.0;
                while let Some(core::cmp::Reverse(j)) = pending.pop() {
                    let yj = y[j];
                    let range = p.l_col_ptr[j]..p.l_col_ptr[j + 1];
                    for (&r, b) in p.l_rows[range.clone()].iter().zip(&self.l[range]) {
                        let r = r as usize;
                        sub_mul(&mut y[r], b, &yj, false);
                        if !marked[r] {
                            marked[r] = true;
                            touched.push(r);
                            pending.push(core::cmp::Reverse(r));
                        }
                    }
                    let mut dy = [0.0; B];
                    sub_mul(&mut dy, &self.dinv[j], &yj, false);
                    total -= dy.iter().zip(&yj).map(|(a, b)| a * b).sum::<f64>();
                }
                for j in touched.drain(..) {
                    y[j] = [0.0; B];
                    marked[j] = false;
                }
                total
            })
            .collect()
    }

    /// The block of `A⁻¹` for unknowns `vars` (row-major, `vars.len()` square):
    /// `e_aᵀ·A⁻¹·e_b = y_aᵀ·D⁻¹·y_b` with `y = L⁻¹·e` on the unknown's path to the root of the
    /// elimination tree, as [`Self::inverse_diagonal`]; two paths share the blocks from where
    /// they meet to the root.
    pub fn inverse_block(&self, vars: &[usize]) -> Vec<f64> {
        let p = self.pattern;
        let k = vars.len();
        let mut y = vec![[0.0; B]; p.n];
        let mut marked = vec![false; p.n];
        let mut pending = std::collections::BinaryHeap::new();
        // Per unknown, its path's blocks in increasing order with `y` there.
        let paths: Vec<Vec<(usize, Segment)>> = vars
            .iter()
            .map(|&var| {
                let Some(&at) = p.place.get(var) else { return Vec::new() };
                let (k, i) = (at as usize / B, at as usize % B);
                y[k][i] = 1.0;
                marked[k] = true;
                pending.push(core::cmp::Reverse(k));
                let mut path = Vec::new();
                while let Some(core::cmp::Reverse(j)) = pending.pop() {
                    let yj = y[j];
                    let range = p.l_col_ptr[j]..p.l_col_ptr[j + 1];
                    for (&r, b) in p.l_rows[range.clone()].iter().zip(&self.l[range]) {
                        let r = r as usize;
                        sub_mul(&mut y[r], b, &yj, false);
                        if !marked[r] {
                            marked[r] = true;
                            pending.push(core::cmp::Reverse(r));
                        }
                    }
                    path.push((j, yj));
                    y[j] = [0.0; B];
                    marked[j] = false;
                }
                path
            })
            .collect();
        let mut out = vec![f64::NAN; k * k];
        for a in 0..k {
            for b in a..k {
                let (pa, pb) = (&paths[a], &paths[b]);
                if pa.is_empty() || pb.is_empty() {
                    continue;
                }
                let (mut i, mut j, mut total) = (0, 0, 0.0);
                while i < pa.len() && j < pb.len() {
                    match pa[i].0.cmp(&pb[j].0) {
                        core::cmp::Ordering::Less => i += 1,
                        core::cmp::Ordering::Greater => j += 1,
                        core::cmp::Ordering::Equal => {
                            let mut dy = [0.0; B];
                            sub_mul(&mut dy, &self.dinv[pa[i].0], &pb[j].1, false);
                            total -= dy.iter().zip(&pa[i].1).map(|(x, y)| x * y).sum::<f64>();
                            i += 1;
                            j += 1;
                        }
                    }
                }
                out[a * k + b] = total;
                out[b * k + a] = total;
            }
        }
        out
    }

    /// `r = b − A·x` in the block order.
    fn residual(&self, b: &[Segment], x: &[Segment], r: &mut [Segment]) {
        let p = self.pattern;
        r.copy_from_slice(b);
        for k in 0..p.n {
            let xk = x[k];
            let mut rk = r[k];
            for q in p.row_ptr[k]..p.row_ptr[k + 1] {
                let j = p.cols[q] as usize;
                let a = &self.exact[q];
                sub_mul(&mut rk, a, &x[j], false);
                if j != k {
                    sub_mul(&mut r[j], a, &xk, true);
                }
            }
            r[k] = rk;
        }
    }

    /// Solve in place; `false` when refinement does not reach the solution: a
    /// backward error `‖b − A·x‖ ≤ 1e-12·(‖A‖·‖x‖ + ‖b‖)` (Rigal & Gaches 1967, J. ACM 14(3)),
    /// or a residual `‖b − A·x‖ ≤ forcing·‖b‖` (the forcing term of an inexact Newton step;
    /// Dembo, Eisenstat & Steihaug 1982, SIAM J. Numer. Anal. 19(2)).
    pub fn solve_vec(&self, b: &mut [f64], forcing: f64) -> bool {
        let p = self.pattern;
        if b.len() != p.size {
            return false;
        }
        let mut rhs = vec![[0.0; B]; p.n];
        for (&at, &v) in p.place.iter().zip(b.iter()) {
            rhs[at as usize / B][at as usize % B] = v;
        }
        let largest = |v: &[Segment]| v.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        let scale = largest(&rhs);
        let mut x = rhs.clone();
        self.solve_factor(&mut x);
        let mut r = vec![[0.0; B]; p.n];
        let mut ok = false;
        for _ in 0..8 {
            self.residual(&rhs, &x, &mut r);
            let (residual, size) = (largest(&r), largest(&x));
            if !(residual.is_finite() && size.is_finite()) {
                break;
            }
            if residual <= 1e-12 * (self.norm * size + scale) || residual <= forcing * scale {
                ok = true;
                break;
            }
            self.solve_factor(&mut r);
            for (xi, di) in x.iter_mut().zip(&r) {
                for (a, d) in xi.iter_mut().zip(di) {
                    *a += d;
                }
            }
        }
        for (&at, v) in p.place.iter().zip(b.iter_mut()) {
            *v = x[at as usize / B][at as usize % B];
        }
        ok
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;

    /// Blocks of two pairs of unknowns (pair `i`: unknowns `2i`, `2i + 1`) in `order`.
    fn pairs(order: &[usize]) -> Vec<Slots> {
        order
            .chunks(2)
            .map(|two| {
                let at = |k: usize| two.get(k).map_or([None, None], |&i| [Some(2 * i), Some(2 * i + 1)]);
                let ([a, b], [c, d]) = (at(0), at(1));
                [a, b, c, d]
            })
            .collect()
    }

    /// A saddle-point matrix `[[G, Cᵀ], [C, 0]]`, factored in every block order, solves to
    /// the dense solution.
    #[test]
    fn block_ldlt_solves_a_saddle_point_system() {
        // 6 unknowns (3 blocks): G 4×4 positive definite, C 2×4.
        let g = [[4.0, 1.0, 0.5, 0.0], [1.0, 3.0, 0.0, 0.2], [0.5, 0.0, 5.0, 1.0], [0.0, 0.2, 1.0, 2.0]];
        let c = [[1.0, 0.0, -1.0, 0.5], [0.0, 1.0, 0.3, -1.0]];
        let mut a = [[0.0f64; 6]; 6];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] = g[i][j];
            }
        }
        for i in 0..2 {
            for j in 0..4 {
                a[4 + i][j] = c[i][j];
                a[j][4 + i] = c[i][j];
            }
        }
        let mut entries = Vec::new();
        let mut values = Vec::new();
        for i in 0..6 {
            for j in 0..=i {
                entries.push((i, j));
                values.push(a[i][j]);
            }
        }
        let b = [1.0, -2.0, 0.5, 3.0, 0.25, -1.0];
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2], [2, 0, 1]] {
            let pattern = Symmetric::new(6, &entries, &pairs(&order)).unwrap();
            let ldlt = pattern.factor(&values).unwrap();
            let mut x = b;
            assert!(ldlt.solve_vec(&mut x, 0.0), "{order:?}");
            for i in 0..6 {
                let ax: f64 = (0..6).map(|j| a[i][j] * x[j]).sum();
                assert!((ax - b[i]).abs() < 1e-10, "{order:?} row {i}: {ax} vs {}", b[i]);
            }
        }
    }

    /// Sparse positive definite matrices in random block orders solve to their right-hand side.
    #[test]
    fn block_ldlt_solves_sparse_systems_in_any_order() {
        let mut seed = 7u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..40 {
            let n = 16;
            let mut a = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in 0..i {
                    if next() < 0.15 {
                        let v = next() - 0.5;
                        a[i][j] = v;
                        a[j][i] = v;
                    }
                }
            }
            for i in 0..n {
                a[i][i] = 1.0 + (0..n).map(|j| a[i][j].abs()).sum::<f64>();
            }
            let mut entries = Vec::new();
            let mut values = Vec::new();
            for i in 0..n {
                for j in 0..=i {
                    if a[i][j] != 0.0 {
                        entries.push((i, j));
                        values.push(a[i][j]);
                    }
                }
            }
            let mut order: Vec<usize> = (0..n / 2).collect();
            for k in (1..order.len()).rev() {
                let j = (next() * (k + 1) as f64) as usize % (k + 1);
                order.swap(k, j);
            }
            let pattern = Symmetric::new(n, &entries, &pairs(&order)).unwrap();
            let ldlt = pattern.factor(&values).unwrap();
            let b: Vec<f64> = (0..n).map(|_| next()).collect();
            let mut x = b.clone();
            assert!(ldlt.solve_vec(&mut x, 0.0), "{order:?}");
            for i in 0..n {
                let ax: f64 = (0..n).map(|j| a[i][j] * x[j]).sum();
                assert!((ax - b[i]).abs() < 1e-10, "{order:?} row {i}: {ax} vs {}", b[i]);
            }
        }
    }

    /// Sparse saddle-point systems `[[G, Cᵀ], [C, 0]]` in random block orders.
    #[test]
    fn block_ldlt_solves_sparse_saddle_point_systems() {
        let mut seed = 11u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..200 {
            let (m, q) = (12, 4);
            let n = m + q;
            let mut a = vec![vec![0.0f64; n]; n];
            for i in 0..m {
                for j in 0..i {
                    if next() < 0.2 {
                        let v = next() - 0.5;
                        a[i][j] = v;
                        a[j][i] = v;
                    }
                }
            }
            for i in 0..m {
                a[i][i] = 1.0 + (0..m).map(|j| a[i][j].abs()).sum::<f64>();
            }
            for r in 0..q {
                a[m + r][r * 3] = 1.0;
                a[r * 3][m + r] = 1.0;
                let j = (next() * m as f64) as usize % m;
                a[m + r][j] += 0.5;
                a[j][m + r] += 0.5;
            }
            let mut entries = Vec::new();
            let mut values = Vec::new();
            for i in 0..n {
                for j in 0..=i {
                    if a[i][j] != 0.0 || i == j {
                        entries.push((i, j));
                        values.push(a[i][j]);
                    }
                }
            }
            // The unknowns in random order, the multipliers after them.
            let mut order: Vec<usize> = (0..m / 2).collect();
            for k in (1..order.len()).rev() {
                let j = (next() * (k + 1) as f64) as usize % (k + 1);
                order.swap(k, j);
            }
            order.extend(m / 2..n / 2);
            let pattern = Symmetric::new(n, &entries, &pairs(&order)).unwrap();
            let ldlt = pattern.factor(&values).unwrap();
            let b: Vec<f64> = (0..n).map(|_| next()).collect();
            let mut x = b.clone();
            assert!(ldlt.solve_vec(&mut x, 0.0), "{order:?}");
            for i in 0..n {
                let ax: f64 = (0..n).map(|j| a[i][j] * x[j]).sum();
                assert!((ax - b[i]).abs() < 1e-9, "{order:?} row {i}: {ax} vs {}", b[i]);
            }
            // The diagonal of the inverse against full solves.
            let vars: Vec<usize> = (0..n).collect();
            for (v, d) in vars.iter().zip(ldlt.inverse_diagonal(&vars)) {
                let mut e = vec![0.0; n];
                e[*v] = 1.0;
                assert!(ldlt.solve_vec(&mut e, 0.0));
                assert!((d - e[*v]).abs() < 1e-9 * (1.0 + d.abs()), "{v}: {d} vs {}", e[*v]);
            }
        }
    }

    /// Badly scaled saddle-point systems (weights over ten decades, as exact and pseudo
    /// measurements give, gains of rank one) with each pair of unknowns pivoted together with
    /// the multipliers that bind it: refinement converges to a backward stable solution.
    #[test]
    fn block_ldlt_stays_accurate_on_badly_scaled_systems() {
        let mut seed = 13u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64
        };
        for _ in 0..20 {
            // Pairs of unknowns, each followed by the pair of multipliers that binds it to
            // the next pair (a chain, as Kirchhoff's law binds neighbouring pins).
            let pairs = 64;
            let n = 4 * pairs;
            let mut a = vec![vec![0.0f64; n]; n];
            let unknown = |p: usize, i: usize| 4 * p + i;
            let multiplier = |p: usize, i: usize| 4 * p + 2 + i;
            for p in 0..pairs {
                let w = crate::math::pow(10.0, 10.0 * next());
                let (g, h) = (next() - 0.5, next() - 0.5);
                // A gain of rank one at most pins (a magnitude measurement), full at some.
                let full = next() < 0.3;
                let (x, y) = (unknown(p, 0), unknown(p, 1));
                a[x][x] = w * g * g + if full { w } else { 0.0 };
                a[y][y] = w * h * h + if full { w } else { 0.0 };
                a[x][y] = w * g * h;
                a[y][x] = w * g * h;
                for i in 0..2 {
                    let l = multiplier(p, i);
                    let v = 1.0 + next();
                    a[l][unknown(p, i)] = v;
                    a[unknown(p, i)][l] = v;
                    if p + 1 < pairs {
                        let v = -(1.0 + next());
                        a[l][unknown(p + 1, i)] = v;
                        a[unknown(p + 1, i)][l] = v;
                    }
                }
            }
            // The last pair's multipliers bind it to the first: every pair is constrained.
            let mut entries = Vec::new();
            let mut values = Vec::new();
            for i in 0..n {
                for j in 0..=i {
                    if a[i][j] != 0.0 || i == j {
                        entries.push((i, j));
                        values.push(a[i][j]);
                    }
                }
            }
            // Unknowns first in rows `0..n/2` of the split: renumber so that every pair's
            // unknowns come before all multipliers, and eliminate [multipliers, unknowns] per
            // pair from the last pair back.
            let renumber =
                |r: usize| if r % 4 < 2 { r / 4 * 2 + r % 4 } else { n / 2 + r / 4 * 2 + r % 4 - 2 };
            let entries: Vec<(usize, usize)> = entries
                .iter()
                .map(|&(r, c)| {
                    let (r, c) = (renumber(r), renumber(c));
                    (r.max(c), r.min(c))
                })
                .collect();
            let mut b2 = vec![vec![0.0f64; n]; n];
            for (&(r, c), &v) in entries.iter().zip(&values) {
                b2[r][c] = v;
                b2[c][r] = v;
            }
            // Per pair from the last: its unknowns with the multipliers that bind them.
            let blocks: Vec<Slots> = (0..pairs)
                .rev()
                .map(|p| [Some(2 * p), Some(2 * p + 1), Some(n / 2 + 2 * p), Some(n / 2 + 2 * p + 1)])
                .collect();
            let pattern = Symmetric::new(n, &entries, &blocks).unwrap();
            let ldlt = pattern.factor(&values).unwrap();
            let rhs: Vec<f64> = (0..n).map(|_| next() - 0.5).collect();
            let mut x = rhs.clone();
            assert!(ldlt.solve_vec(&mut x, 1e-9), "refinement failed");
            // Backward stable: the residual is rounding of the products it sums.
            let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let norm = b2.iter().map(|row| largest(row)).fold(0.0f64, f64::max);
            let bound = 1e-10 * (norm * largest(&x) + largest(&rhs));
            for i in 0..n {
                let ax: f64 = (0..n).map(|j| b2[i][j] * x[j]).sum();
                assert!((ax - rhs[i]).abs() <= bound, "row {i}: {ax} vs {}", rhs[i]);
            }
        }
    }

    /// The inverse pivoting on the coupling agrees with Gauss–Jordan elimination on
    /// saddle-point blocks with a weak diagonal.
    #[test]
    fn the_coupling_pivot_agrees_with_gauss_jordan() {
        let mut seed = 9u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        for _ in 0..100 {
            let mut m = [0.0; 16];
            for i in 0..4 {
                for j in 0..=i {
                    let coupling = i >= 2 && j < 2;
                    let v = next() * if coupling { 4.0 } else { 0.5 };
                    m[4 * i + j] = v;
                    m[4 * j + i] = v;
                }
            }
            let Some(a) = coupling_pivot(&m, 2.0) else { continue };
            let b = gauss_jordan(&m).unwrap();
            let size = b.iter().fold(0.0f64, |s, v| s.max(v.abs()));
            let e = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(e <= 1e-12 * size, "{e} {a:?} {b:?}");
        }
    }

    /// The pivot inverse through a Schur complement agrees with Gauss–Jordan elimination.
    #[test]
    fn the_block_inverse_agrees_with_gauss_jordan() {
        let mut seed = 5u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5
        };
        for _ in 0..100 {
            let mut m = [0.0; 16];
            for i in 0..4 {
                for j in 0..=i {
                    let v = next();
                    m[4 * i + j] = v;
                    m[4 * j + i] = v;
                }
                m[5 * i] += 2.0 * if i < 2 { 1.0 } else { -1.0 };
            }
            let a = inverse(&m).unwrap();
            let b = gauss_jordan(&m).unwrap();
            let e = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(e < 1e-12, "{e} {a:?} {b:?}");
        }
    }
}

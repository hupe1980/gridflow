//! The result check: Kirchhoff's current law per supplied island, on a solution's voltages or on
//! voltages another tool computed for the same grid.
//!
//! The residual per conductor is accumulated where the result tables are built
//! ([`crate::results::tables`]); here it is grouped by island. Islands are the components of the
//! supplied nodes joined by closed lines, links and transformers, found by union-find (Tarjan
//! 1975, J. ACM 22(2)).
#![deny(clippy::indexing_slicing)]

use crate::error::{Error, Problem, SolveMethod};
use crate::model::{ElementKind, Id, Model, Terminal};
use crate::network::{IdMap, Network, Owner, Pin, Topology};
use crate::regulate::RegulatorTable;
use crate::results::IslandTable;
use crate::solve::{Case, Converged, Symmetry};
use crate::{Grid, Solution};
use num_complex::Complex64 as C;

/// Relative difference within which the phases b and c of a symmetric check must follow a.
const BALANCED: f64 = 1e-6;
/// The smallest current a relative mismatch is taken against (A).
const FLOOR: f64 = 1e-3;

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn find(&mut self, mut x: usize) -> usize {
        while let Some(&parent) = self.0.get(x) {
            if parent == x {
                break;
            }
            let grand = self.0.get(parent).copied().unwrap_or(parent);
            if let Some(slot) = self.0.get_mut(x) {
                *slot = grand;
            }
            x = grand;
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if let Some(slot) = self.0.get_mut(a.max(b)) {
            *slot = a.min(b);
        }
    }
}

/// The island table of a network's pins: `balance` per free pin (mismatch and largest element
/// current, A), `unchecked` the free pins whose equation is not evaluated.
pub(crate) fn islands(
    net: &Network,
    model: &Model,
    topology: &Topology,
    balance: &[(f64, f64)],
    unchecked: &[bool],
) -> IslandTable {
    let n = model.nodes.len();
    let mut uf = UnionFind((0..n).collect());
    let index = |id: Id| topology.index.get(&id).copied();
    let mut join = |a: Id, b: Id| {
        if let (Some(a), Some(b)) = (index(a), index(b)) {
            uf.union(a, b);
        }
    };
    for l in model.links.iter().filter(|l| l.from_status && l.to_status) {
        join(l.from, l.to);
    }
    for l in model.lines.iter().filter(|l| l.from_status && l.to_status) {
        join(l.from, l.to);
    }
    for t in model.transformers.iter().filter(|t| t.from_status && t.to_status) {
        join(t.from, t.to);
    }
    // Per node index: its island's row, for supplied nodes. Rows in order of first appearance.
    let energized =
        |i: usize| topology.topo.get(i).and_then(|&t| topology.energized.get(t)).copied().unwrap_or(false);
    let mut row_of_root = vec![usize::MAX; n];
    let mut of = vec![None; n];
    let mut table = IslandTable::default();
    let mut roots: Vec<Id> = Vec::new();
    let mut nodes: Vec<u32> = Vec::new();
    for (i, node) in model.nodes.iter().enumerate() {
        if !energized(i) {
            continue;
        }
        let r = uf.find(i);
        let Some(slot) = row_of_root.get_mut(r) else { continue };
        if *slot == usize::MAX {
            *slot = roots.len();
            roots.push(node.id);
            nodes.push(0);
        }
        let k = *slot;
        if let (Some(first), Some(count)) = (roots.get_mut(k), nodes.get_mut(k)) {
            *first = (*first).min(node.id);
            *count += 1;
        }
        if let Some(o) = of.get_mut(i) {
            *o = Some(k);
        }
    }
    let islands = roots.len();
    let mut sources = vec![0u32; islands];
    let mut skipped = vec![0u32; islands];
    // Per island: relative mismatch, mismatch (A) and where.
    let mut worst: Vec<(f64, f64, Option<Owner>)> = vec![(0.0, 0.0, None); islands];
    let island_of = |node: Id| index(node).and_then(|i| of.get(i).copied().flatten());
    for s in model.sources.iter().filter(|s| s.status) {
        if let Some(c) = island_of(s.node).and_then(|k| sources.get_mut(k)) {
            *c += 1;
        }
    }
    // Star points belong to their transformer's from node; the map is built on the first one.
    let mut from_of: Option<IdMap<Id, Id>> = None;
    for (f, (owner, &(mismatch, current))) in net.free_owner.iter().zip(balance).enumerate() {
        let node = match *owner {
            Owner::Node(node, _) => node,
            Owner::Internal(_, id) => {
                let map = from_of
                    .get_or_insert_with(|| model.transformers.iter().map(|t| (t.id, t.from)).collect());
                match map.get(&id) {
                    Some(&node) => node,
                    None => continue,
                }
            }
        };
        let Some(k) = island_of(node) else { continue };
        if unchecked.get(f).copied().unwrap_or(false) {
            if let Some(c) = skipped.get_mut(k) {
                *c += 1;
            }
            continue;
        }
        let relative = if mismatch.is_finite() { mismatch / current.max(FLOOR) } else { f64::INFINITY };
        if let Some(w) = worst.get_mut(k)
            && (relative > w.0 || w.2.is_none())
        {
            *w = (relative, mismatch, Some(*owner));
        }
    }
    let mut order: Vec<usize> = (0..islands).collect();
    order.sort_by_key(|&k| roots.get(k).copied().unwrap_or(0));
    for k in order {
        let (Some(&island), Some(&(relative, mismatch, owner))) = (roots.get(k), worst.get(k)) else {
            continue;
        };
        let (kind, id, terminal) = match owner {
            Some(Owner::Node(node, terminal)) => (ElementKind::Node, node, Some(terminal)),
            Some(Owner::Internal(kind, id)) => (kind, id, None),
            None => (ElementKind::Node, island, None),
        };
        table.island.push(island);
        table.nodes.push(nodes.get(k).copied().unwrap_or(0));
        table.sources.push(sources.get(k).copied().unwrap_or(0));
        table.unchecked.push(skipped.get(k).copied().unwrap_or(0));
        table.mismatch.push(mismatch);
        table.kind.push(kind);
        table.id.push(id);
        table.terminal.push(terminal);
        table.relative.push(relative);
    }
    table
}

/// Problems listed by a check; one more says that others were left out. Memory then stays
/// bounded by the grid, however many rows are given.
const LISTED: usize = 100;

fn note(problems: &mut Vec<Problem>, problem: Problem) {
    if problems.len() <= LISTED {
        problems.push(problem);
    }
}

fn invalid(node: Id, rule: &'static str, message: String, fix: &str) -> Problem {
    Problem::new(ElementKind::Node, Some(node), Some("voltage"), rule, message, fix)
}

impl Grid {
    /// Evaluate voltages computed elsewhere, for example by pandapower or OpenDSS, on this
    /// grid's model: every table recomputed from them (branch flows, appliance powers, losses)
    /// and [`Solution::islands`], how well Kirchhoff's current law holds at them. Nothing is
    /// solved; the method is [`SolveMethod::Given`].
    ///
    /// `voltages` are phase-to-earth voltages in volts, one per conductor of every supplied node.
    /// A symmetric check (`Auto` resolves as for [`Grid::solve`]) needs phase a; phases b and c,
    /// when given, must be a turned by ∓120°. Taps stand at the grid's positions. The internal
    /// star points of unearthed windings follow from their transformer, and a conductor no
    /// voltage is given for is solved from its neighbours when nothing but branches connects
    /// to it (an unearthed neutral, a star node the other tool keeps internal).
    ///
    /// Counted [`unchecked`](crate::IslandTable::unchecked), not evaluated: the conductors solved
    /// here, those of a node where a generator holds the voltage (its reactive power is an
    /// unknown of the solve) and those of a node a source feeds, directly or through closed
    /// links (the island's slack: the other tool's source supplies whatever the island draws).
    ///
    /// ```
    /// use gridflow::{Grid, Options, Symmetry};
    ///
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// let solution = grid.solve(&Options::default())?;
    /// let checked = grid.check(solution.nodes().voltages(), Symmetry::Auto)?;
    /// assert!(checked.islands().worst() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] listing every unknown node, unknown terminal, duplicate row,
    /// non-finite voltage, missing conductor of a supplied node and, in a symmetric check,
    /// unbalanced phases; the network errors of [`Grid::solve`].
    pub fn check<I>(&self, voltages: I, symmetry: Symmetry) -> Result<Solution, Error>
    where
        I: IntoIterator<Item = (Id, Terminal, C)>,
    {
        let model = &self.inner.model;
        let topology = &self.inner.topology;
        let symmetry = symmetry.resolve(model);
        let prep = self.prepared(symmetry)?;
        let net = &prep.network;
        // Rows of the network per node conductor.
        let mut rows: IdMap<(Id, Terminal), usize> = IdMap::default();
        for (k, r) in net.rows.iter().enumerate() {
            rows.insert((r.node, r.terminal), k);
        }
        let symmetric = symmetry != Symmetry::Asymmetric;
        let mut problems = Vec::new();
        let mut given: Vec<Option<C>> = vec![None; net.rows.len()];
        // Symmetric: phases b, c and the neutral of a node, compared with its phase a below.
        let mut others: Vec<(usize, Id, Terminal, C)> = Vec::new();
        let mut seen: std::collections::HashSet<
            (Id, Terminal),
            core::hash::BuildHasherDefault<crate::network::IdHasher>,
        > = std::collections::HashSet::default();
        for (node, terminal, u) in voltages {
            let a_row = rows.get(&(node, Terminal::A)).copied();
            if let (true, Some(k), false) = (symmetric, a_row, terminal == Terminal::A)
                && has_terminal(model, topology, node, terminal)
            {
                if !seen.insert((node, terminal)) {
                    note(
                        &mut problems,
                        invalid(
                            node,
                            "duplicate",
                            format!("terminal {terminal} is given twice"),
                            "give each conductor once",
                        ),
                    );
                } else if u.re.is_finite() && u.im.is_finite() {
                    others.push((k, node, terminal, u));
                } else {
                    note(
                        &mut problems,
                        invalid(
                            node,
                            "not_finite",
                            format!("the voltage of terminal {terminal} is not finite"),
                            "give a finite voltage",
                        ),
                    );
                }
                continue;
            }
            let Some(&k) = rows.get(&(node, terminal)) else {
                let (rule, message) = if topology.index.contains_key(&node) {
                    ("unknown_terminal", format!("node {node} has no terminal {terminal}"))
                } else {
                    ("unknown_node", format!("no node {node} in the grid"))
                };
                note(
                    &mut problems,
                    invalid(node, rule, message, "give the voltages of this grid's conductors"),
                );
                continue;
            };
            if !(u.re.is_finite() && u.im.is_finite()) {
                note(
                    &mut problems,
                    invalid(
                        node,
                        "not_finite",
                        format!("the voltage of terminal {terminal} is not finite"),
                        "give a finite voltage",
                    ),
                );
            } else if let Some(slot) = given.get_mut(k) {
                if slot.is_some() {
                    note(
                        &mut problems,
                        invalid(
                            node,
                            "duplicate",
                            format!("terminal {terminal} is given twice"),
                            "give each conductor once",
                        ),
                    );
                }
                *slot = Some(u);
            }
        }
        // Pin values from the rows; a symmetric pin carries phases a, b and c, so b and c must
        // give the value a gave.
        let mut free: Vec<Option<C>> = vec![None; net.free_base.len()];
        let mut fixed: Vec<Option<C>> = vec![None; net.fixed.len()];
        for (k, node, terminal, u) in others {
            let Some(Some(a)) = given.get(k).copied() else { continue };
            let turn = match terminal {
                Terminal::B => crate::math::polar(1.0, -2.0 * core::f64::consts::PI / 3.0),
                Terminal::C => crate::math::polar(1.0, 2.0 * core::f64::consts::PI / 3.0),
                Terminal::A | Terminal::N => C::new(0.0, 0.0),
            };
            if crate::math::abs(u - a * turn) > BALANCED * crate::math::abs(a).max(1e-9) {
                note(&mut problems, unbalanced(node));
            }
        }
        for k in 0..net.rows.len() {
            let (Some(r), Some(&Some(u))) = (net.rows.get(k), given.get(k)) else { continue };
            if !r.energized {
                continue;
            }
            let value = u / (r.base * r.rotation);
            let slot = match r.pin {
                Pin::Free(f) => free.get_mut(f),
                Pin::Fixed(i) => fixed.get_mut(i),
                Pin::Earth | Pin::Open => None,
            };
            match slot {
                Some(s @ None) => *s = Some(value),
                Some(Some(p)) if crate::math::abs(value - *p) > BALANCED * crate::math::abs(*p).max(1e-9) => {
                    note(&mut problems, unbalanced(r.node));
                }
                _ => {}
            }
        }
        let mut case = Case::base(net, model);
        for (slot, value) in case.fixed.iter_mut().zip(&fixed) {
            if let Some(value) = value {
                *slot = *value;
            }
        }
        let mut v: Vec<C> = free.iter().map(|x| x.unwrap_or_default()).collect();
        // Conductors without a voltage: solved where only linear elements meet, else missing.
        let solved = match solve_rest(net, &case, &free, &mut v) {
            Ok(solved) => solved,
            Err(missing) => {
                for (node, terminal) in missing {
                    note(
                        &mut problems,
                        invalid(
                            node,
                            "missing",
                            format!(
                                "no voltage for terminal {terminal} of supplied node {node}, where a load, \
                             generator or source connects or which the given voltages do not determine"
                            ),
                            "give every conductor of every supplied node",
                        ),
                    );
                }
                Vec::new()
            }
        };
        if problems.len() > LISTED {
            problems.truncate(LISTED);
            problems.push(Problem::new(
                ElementKind::Node,
                None,
                Some("voltage"),
                "too_many_problems",
                "more problems not listed",
                "fix the ones listed and check again",
            ));
        }
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        // Not evaluated: conductors solved for here, those of a node where a generator holds the
        // voltage (its reactive power is an unknown of the solve) or where a source connects (the
        // island's slack: the other tool's source supplies what the island draws). Nodes compare
        // after closed links merge them: a source behind a closed switch feeds the merged node.
        let merged = |node: Id| topology.index.get(&node).and_then(|&k| topology.topo.get(k)).copied();
        let slack: Vec<usize> = net
            .holds
            .iter()
            .flat_map(|h| &h.members)
            .filter_map(|m| net.appliances.get(m.appliance).map(|a| a.node))
            .chain(
                net.appliances.iter().filter(|a| a.kind == ElementKind::Source && a.status).map(|a| a.node),
            )
            .filter_map(merged)
            .collect();
        let unchecked: Vec<bool> = net
            .free_owner
            .iter()
            .zip(&solved)
            .map(|(o, &solved)| {
                solved
                    || matches!(*o, Owner::Node(node, _) if merged(node).is_some_and(|t| slack.contains(&t)))
            })
            .collect();
        v.extend(core::iter::repeat_n(C::new(0.0, 0.0), net.holds.len()));
        let converged = Converged { v, method: SolveMethod::Given, iterations: 0, residuals: Vec::new() };
        Ok(Grid::solution_on(
            model,
            topology,
            &prep,
            &case,
            symmetry,
            0.0,
            converged,
            RegulatorTable::default(),
            &unchecked,
        ))
    }
}

/// Whether `node` has `terminal` in the model.
fn has_terminal(model: &Model, topology: &Topology, node: Id, terminal: Terminal) -> bool {
    topology
        .index
        .get(&node)
        .and_then(|&i| model.nodes.get(i))
        .is_some_and(|n| n.terminals.contains(&terminal))
}

fn unbalanced(node: Id) -> Problem {
    invalid(
        node,
        "unbalanced",
        format!("the phases of node {node} are not phase a turned by ∓120° with the neutral at earth"),
        "check with Symmetry::Asymmetric",
    )
}

/// Solve the free pins no row gave from the network equations `Y_LL·v + Y_LS·v_S = 0`
/// restricted to them: star points of unearthed windings, the star node of a three-winding
/// transformer. Returns which pins were solved, or the node conductors that cannot be: a load,
/// generator or source connects there, or the given voltages do not determine them.
fn solve_rest(
    net: &Network,
    case: &Case,
    given: &[Option<C>],
    v: &mut [C],
) -> Result<Vec<bool>, Vec<(Id, Terminal)>> {
    let open: Vec<bool> = given.iter().map(Option::is_none).collect();
    if !open.contains(&true) {
        return Ok(open);
    }
    let mut index = vec![usize::MAX; open.len()];
    let mut count = 0;
    for (slot, &o) in index.iter_mut().zip(&open) {
        if o {
            *slot = count;
            count += 1;
        }
    }
    let at = |f: usize| index.get(f).copied().filter(|&k| k != usize::MAX);
    let node_of = |f: usize| match net.free_owner.get(f) {
        Some(&Owner::Node(node, terminal)) => Some((node, terminal)),
        _ => None,
    };
    // A load, generator or source at an open pin: its current needs the voltage.
    let mut injected = vec![false; open.len()];
    for inj in &net.injections {
        for p in [inj.from, inj.to] {
            if let Pin::Free(f) = p
                && let Some(x) = injected.get_mut(f)
            {
                *x = true;
            }
        }
    }
    for st in net.stamps.iter().filter(|st| st.kind == ElementKind::Source) {
        for p in &st.pins {
            if let Pin::Free(f) = *p
                && let Some(x) = injected.get_mut(f)
            {
                *x = true;
            }
        }
    }
    let blocked: Vec<(Id, Terminal)> = (0..open.len())
        .filter(|&f| open.get(f).copied().unwrap_or(false) && injected.get(f).copied().unwrap_or(false))
        .filter_map(node_of)
        .collect();
    if !blocked.is_empty() {
        return Err(blocked);
    }
    let undetermined =
        || (0..open.len()).filter(|&f| open.get(f).copied().unwrap_or(false)).filter_map(node_of).collect();
    let mut entries = Vec::new();
    let mut values = Vec::new();
    let mut rhs = vec![C::new(0.0, 0.0); count];
    for (&(r, c), &y) in net.y_entries.iter().zip(&net.y_values) {
        let Some(row) = at(r) else { continue };
        match at(c) {
            Some(col) => {
                entries.push((row, col));
                values.push(y);
            }
            None => {
                if let (Some(b), Some(&x)) = (rhs.get_mut(row), v.get(c)) {
                    *b -= y * x;
                }
            }
        }
    }
    for &(r, s, y) in &net.ys {
        if let (Some(row), Some(&x)) = (at(r), case.fixed.get(s))
            && let Some(b) = rhs.get_mut(row)
        {
            *b -= y * x;
        }
    }
    let factor = crate::lu::Pattern::new(count, &entries).and_then(|p| p.factor::<C>(&values));
    let Ok(factor) = factor else { return Err(undetermined()) };
    factor.solve(&mut rhs);
    if rhs.iter().any(|x| !(x.re.is_finite() && x.im.is_finite())) {
        return Err(undetermined());
    }
    for (f, slot) in v.iter_mut().enumerate() {
        if let Some(x) = at(f).and_then(|k| rhs.get(k)) {
            *slot = *x;
        }
    }
    Ok(open)
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use crate::{Grid, Options};
    use std::fmt::Write as _;
    use std::time::{Duration, Instant};

    /// An `n`×`n` low-voltage mesh of cable sections on one transformer, a load at every node.
    fn mesh(n: u32) -> String {
        let id = |r: u32, c: u32| 100 + r * n + c;
        let (mut nodes, mut lines, mut loads) = (String::new(), String::new(), String::new());
        let mut k = 10_000;
        for r in 0..n {
            for c in 0..n {
                let _ = write!(nodes, r#",{{"id": {}, "u_rated_v": 400}}"#, id(r, c));
                let _ = write!(
                    loads,
                    r#"{}{{"id": {}, "node": {}, "p_w": 300, "q_var": 100}}"#,
                    if loads.is_empty() { "" } else { "," },
                    id(r, c) + 50_000,
                    id(r, c)
                );
                for (r2, c2) in [(r + 1, c), (r, c + 1)] {
                    if r2 < n && c2 < n {
                        k += 1;
                        let _ = write!(
                            lines,
                            r#"{}{{"id": {k}, "from": {}, "to": {}, "sequence": {{"r1_ohm": 0.02, "x1_ohm": 0.008}}}}"#,
                            if lines.is_empty() { "" } else { "," },
                            id(r, c),
                            id(r2, c2)
                        );
                    }
                }
            }
        }
        format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}}{nodes}], "sources": [{{"id": 2, "node": 1}}],
              "transformers": [{{"id": 3, "from": 1, "to": 100, "u1_v": 10000, "u2_v": 400,
                "sn_va": 4e6, "uk": 0.06, "pk_w": 30000, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
              "lines": [{lines}], "loads": [{loads}]}}"#
        )
    }

    fn best<T>(mut f: impl FnMut() -> T) -> Duration {
        (0..5)
            .map(|_| {
                let t = Instant::now();
                std::hint::black_box(f());
                t.elapsed()
            })
            .min()
            .unwrap_or_default()
    }

    /// SC-004: grouping the residual by island costs at most 5 % of a solve (release build:
    /// `cargo test --release --lib island_table_cost -- --ignored --nocapture`).
    #[test]
    #[ignore = "timing"]
    fn island_table_cost() {
        let grid = Grid::from_json(&mesh(40)).unwrap();
        let options = Options::default();
        let sol = grid.solve(&options).unwrap();
        let prep = grid.prepared(sol.symmetry()).unwrap();
        let net = &prep.network;
        let balance = vec![(0.0, 1.0); net.free_owner.len()];
        let solve = best(|| grid.solve(&options).unwrap());
        let islands = best(|| super::islands(net, &grid.inner.model, &grid.inner.topology, &balance, &[]));
        let share = islands.as_secs_f64() / solve.as_secs_f64();
        println!("1,601 nodes: solve {solve:?}, island table {islands:?} ({:.1} %)", 100.0 * share);
        assert!(share <= 0.05);
    }
}

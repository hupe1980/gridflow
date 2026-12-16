//! The nodal model: pins, topology and the admittance matrix.
//!
//! Every conductor terminal of a node is a *pin*. A pin is free (its voltage is unknown),
//! fixed (an ideal source voltage), earth, or open (the end of a switched-off branch side).
//! Elements stamp small dense admittance matrices over their pins; loads and generators are
//! nonlinear current injections between two pins. In symmetric calculations a node is one
//! pin (the positive sequence) and the same assembly runs with one conductor.
//!
//! All quantities inside are per unit per pin: base voltage `V_b = U_n/√3` of the pin's node,
//! base power [`S_BASE`] per phase, so `y' = y·V_bi·V_bj/S_b`, `v' = v/V_b`, `i' = i·V_b/S_b`
//! (Grainger & Stevenson 1994, *Power System Analysis*, §2.11, applied per terminal).

pub(crate) mod appliance;
pub(crate) mod branch;
pub(crate) mod control;
pub(crate) mod hold;

use crate::dense::Dense;
use crate::error::{Error, Problem};
use crate::math;
use crate::model::{Control, ElementKind, Id, Load, Model, Side, Terminal};
use num_complex::Complex64 as C;
use std::collections::HashMap;

/// A hasher for integer ids: Fibonacci hashing, one multiplication (Knuth 1998, *The Art of
/// Computer Programming* vol. 3, §6.4). Ids come from input, but a map keyed by them only
/// slows down under adversarial ids; it cannot fail.
#[derive(Clone, Copy, Default)]
pub(crate) struct IdHasher(u64);

impl core::hash::Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// A map keyed by ids.
pub(crate) type IdMap<K, V> = HashMap<K, V, core::hash::BuildHasherDefault<IdHasher>>;

/// Base power per phase (VA).
pub(crate) const S_BASE: f64 = 1e6;

/// A conductor point of the network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Pin {
    /// Unknown voltage: index into the free pins.
    Free(usize),
    /// Known voltage: index into the fixed pins.
    Fixed(usize),
    /// Zero voltage.
    Earth,
    /// Not connected (an open branch end): carries no current.
    Open,
}

/// Node-level topology: links merged, energized islands found. Independent of the mode.
#[derive(Clone, Debug)]
pub(crate) struct Topology {
    /// Node id → index into `model.nodes`.
    pub index: IdMap<Id, usize>,
    /// Node index → topological node.
    pub topo: Vec<usize>,
    /// Number of topological nodes.
    pub count: usize,
    /// Per topological node: connected to a source.
    pub energized: Vec<bool>,
    /// Per topological node: its energized island (the first topological node reached), or
    /// `usize::MAX` when not energized.
    pub island: Vec<usize>,
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(n: usize) -> Self {
        UnionFind((0..n).collect())
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            self.0[hi] = lo;
        }
    }
}

impl Topology {
    /// Merge closed links, then walk closed branches from every connected source.
    pub fn new(model: &Model) -> Topology {
        let index: IdMap<Id, usize> = model.nodes.iter().enumerate().map(|(i, n)| (n.id, i)).collect();
        let n = model.nodes.len();
        let mut uf = UnionFind::new(n);
        for l in &model.links {
            if l.from_status
                && l.to_status
                && let (Some(&a), Some(&b)) = (index.get(&l.from), index.get(&l.to))
            {
                uf.union(a, b);
            }
        }
        let mut dense = vec![usize::MAX; n];
        let mut topo = vec![0; n];
        let mut count = 0;
        for (i, slot) in topo.iter_mut().enumerate() {
            let r = uf.find(i);
            if dense[r] == usize::MAX {
                dense[r] = count;
                count += 1;
            }
            *slot = dense[r];
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut edge = |a: Id, b: Id| {
            if let (Some(&a), Some(&b)) = (index.get(&a), index.get(&b)) {
                adj[topo[a]].push(topo[b]);
                adj[topo[b]].push(topo[a]);
            }
        };
        for l in model.lines.iter().filter(|l| l.from_status && l.to_status) {
            edge(l.from, l.to);
        }
        for t in model.transformers.iter().filter(|t| t.from_status && t.to_status) {
            edge(t.from, t.to);
        }
        let mut island = vec![usize::MAX; count];
        let starts =
            model.sources.iter().filter(|s| s.status).filter_map(|s| index.get(&s.node).map(|&i| topo[i]));
        for start in starts {
            let mut stack = vec![start];
            while let Some(t) = stack.pop() {
                if island[t] == usize::MAX {
                    island[t] = start;
                    stack.extend(adj[t].iter().copied().filter(|&x| island[x] == usize::MAX));
                }
            }
        }
        let energized = island.iter().map(|&i| i != usize::MAX).collect();
        Topology { index, topo, count, energized, island }
    }

    pub fn node_energized(&self, node: Id) -> bool {
        self.index.get(&node).is_some_and(|&i| self.energized[self.topo[i]])
    }

    /// Whether two nodes are energized in one island.
    pub fn same_island(&self, a: Id, b: Id) -> bool {
        let of = |n: Id| self.index.get(&n).map(|&i| self.island[self.topo[i]]);
        matches!((of(a), of(b)), (Some(x), Some(y)) if x == y && x != usize::MAX)
    }
}

/// Who a free pin belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Owner {
    /// A node terminal.
    Node(Id, Terminal),
    /// An internal point of an element (a star point).
    Internal(ElementKind, Id),
}

/// What a pin of a stamp stands for, for results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Port {
    /// A conductor of a branch side or an appliance at a node.
    Conductor { side: Side, node: Id, terminal: Terminal },
    /// Internal to the element (a star point, an ideal source voltage, earth).
    Internal,
}

/// A linear element: a dense admittance over its pins (per unit).
#[derive(Clone, Debug)]
pub(crate) struct Stamp {
    pub kind: ElementKind,
    pub id: Id,
    pub pins: Vec<Pin>,
    pub ports: Vec<Port>,
    pub y: Dense,
    /// Base voltage of each pin (V).
    pub bases: Vec<f64>,
    /// What the admittance ties together (for the floating-conductor check).
    pub ties: Ties,
}

/// Which pins an element holds at a common potential: how many common-mode voltages its
/// admittance leaves open. Pairs and couplings are pin indices.
#[derive(Clone, Debug)]
pub(crate) enum Ties {
    /// All pins.
    All,
    /// The pins of each pair, and `[p, q, x, y]` per pair of windings without a magnetising
    /// branch: `v_p − v_q` fixes `v_x − v_y` and nothing else.
    Some { pairs: Vec<(usize, usize)>, couplings: Vec<[usize; 4]> },
}

/// A nonlinear current between two pins: a load or generator phase connection (ZIP model).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Injection {
    pub from: Pin,
    pub to: Pin,
    /// Power consumed at nominal voltage (per unit, per phase connection; negative = produced).
    pub s: C,
    /// Nominal across-voltage relative to the pin base: 1 (wye) or √3 (delta).
    pub vn: f64,
    /// Voltage exponent: 0 constant power, 1 constant current, 2 constant impedance.
    pub k: u8,
    /// Node terminals of `from` and `to` (`None` for earth).
    pub at: (Terminal, Option<Terminal>),
}

/// A connected appliance in the network.
#[derive(Clone, Debug)]
pub(crate) struct Appliance {
    pub kind: ElementKind,
    pub id: Id,
    pub node: Id,
    /// Its node is energized (and, for sources and shunts, it is switched on).
    pub energized: bool,
    /// Switched on in the model.
    pub status: bool,
    /// Injections of a load or generator.
    pub injections: core::ops::Range<usize>,
    /// Stamp of a source or shunt.
    pub stamp: Option<usize>,
    /// Fixed pins of a source.
    pub fixed: core::ops::Range<usize>,
}

/// A result row: a node terminal and its pin.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeRow {
    pub node: Id,
    pub terminal: Terminal,
    pub pin: Pin,
    pub base: f64,
    pub energized: bool,
    /// Rotation of the reported voltage against the pin voltage (symmetric b and c).
    pub rotation: C,
}

/// The assembled network for one mode.
#[derive(Clone, Debug)]
pub(crate) struct Network {
    pub symmetric: bool,
    /// Base voltage (V) of each free pin.
    pub free_base: Vec<f64>,
    /// Node and terminal of each free pin (`None` for internal pins).
    pub free_owner: Vec<Owner>,
    /// Voltage of each fixed pin (per unit).
    pub fixed: Vec<C>,
    /// Entries of `Y_LL` (free × free), duplicates allowed.
    pub y_entries: Vec<(usize, usize)>,
    pub y_values: Vec<C>,
    /// Entries of `Y_LS` (free × fixed).
    pub ys: Vec<(usize, usize, C)>,
    pub stamps: Vec<Stamp>,
    pub injections: Vec<Injection>,
    pub appliances: Vec<Appliance>,
    pub rows: Vec<NodeRow>,
    /// Number of stamps that are branches (lines, transformers, node earthing) at the front.
    pub branch_stamps: usize,
    /// Per model line and transformer: its stamp, if it has one.
    pub line_stamps: Vec<Option<usize>>,
    pub transformer_stamps: Vec<Option<usize>>,
    /// Grid-code controls of energized generators.
    pub controls: Vec<control::Control>,
    /// Energized generators that hold a voltage, by connection point. The state of the solver
    /// is the free pin voltages followed by one reactive power per entry.
    pub holds: Vec<hold::Hold>,
    /// The start of the free pins on a grid with holds, else empty (see [`hold::flat`]).
    pub flat: Vec<C>,
}

/// Symmetric or asymmetric assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Symmetric,
    Asymmetric,
}

/// The pins of the network's nodes.
pub(crate) struct Pins<'a> {
    pub model: &'a Model,
    pub topology: &'a Topology,
    pub mode: Mode,
    /// Terminal → pin of every topological node `t`: `terminal_pin[node_start[t]..node_start[t + 1]]`.
    pub node_start: Vec<usize>,
    pub terminal_pin: Vec<(Terminal, Pin)>,
    pub free_base: Vec<f64>,
    pub free_owner: Vec<Owner>,
    pub fixed: Vec<C>,
}

impl Pins<'_> {
    pub fn base_of_node(&self, node: Id) -> f64 {
        self.topology.index.get(&node).map_or(1.0, |&i| self.model.nodes[i].u_rated.0 / 3f64.sqrt())
    }

    /// The pin of a node terminal; `Earth` for a neutral in symmetric mode, `Open` when the
    /// node is not energized or has no such terminal.
    pub fn of(&self, node: Id, terminal: Terminal) -> Pin {
        let Some(&i) = self.topology.index.get(&node) else { return Pin::Open };
        let t = self.topology.topo[i];
        let own = match (self.node_start.get(t), self.node_start.get(t + 1)) {
            (Some(&a), Some(&b)) => self.terminal_pin.get(a..b).unwrap_or_default(),
            _ => &[],
        };
        if self.mode == Mode::Symmetric {
            return if terminal == Terminal::N { Pin::Earth } else { own.first().map_or(Pin::Open, |p| p.1) };
        }
        own.iter().find(|(x, _)| *x == terminal).map_or(Pin::Open, |p| p.1)
    }

    pub fn energized(&self, node: Id) -> bool {
        self.topology.node_energized(node)
    }

    pub fn new_free(&mut self, base: f64, owner: Owner) -> Pin {
        self.free_base.push(base);
        self.free_owner.push(owner);
        Pin::Free(self.free_base.len() - 1)
    }

    /// A fixed pin at `value` per unit.
    pub fn new_fixed(&mut self, value: C) -> Pin {
        self.fixed.push(value);
        Pin::Fixed(self.fixed.len() - 1)
    }
}

/// An element stamp in SI units over pins with their base voltages, before scaling.
pub(crate) struct SiStamp {
    pub kind: ElementKind,
    pub id: Id,
    pub pins: Vec<Pin>,
    pub bases: Vec<f64>,
    pub ports: Vec<Port>,
    pub y: Dense,
    pub ties: Ties,
}

impl SiStamp {
    /// Remove open pins by Kron reduction, then scale to per unit.
    pub fn finish(self) -> Stamp {
        let mut y = self.y;
        if self.pins.contains(&Pin::Open) {
            let open: Vec<usize> = (0..self.pins.len()).filter(|&i| self.pins[i] == Pin::Open).collect();
            let keep: Vec<usize> = (0..self.pins.len()).filter(|&i| self.pins[i] != Pin::Open).collect();
            let reduced = y.schur(&keep, &open);
            let mut full = Dense::zeros(self.pins.len(), self.pins.len());
            for (a, &i) in keep.iter().enumerate() {
                for (b, &j) in keep.iter().enumerate() {
                    full.set(i, j, reduced.get(a, b));
                }
            }
            y = full;
        }
        let m = self.pins.len();
        for (i, row) in y.data.chunks_mut(m).enumerate() {
            let bi = self.bases[i] / S_BASE;
            for (x, bj) in row.iter_mut().zip(&self.bases) {
                *x *= bi * bj;
            }
        }
        Stamp {
            kind: self.kind,
            id: self.id,
            pins: self.pins,
            ports: self.ports,
            y,
            bases: self.bases,
            ties: self.ties,
        }
    }
}

/// Assemble the network of a validated model in the given mode.
pub(crate) fn build(model: &Model, topology: &Topology, mode: Mode) -> Result<Network, Error> {
    let mut pins = Pins {
        model,
        topology,
        mode,
        node_start: Vec::with_capacity(topology.count + 1),
        terminal_pin: Vec::with_capacity(model.nodes.len() * if mode == Mode::Symmetric { 1 } else { 4 }),
        free_base: Vec::with_capacity(model.nodes.len()),
        free_owner: Vec::with_capacity(model.nodes.len()),
        fixed: Vec::new(),
    };
    // Node pins, one topological node at a time (its first member names it).
    let mut first_member = vec![usize::MAX; topology.count];
    for (i, &t) in topology.topo.iter().enumerate() {
        if first_member[t] == usize::MAX {
            first_member[t] = i;
        }
    }
    // A phase earthed at a node is a connection a positive-sequence model cannot hold.
    if mode == Mode::Symmetric
        && let Some(node) = model.nodes.iter().find(|n| n.earthing.keys().any(|t| t.phase_index().is_some()))
    {
        return Err(Error::Unsupported {
            what: format!("node {} earths a phase terminal; solve asymmetric", node.id),
        });
    }
    // Terminals solidly earthed at any member of a topological node.
    let mut solid: Vec<Vec<Terminal>> = vec![Vec::new(); topology.count];
    if mode == Mode::Asymmetric {
        for (i, node) in model.nodes.iter().enumerate() {
            for (&terminal, z) in &node.earthing {
                if z.is_solid() {
                    solid[topology.topo[i]].push(terminal);
                }
            }
        }
    }
    for t in 0..topology.count {
        pins.node_start.push(pins.terminal_pin.len());
        if !topology.energized[t] || first_member[t] == usize::MAX {
            continue;
        }
        let node = &model.nodes[first_member[t]];
        let base = node.u_rated.0 / 3f64.sqrt();
        if mode == Mode::Symmetric {
            let pin = pins.new_free(base, Owner::Node(node.id, Terminal::A));
            pins.terminal_pin.push((Terminal::A, pin));
            continue;
        }
        for &terminal in &node.terminals {
            let pin = if solid[t].contains(&terminal) {
                Pin::Earth
            } else {
                pins.new_free(base, Owner::Node(node.id, terminal))
            };
            pins.terminal_pin.push((terminal, pin));
        }
    }
    pins.node_start.push(pins.terminal_pin.len());

    let mut stamps: Vec<Stamp> = Vec::with_capacity(
        model.lines.len() + model.transformers.len() + model.sources.len() + model.shunts.len(),
    );
    let mut line_stamps = Vec::with_capacity(model.lines.len());
    for l in &model.lines {
        line_stamps.push(branch::line(&pins, l, model.frequency_hz)?.map(|s| {
            stamps.push(s.finish());
            stamps.len() - 1
        }));
    }
    let mut transformer_stamps = Vec::with_capacity(model.transformers.len());
    for t in &model.transformers {
        transformer_stamps.push(branch::transformer(&mut pins, t).map(|s| {
            stamps.push(s.finish());
            stamps.len() - 1
        }));
    }
    if mode == Mode::Asymmetric {
        for node in &model.nodes {
            for (&terminal, z) in &node.earthing {
                if z.is_solid() || !pins.energized(node.id) {
                    continue;
                }
                let pin = pins.of(node.id, terminal);
                let y = C::new(1.0, 0.0) / C::new(z.r.0, z.x.0);
                let base = pins.base_of_node(node.id);
                stamps.push(
                    SiStamp {
                        kind: ElementKind::Node,
                        id: node.id,
                        pins: vec![pin, Pin::Earth],
                        bases: vec![base, base],
                        ports: vec![
                            Port::Conductor { side: Side::From, node: node.id, terminal },
                            Port::Internal,
                        ],
                        y: Dense::from_fn(2, 2, |i, j| if i == j { y } else { -y }),
                        ties: Ties::All,
                    }
                    .finish(),
                );
            }
        }
    }
    let branch_stamps = stamps.len();

    let mut appliances = Vec::with_capacity(
        model.sources.len() + model.loads.len() + model.generators.len() + model.shunts.len(),
    );
    let mut injections = Vec::with_capacity(model.loads.len() + model.generators.len());
    for s in &model.sources {
        let energized = s.status && pins.energized(s.node);
        let start = pins.fixed.len();
        let stamp = if energized {
            let st = appliance::source(&mut pins, s);
            stamps.push(st.finish());
            Some(stamps.len() - 1)
        } else {
            None
        };
        appliances.push(Appliance {
            kind: ElementKind::Source,
            id: s.id,
            node: s.node,
            energized,
            status: s.status,
            injections: 0..0,
            stamp,
            fixed: start..pins.fixed.len(),
        });
    }
    let mut controls = Vec::new();
    let mut holds = hold::Collector::default();
    let mut hold_problems = Vec::new();
    for (kind, list) in [(ElementKind::Load, &model.loads), (ElementKind::Generator, &model.generators)] {
        for (element, l) in list.iter().enumerate() {
            let live = pins.energized(l.node);
            let start = injections.len();
            if live {
                appliance::injections(&pins, l, kind == ElementKind::Generator, &mut injections);
                if let (ElementKind::Generator, Some(u)) = (kind, l.held_voltage()) {
                    let own = start..injections.len();
                    let mut sense = Vec::new();
                    if let Some(Control::Voltage { node: Some(held), .. }) = l.control
                        && held != l.node
                    {
                        if topology.same_island(l.node, held) {
                            appliance::injections(&pins, &Load { node: held, ..l.clone() }, true, &mut sense);
                        } else {
                            hold_problems.push(crate::validate::held_elsewhere(l.id, held));
                        }
                    }
                    let per_phase = mode == Mode::Symmetric;
                    let held = match l.control {
                        Some(Control::Voltage { node: Some(n), .. }) => n,
                        _ => l.node,
                    };
                    let rated = topology.index.get(&held).and_then(|&k| model.nodes.get(k));
                    let u_rated = rated.map_or(f64::NAN, |n| n.u_rated.0);
                    let at = appliances.len();
                    hold_problems.extend(holds.add(&injections, l, u, own, sense, u_rated, at, per_phase));
                } else if let (ElementKind::Generator, Some(c)) = (kind, &l.control) {
                    controls.extend(control::Control::new(
                        c,
                        l.sn.map(|x| x.0),
                        element,
                        start..injections.len(),
                        appliances.len(),
                        mode == Mode::Symmetric,
                    ));
                }
            }
            appliances.push(Appliance {
                kind,
                id: l.id,
                node: l.node,
                energized: live,
                status: l.status,
                injections: start..injections.len(),
                stamp: None,
                fixed: 0..0,
            });
        }
    }
    for s in &model.shunts {
        let energized = s.status && pins.energized(s.node);
        let stamp = if energized {
            stamps.push(appliance::shunt(&pins, s).finish());
            Some(stamps.len() - 1)
        } else {
            None
        };
        appliances.push(Appliance {
            kind: ElementKind::Shunt,
            id: s.id,
            node: s.node,
            energized,
            status: s.status,
            injections: 0..0,
            stamp,
            fixed: 0..0,
        });
    }

    if mode == Mode::Asymmetric {
        floating(&pins, &mut stamps)?;
    }

    let entries = stamps.iter().map(|s| s.pins.len() * s.pins.len()).sum::<usize>()
        + pins.free_base.len()
        + 2 * injections.len();
    let mut y_entries = Vec::with_capacity(entries);
    let mut y_values = Vec::with_capacity(entries);
    let mut ys = Vec::new();
    for s in &stamps {
        for (i, &pi) in s.pins.iter().enumerate() {
            let Pin::Free(r) = pi else { continue };
            for (j, &pj) in s.pins.iter().enumerate() {
                let v = s.y.get(i, j);
                match pj {
                    Pin::Free(c) => {
                        y_entries.push((r, c));
                        y_values.push(v);
                    }
                    Pin::Fixed(c) if v != C::new(0.0, 0.0) => ys.push((r, c, v)),
                    _ => {}
                }
            }
        }
    }
    // Every free pin gets a diagonal entry so the pattern is structurally complete.
    for i in 0..pins.free_base.len() {
        y_entries.push((i, i));
        y_values.push(C::new(0.0, 0.0));
    }
    // Load connections enter the Newton pattern; give them a place in Y as well.
    for inj in &injections {
        if let (Pin::Free(a), Pin::Free(b)) = (inj.from, inj.to) {
            y_entries.extend([(a, b), (b, a)]);
            y_values.extend([C::new(0.0, 0.0); 2]);
        }
    }

    let mut rows = Vec::with_capacity(pins.terminal_pin.len());
    for node in &model.nodes {
        let energized = pins.energized(node.id);
        let base = node.u_rated.0 / 3f64.sqrt();
        if mode == Mode::Symmetric {
            let pin = if energized { pins.of(node.id, Terminal::A) } else { Pin::Open };
            rows.push(NodeRow {
                node: node.id,
                terminal: Terminal::A,
                pin,
                base,
                energized,
                rotation: C::new(1.0, 0.0),
            });
            continue;
        }
        for &terminal in &node.terminals {
            let pin = if energized { pins.of(node.id, terminal) } else { Pin::Open };
            rows.push(NodeRow { node: node.id, terminal, pin, base, energized, rotation: C::new(1.0, 0.0) });
        }
    }

    if !hold_problems.is_empty() {
        return Err(Error::Invalid(hold_problems));
    }
    let holds = holds.holds;
    let flat = if holds.is_empty() { Vec::new() } else { hold::flat(&pins) };
    Ok(Network {
        symmetric: mode == Mode::Symmetric,
        free_base: pins.free_base,
        free_owner: pins.free_owner,
        fixed: pins.fixed,
        y_entries,
        y_values,
        ys,
        stamps,
        injections,
        appliances,
        rows,
        branch_stamps,
        line_stamps,
        transformer_stamps,
        controls,
        holds,
        flat,
    })
}

/// Least admittance (per unit, capacitive) that references an isolated three-wire part of the
/// grid to earth: about the capacitance of a few metres of cable, 1 var per phase at 1 pu.
const ISOLATED_REFERENCE: f64 = 1e-6;

/// The reference relative to the admittance at its node: enough to keep rounding in the common
/// mode below the solver's tolerance, and some 1e-7 of the short-circuit power.
const ISOLATED_SHARE: f64 = 1e-7;

/// Conductor groups that no element ties to earth or a source have an undefined common-mode
/// voltage.
///
/// A group without a node neutral is a three-wire network fed through a delta or unearthed
/// star winding, or two of them joined by a star-star transformer, which passes the zero
/// sequence on without earthing it (an isolated network): its line-to-line quantities are
/// defined, and the earth capacitance of its cables, which fixes the common mode in a real
/// grid, is modelled by a weak reference ([`ISOLATED_REFERENCE`], [`ISOLATED_SHARE`]) at each
/// node. With three phases it acts on their mean alone and leaves the rest exact. A group with a node neutral is refused: an unearthed neutral is a modelling
/// error.
fn floating(pins: &Pins<'_>, stamps: &mut Vec<Stamp>) -> Result<(), Error> {
    let n = pins.free_base.len();
    let anchor = n;
    let mut uf = UnionFind::new(n + 1);
    let place = |s: &Stamp, i: usize| match s.pins.get(i) {
        Some(Pin::Free(f)) => Some(*f),
        Some(Pin::Fixed(_) | Pin::Earth) => Some(anchor),
        _ => None,
    };
    let mut couplings: Vec<[usize; 4]> = Vec::new();
    for s in stamps.iter() {
        match &s.ties {
            Ties::All => {
                let mut places = (0..s.pins.len()).filter_map(|i| place(s, i));
                if let Some(first) = places.next() {
                    places.for_each(|x| uf.union(first, x));
                }
            }
            Ties::Some { pairs, couplings: c } => {
                for &(i, j) in pairs {
                    if let (Some(a), Some(b)) = (place(s, i), place(s, j)) {
                        uf.union(a, b);
                    }
                }
                couplings.extend(c.iter().filter_map(|&[p, q, x, y]| {
                    Some([place(s, p)?, place(s, q)?, place(s, x)?, place(s, y)?])
                }));
            }
        }
    }
    // A coupling with one open potential fixes it, which may settle the next one.
    loop {
        let before = couplings.len();
        couplings.retain(|c| {
            let [p, q, x, y] = c.map(|i| uf.find(i));
            let root = uf.find(anchor);
            let mut open = [(p, q), (x, y)]
                .into_iter()
                .filter(|(a, b)| a != b)
                .flat_map(|(a, b)| [a, b])
                .filter(|&a| a != root);
            match (open.next(), open.next()) {
                (Some(a), None) => {
                    uf.union(a, anchor);
                    false
                }
                (None, _) => false,
                _ => true,
            }
        });
        if couplings.len() == before {
            break;
        }
    }
    let root = uf.find(anchor);
    // Floating groups in a fixed order: the node of a neutral they hold, if any, and their pins.
    let mut groups: std::collections::BTreeMap<usize, (Option<Id>, Vec<usize>)> =
        std::collections::BTreeMap::new();
    for (i, owner) in pins.free_owner.iter().enumerate() {
        let group = uf.find(i);
        if group == root {
            continue;
        }
        let entry = groups.entry(group).or_default();
        if let Owner::Node(id, Terminal::N) = *owner {
            entry.0.get_or_insert(id);
        }
        entry.1.push(i);
    }
    let mut problems = Vec::new();
    let mut open = Vec::new();
    for (neutral, members) in groups.into_values() {
        if let Some(id) = neutral {
            problems.push(Problem::new(
                ElementKind::Node,
                Some(id),
                Some("earthing"),
                "floating_conductor",
                "terminal n and the conductors connected to it have no path to earth or a source",
                "earth the neutral at a node (node earthing) or through a yn winding with earthing, or remove the neutral terminal",
            ));
            continue;
        }
        open.extend(members);
    }
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    if open.is_empty() {
        return Ok(());
    }
    let mut diagonal = vec![0.0f64; n];
    for s in stamps.iter() {
        for (i, p) in s.pins.iter().enumerate() {
            if let Pin::Free(f) = p {
                diagonal[*f] += math::abs(s.y.get(i, i));
            }
        }
    }
    // The conductors of a node have consecutive pins.
    open.sort_unstable();
    let node_of = |i: usize| match pins.free_owner[i] {
        Owner::Node(node, _) => Some(node),
        Owner::Internal(..) => None,
    };
    for group in open.chunk_by(|&a, &b| node_of(a).is_some() && node_of(a) == node_of(b)) {
        let strongest = group.iter().map(|&i| diagonal[i]).fold(0.0, f64::max);
        let y = C::new(0.0, ISOLATED_REFERENCE.max(ISOLATED_SHARE * strongest));
        let sets: Vec<&[usize]> = if group.len() == 3 { vec![group] } else { group.chunks(1).collect() };
        for set in sets {
            let m = set.len();
            let mut ports = Vec::with_capacity(m + 1);
            let mut id = 0;
            for &i in set {
                ports.push(match pins.free_owner[i] {
                    Owner::Node(node, terminal) => {
                        id = node;
                        Port::Conductor { side: Side::From, node, terminal }
                    }
                    Owner::Internal(_, element) => {
                        id = element;
                        Port::Internal
                    }
                });
            }
            ports.push(Port::Internal);
            // The mean of the conductors to earth: y/m between any two of them.
            let share = y / m as f64;
            stamps.push(Stamp {
                kind: ElementKind::Node,
                id,
                pins: set.iter().map(|&i| Pin::Free(i)).chain([Pin::Earth]).collect(),
                ports,
                y: Dense::from_fn(m + 1, m + 1, |r, c| match (r == m, c == m) {
                    (false, false) => share,
                    (true, true) => y,
                    _ => -share,
                }),
                bases: vec![pins.free_base[set[0]]; m + 1],
                ties: Ties::All,
            });
        }
    }
    Ok(())
}

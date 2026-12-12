//! Appliance stamps and injections: sources, shunts, loads and generators.

use super::branch::from_sequence;
use super::{Injection, Mode, Pin, Pins, Port, S_BASE, SiStamp, Ties};
use crate::dense::Dense;
use crate::math;
use crate::model::{Connection, Load, LoadModel, PowerSpec, Shunt, Side, Source, Terminal};
use core::f64::consts::PI;
use num_complex::Complex64 as C;

/// Positive-sequence source impedance in ohms: `|z| = U_n²/s_k`, `x = |z|/√(1 + (r/x)²)`,
/// `r = x·(r/x)` (IEC 60909-0:2016, §6.2; Power Grid Model docs, source electric model).
fn source_impedance(u_rated: f64, s: &Source) -> C {
    let zabs = u_rated * u_rated / s.sk.0;
    let x = zabs / (1.0 + s.rx_ratio * s.rx_ratio).sqrt();
    C::new(x * s.rx_ratio, x)
}

/// Phase voltages of a source at `u_ref`, `angle` (per unit): phase k lags by 120°·k.
pub(crate) fn source_voltages(u_ref: f64, angle: f64, symmetric: bool) -> Vec<C> {
    let count: u8 = if symmetric { 1 } else { 3 };
    (0..count).map(|k| math::polar(u_ref, angle - 2.0 * PI / 3.0 * f64::from(k))).collect()
}

/// A Thevenin source: ideal voltages behind the short-circuit impedance, star point earthed.
/// Current from phase pins into the element is `Y·(V_phase − E)`.
pub(crate) fn source(pins: &mut Pins<'_>, s: &Source) -> SiStamp {
    let base = pins.base_of_node(s.node);
    let u_rated = base * 3f64.sqrt();
    let z1 = source_impedance(u_rated, s);
    let symmetric = pins.mode == Mode::Symmetric;
    let e = source_voltages(s.u_ref_pu, s.angle_rad, symmetric);
    let terminals: Vec<Terminal> = if symmetric { vec![Terminal::A] } else { Terminal::PHASES.to_vec() };
    let n = terminals.len();
    let yp = if symmetric {
        Dense::from_fn(1, 1, |_, _| 1.0 / z1)
    } else {
        from_sequence(3, z1, z1 * s.z01_ratio)
            .inverse()
            .unwrap_or_else(|| Dense::from_fn(3, 3, |i, j| if i == j { 1.0 / z1 } else { C::new(0.0, 0.0) }))
    };
    let mut stamp_pins = Vec::new();
    let mut ports = Vec::new();
    for &t in &terminals {
        stamp_pins.push(pins.of(s.node, t));
        ports.push(Port::Conductor { side: Side::From, node: s.node, terminal: t });
    }
    for &v in &e {
        stamp_pins.push(pins.new_fixed(v));
        ports.push(Port::Internal);
    }
    // w = V_phase − V_fixed: incidence [I | −I].
    let c = Dense::from_fn(n, 2 * n, |i, j| {
        if j == i {
            C::new(1.0, 0.0)
        } else if j == n + i {
            C::new(-1.0, 0.0)
        } else {
            C::new(0.0, 0.0)
        }
    });
    SiStamp {
        kind: crate::model::ElementKind::Source,
        id: s.id,
        pins: stamp_pins,
        bases: vec![base; 2 * n],
        ports,
        y: yp.congruence(&c),
        ties: Ties::All,
    }
}

/// A shunt to earth: `y₁ = g₁ + j·b₁` per phase; asymmetric from `y₁` and `y₀`.
pub(crate) fn shunt(pins: &Pins<'_>, s: &Shunt) -> SiStamp {
    let base = pins.base_of_node(s.node);
    let y1 = C::new(s.g1.0, s.b1.0);
    let y0 = C::new(s.g0.map_or(s.g1.0, |x| x.0), s.b0.map_or(s.b1.0, |x| x.0));
    let (terminals, y) = if pins.mode == Mode::Symmetric {
        (vec![Terminal::A], Dense::from_fn(1, 1, |_, _| y1))
    } else {
        (Terminal::PHASES.to_vec(), from_sequence(3, y1, y0))
    };
    let n = terminals.len();
    let mut stamp_pins: Vec<Pin> = terminals.iter().map(|&t| pins.of(s.node, t)).collect();
    let mut ports: Vec<Port> =
        terminals.iter().map(|&t| Port::Conductor { side: Side::From, node: s.node, terminal: t }).collect();
    stamp_pins.push(Pin::Earth);
    ports.push(Port::Internal);
    // Without a zero-sequence admittance the star point is free: no current into earth.
    let earthed = n == 1 || math::abs(y0) > 0.0;
    // Currents into earth balance the phase currents.
    let mut full = Dense::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            let v = y.get(i, j);
            full.add(i, j, v);
            if earthed {
                full.add(n, j, -v);
            }
        }
    }
    let ties = if y.max_abs() > 0.0 && earthed {
        Ties::All
    } else {
        // Nothing for a zero shunt; the phases among themselves without a zero sequence.
        let phases = if y.max_abs() > 0.0 { 1..n } else { 0..0 };
        Ties::Some { pairs: phases.map(|k| (0, k)).collect(), couplings: Vec::new() }
    };
    SiStamp {
        kind: crate::model::ElementKind::Shunt,
        id: s.id,
        pins: stamp_pins,
        bases: vec![base; n + 1],
        ports,
        y: full,
        ties,
    }
}

/// The phase connections of a load or generator: (from terminal, to terminal or `None` for
/// the wye reference). Wye refers to the node's neutral, or to earth without one.
pub(crate) fn connections(l: &Load, node_phases: &[Terminal]) -> Vec<(Terminal, Option<Terminal>)> {
    let phases: Vec<Terminal> = l.phases.clone().unwrap_or_else(|| node_phases.to_vec());
    match l.connection {
        Connection::Wye => phases.iter().map(|&p| (p, None)).collect(),
        Connection::Delta if phases.len() == 2 => match (phases.first(), phases.get(1)) {
            (Some(&a), Some(&b)) => vec![(a, Some(b))],
            _ => Vec::new(),
        },
        Connection::Delta => (0..phases.len())
            .filter_map(|k| Some((*phases.get(k)?, Some(*phases.get((k + 1) % phases.len())?))))
            .collect(),
    }
}

/// Power per connection (W or var, consumed) from a total or per-connection values.
pub(crate) fn split(spec: &PowerSpec, count: usize) -> Vec<f64> {
    match spec {
        PowerSpec::Total(v) => vec![v / count.max(1) as f64; count],
        PowerSpec::PerPhase(values) => values.clone(),
    }
}

/// Power per phase connection (per unit, consumed) of a load or generator: a total split
/// evenly over the connections, or the per-phase values.
pub(crate) fn powers(l: &Load, generator: bool, count: usize) -> Vec<C> {
    let sign = if generator { -1.0 } else { 1.0 };
    if !l.status {
        return vec![C::new(0.0, 0.0); count];
    }
    let p = split(&l.p, count);
    let q = split(&l.q, count);
    p.iter().zip(&q).map(|(&p, &q)| C::new(p, q) * sign / S_BASE).collect()
}

/// The injections of a load (or generator, power produced) in the network's mode.
///
/// ZIP model `S = S_n·(|u|/u_n)^k`, `I = conj(S/u)` (IEEE Task Force 1993, IEEE TPWRS 8(2)).
/// Symmetric: the total power is spread evenly over the three phases.
pub(crate) fn injections(pins: &Pins<'_>, l: &Load, generator: bool, out: &mut Vec<Injection>) {
    let k = match l.model {
        LoadModel::Power => 0,
        LoadModel::Current => 1,
        LoadModel::Impedance => 2,
    };
    if pins.mode == Mode::Symmetric {
        let sign = if generator { -1.0 } else { 1.0 };
        let s =
            if l.status { C::new(l.p.total(), l.q.total()) * sign / 3.0 / S_BASE } else { C::new(0.0, 0.0) };
        let pin = pins.of(l.node, Terminal::A);
        out.push(Injection { from: pin, to: Pin::Earth, s, vn: 1.0, k, at: (Terminal::A, None) });
        return;
    }
    let node_phases: Vec<Terminal> = pins
        .topology
        .index
        .get(&l.node)
        .map(|&i| {
            pins.model.nodes[i].terminals.iter().copied().filter(|t| t.phase_index().is_some()).collect()
        })
        .unwrap_or_default();
    let conns = connections(l, &node_phases);
    let s = powers(l, generator, conns.len());
    let neutral = pins.of(l.node, Terminal::N);
    let (reference, reference_terminal) =
        if neutral == Pin::Open { (Pin::Earth, None) } else { (neutral, Some(Terminal::N)) };
    out.extend(conns.iter().zip(&s).map(|(&(a, b), &s)| Injection {
        from: pins.of(l.node, a),
        to: b.map_or(reference, |b| pins.of(l.node, b)),
        s,
        vn: if b.is_some() { 3f64.sqrt() } else { 1.0 },
        k,
        at: (a, b.or(reference_terminal)),
    }));
}

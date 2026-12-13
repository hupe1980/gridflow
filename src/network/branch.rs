//! Branch stamps: lines (pi model) and two-winding transformers.

use super::{Mode, Owner, Pin, Pins, Port, SiStamp, Ties};
use crate::dense::Dense;
use crate::error::{Error, Problem};
use crate::math;
use crate::model::{ElementKind, Line, Side, Terminal, Transformer, Winding};
use core::f64::consts::{FRAC_PI_6, PI};
use num_complex::Complex64 as C;

const J: C = C::new(0.0, 1.0);

/// Phase-domain matrix of a balanced (transposed) element from its sequence values:
/// self `(2·x₁ + x₀)/3`, mutual `(x₀ − x₁)/3` (Fortescue 1918; Kersting 2017, *Distribution
/// System Modeling and Analysis*, 4th ed., §6.3).
pub(crate) fn from_sequence(n: usize, x1: C, x0: C) -> Dense {
    let s = (2.0 * x1 + x0) / 3.0;
    let m = (x0 - x1) / 3.0;
    Dense::from_fn(n, n, |i, j| if i == j { s } else { m })
}

/// Positive-sequence value of a phase matrix over its phases: mean self minus mean mutual.
fn positive_sequence(m: &Dense, phases: &[usize]) -> C {
    let k = phases.len() as f64;
    let mut diag = C::new(0.0, 0.0);
    let mut off = C::new(0.0, 0.0);
    for &i in phases {
        for &j in phases {
            if i == j { diag += m.get(i, j) } else { off += m.get(i, j) }
        }
    }
    diag / k - off / (k * (k - 1.0))
}

/// Two-port pi stamp of series admittance `ys` and total shunt admittance `ysh` (half at
/// each end) over `n` conductors (Kersting 2017, §6.4).
fn pi_stamp(ys: &Dense, ysh: &Dense, earth: bool) -> Dense {
    let n = ys.rows;
    let m = 2 * n + usize::from(earth);
    Dense::from_fn(m, m, |i, j| {
        if i >= 2 * n || j >= 2 * n {
            return C::new(0.0, 0.0);
        }
        let (si, ci) = (i / n, i % n);
        let (sj, cj) = (j / n, j % n);
        let series = if si == sj { ys.get(ci, cj) } else { -ys.get(ci, cj) };
        let shunt = if si == sj { ysh.get(ci, cj) / 2.0 } else { C::new(0.0, 0.0) };
        series + shunt
    })
}

fn invalid(id: i64, field: &'static str, rule: &'static str, message: &str, fix: &str) -> Error {
    Error::invalid(Problem::new(ElementKind::Line, Some(id), Some(field), rule, message, fix))
}

/// The stamp of a line; `None` when both ends are open or not energized.
pub(crate) fn line(pins: &Pins<'_>, l: &Line, frequency: f64) -> Result<Option<SiStamp>, Error> {
    const FOUR: [Terminal; 4] = [Terminal::A, Terminal::B, Terminal::C, Terminal::N];
    let omega = 2.0 * PI * frequency;
    let conductors: &[Terminal] = match (&l.sequence, &l.matrix) {
        (Some(s), _) if s.neutral.is_some() => &FOUR,
        (Some(_), _) => &Terminal::PHASES,
        (None, Some(m)) => &m.conductors,
        (None, None) => return Ok(None),
    };
    // Series impedance and shunt admittance in the phase domain over `conductors`.
    let (z, ysh) = if let Some(s) = &l.sequence {
        let z1 = C::new(s.r1.0, s.x1.0);
        let y1 = omega * s.c1.0 * (s.tan1 + J);
        if pins.mode == Mode::Symmetric {
            if z1 == C::new(0.0, 0.0) {
                return Err(singular(l.id, "sequence"));
            }
            // The 1×1 pi stamp written out: no intermediate matrices on the common path.
            let (ys, earth) = (1.0 / z1, y1 != C::new(0.0, 0.0));
            let mut y = Dense::zeros(2 + usize::from(earth), 2 + usize::from(earth));
            for (i, j, v) in [(0, 0, ys + y1 / 2.0), (0, 1, -ys), (1, 0, -ys), (1, 1, ys + y1 / 2.0)] {
                y.set(i, j, v);
            }
            return Ok(stamp(pins, l, &[Terminal::A], y, earth, Ties::All));
        }
        if let Some(neutral) = s.neutral {
            let length = l.length.map_or(f64::NAN, |m| m.0);
            let Some(z) = crate::carson::four_core(
                s.r1.0 / length,
                s.x1.0 / length,
                neutral.ratio,
                neutral.earth_resistivity_ohm_m,
                frequency,
            ) else {
                return Err(invalid(
                    l.id,
                    "sequence.neutral",
                    "out_of_range",
                    "the conductor matrix of the line with its neutral is not finite",
                    "give a positive length_m and r1_ohm and a finite x1_ohm",
                ));
            };
            let z = Dense::from_fn(4, 4, |i, j| z.get(i * 4 + j).copied().unwrap_or_default() * length);
            let ysh = Dense::from_fn(4, 4, |i, j| if i == j && i < 3 { y1 } else { C::new(0.0, 0.0) });
            (z, ysh)
        } else {
            let (Some(r0), Some(x0)) = (s.r0, s.x0) else {
                return Err(invalid(
                    l.id,
                    "sequence.r0_ohm",
                    "missing_zero_sequence",
                    "an asymmetric calculation needs the zero-sequence impedance",
                    "give r0_ohm and x0_ohm, or solve symmetric",
                ));
            };
            let z0 = C::new(r0.0, x0.0);
            let y0 = omega * s.c0.0 * (s.tan0 + J);
            (from_sequence(3, z1, z0), from_sequence(3, y1, y0))
        }
    } else if let Some(m) = &l.matrix {
        let n = m.conductors.len();
        let get = |mat: &Vec<Vec<f64>>, i: usize, j: usize| {
            mat.get(i).and_then(|r| r.get(j)).copied().unwrap_or(0.0)
        };
        let z = Dense::from_fn(n, n, |i, j| C::new(get(&m.r_ohm, i, j), get(&m.x_ohm, i, j)));
        let ysh = Dense::from_fn(n, n, |i, j| {
            m.c_f.as_ref().map_or(C::new(0.0, 0.0), |c| J * omega * get(c, i, j))
        });
        if pins.mode == Mode::Symmetric {
            let phases: Vec<usize> =
                Terminal::PHASES.iter().filter_map(|t| m.conductors.iter().position(|c| c == t)).collect();
            if phases.len() != 3 {
                return Err(Error::Unsupported {
                    what: format!("line {} has fewer than three phases; solve asymmetric", l.id),
                });
            }
            let z1 = positive_sequence(&z, &phases);
            let y1 = positive_sequence(&ysh, &phases);
            (Dense::from_fn(1, 1, |_, _| z1), Dense::from_fn(1, 1, |_, _| y1))
        } else {
            (z, ysh)
        }
    } else {
        return Ok(None);
    };
    let Some(ys) = z.inverse() else {
        return Err(singular(l.id, if l.sequence.is_some() { "sequence" } else { "matrix" }));
    };
    let terminals: &[Terminal] = if pins.mode == Mode::Symmetric { &[Terminal::A] } else { conductors };
    let n = terminals.len();
    let shunt = ysh.max_abs() > 0.0;
    // A shunt without zero sequence (c0 = 0) holds the phases together, not to earth.
    let earthed = |k: usize| {
        let sum: C = (0..n).map(|j| ysh.get(k, j)).sum();
        math::abs(sum) > 1e-9 * ysh.max_abs()
    };
    let ties = if shunt && (0..n).all(earthed) {
        Ties::All
    } else {
        let across = (0..n).map(|k| (k, k + n));
        let along = (1..if shunt { n } else { 0 }).map(|k| (0, k));
        Ties::Some { pairs: across.chain(along).collect(), couplings: Vec::new() }
    };
    Ok(stamp(pins, l, terminals, pi_stamp(&ys, &ysh, shunt), shunt, ties))
}

fn singular(id: i64, field: &'static str) -> Error {
    invalid(
        id,
        field,
        "singular_impedance",
        "the series impedance is singular",
        "check the impedance (it cannot be zero; mutual impedances cannot equal self impedances)",
    )
}

/// The stamp of a line over `terminals` from its pi admittance matrix `y` (SI): both sides'
/// conductors, then an earth pin when the line has a shunt admittance.
fn stamp(
    pins: &Pins<'_>,
    l: &Line,
    terminals: &[Terminal],
    y: Dense,
    earth: bool,
    ties: Ties,
) -> Option<SiStamp> {
    let capacity = 2 * terminals.len() + 1;
    let mut stamp_pins = Vec::with_capacity(capacity);
    let mut ports = Vec::with_capacity(capacity);
    let mut bases = Vec::with_capacity(capacity);
    for (side, node, closed) in [(Side::From, l.from, l.from_status), (Side::To, l.to, l.to_status)] {
        for &t in terminals {
            stamp_pins.push(if closed { pins.of(node, t) } else { Pin::Open });
            ports.push(Port::Conductor { side, node, terminal: t });
            bases.push(pins.base_of_node(node));
        }
    }
    if stamp_pins.iter().all(|p| *p == Pin::Open) {
        return None;
    }
    // A shunt admittance ties the conductors to earth: an earth pin anchors them for the
    // floating check (its current is implicit in the pi stamp, so its row and column are zero).
    if earth {
        stamp_pins.push(Pin::Earth);
        ports.push(Port::Internal);
        bases.push(1.0);
    }
    Some(SiStamp { kind: ElementKind::Line, id: l.id, pins: stamp_pins, bases, ports, y, ties })
}

/// Short-circuit impedance and magnetising admittance in per unit of the transformer rating:
/// `|z| = uk`, `r = pk/sn`, `|y| = i0`, `g = p0/sn` (Grainger & Stevenson 1994, §2.6;
/// Power Grid Model docs, transformer electric model).
fn rating(t: &Transformer) -> (C, C) {
    let r = t.pk.0 / t.sn.0;
    let x = (t.uk * t.uk - r * r).max(0.0).sqrt();
    let g = t.p0.0 / t.sn.0;
    let b = (t.i0 * t.i0 - g * g).max(0.0).sqrt();
    (C::new(r, x), C::new(g, -b))
}

/// Magnitudes of the rated winding voltages after the tap.
fn tapped(t: &Transformer) -> (f64, f64) {
    let (mut u1, mut u2) = (t.u1.0, t.u2.0);
    if let Some(tap) = t.tap {
        let u = match tap.side {
            Side::From => &mut u1,
            Side::To => &mut u2,
        };
        *u = if tap.angle_deg == 0.0 { *u + tap.shift() } else { *u * math::abs(tap.ratio(*u)) };
    }
    (u1, u2)
}

/// Turns the phase voltages of a transformer's sides by its phase shift on top of the clock
/// number: the shift and the tap's angle `arg t`, `t` the tapped winding's voltage over its
/// rated one. Applied as `Bᵀ·y·B`, which neither produces nor consumes power.
///
/// A phase shifter adds to each phase a combination of the phase voltages, so it is a real
/// circulant matrix `m_k = z/3 + 2/3·cos(φ + 2πk/3)`, `k` = column − row. Its eigenvalues are
/// `e^{jφ}` for the positive, `e^{−jφ}` for the negative (as for a vector group: Kirtley 2011,
/// *Introduction to Electric Power Systems*, MIT 6.061, §4.5 in the `LibreTexts` edition) and `z`
/// for the zero sequence. The quadrature part is a difference of phase voltages and vanishes for
/// equal ones, so zero sequence sees `Re t` only: `z = |t|/Re t` against the magnitude in the
/// windings' ratio.
fn turn(t: &Transformer, sides: &[([usize; 3], Option<usize>)], y: &Dense) -> Option<Dense> {
    let tap = |side: Side, u: f64| match t.tap {
        Some(tap) if tap.side == side => tap.ratio(u),
        _ => C::new(1.0, 0.0),
    };
    let (t1, t2) = (tap(Side::From, t.u1.0), tap(Side::To, t.u2.0));
    let turns = [(-(t.shift_deg.to_radians() + math::arg(t1)), t1), (-math::arg(t2), t2)];
    if turns.iter().all(|(phi, t)| *phi == 0.0 && t.im == 0.0) {
        return None;
    }
    let mut b = Dense::from_fn(y.rows, y.rows, |i, j| C::new(f64::from(u8::from(i == j)), 0.0));
    for (&(phase, star), (phi, t)) in sides.iter().zip(turns) {
        let z = if star.is_some() { math::abs(t) / t.re } else { 1.0 };
        for (i, &row) in phase.iter().enumerate() {
            for (j, &column) in phase.iter().enumerate() {
                let k = ((j + 3 - i) % 3) as f64;
                let m = z / 3.0 + 2.0 / 3.0 * math::cos(phi + 2.0 * PI / 3.0 * k);
                b.set(row, column, C::new(m, 0.0));
            }
            if let Some(star) = star {
                b.set(row, star, C::new(1.0 - z, 0.0));
            }
        }
    }
    Some(y.congruence(&b))
}

/// The stamp of a transformer; `None` when both sides are open or not energized.
///
/// The magnetising admittance is split half to each side (pi model), which reproduces Power
/// Grid Model's results to rounding.
///
/// Symmetric: series admittance with complex ratio `t = N·e^{jθ}`, θ the lag of side 2,
/// `I₁ = y/|t|²·V₁ − y/t̄·V₂`, `I₂ = −y/t·V₁ + y·V₂` (Grainger & Stevenson 1994, §2.9;
/// Zimmerman & Murillo-Sánchez 2024, *MATPOWER User's Manual* 8.0, eq. 3.2).
/// Asymmetric: three single-phase units connected per winding (star: phase to star point;
/// delta: phase to next phase), each `[[y/n², −y/n], [−y/n, y]]` between its winding voltages;
/// the side-2 winding paired with side-1 winding k is the one whose balanced voltage lags by
/// 30°·clock (Chen, Chen & Lu 1991, IEEE TPWRD 6(1); Kersting 2017, ch. 8). Zigzag: see
/// [`zigzag`]. A phase shift on top of the clock number: see [`turn`].
pub(crate) fn transformer(pins: &mut Pins<'_>, t: &Transformer) -> Option<SiStamp> {
    let (u1, u2) = tapped(t);
    let (z, ym) = rating(t);
    let clock = t.clock.rem_euclid(12);
    let (b1, b2) = (pins.base_of_node(t.from), pins.base_of_node(t.to));
    let side_pin = |pins: &Pins<'_>, node, terminal, closed: bool| {
        if closed { pins.of(node, terminal) } else { Pin::Open }
    };

    if pins.mode == Mode::Symmetric {
        let p1 = side_pin(pins, t.from, Terminal::A, t.from_status);
        let p2 = side_pin(pins, t.to, Terminal::A, t.to_status);
        if p1 == Pin::Open && p2 == Pin::Open {
            return None;
        }
        let zbase = u2 * u2 / t.sn.0;
        let y = 1.0 / (z * zbase);
        let ym = ym / zbase;
        let ratio = math::polar(u1 / u2, f64::from(clock) * FRAC_PI_6 + t.turn());
        let mut m = Dense::zeros(2, 2);
        m.set(0, 0, y / ratio.norm_sqr());
        m.set(0, 1, -y / ratio.conj());
        m.set(1, 0, -y / ratio);
        m.set(1, 1, y);
        // Magnetising admittance split half to each side (pi model).
        m.add(0, 0, ym / 2.0 / ratio.norm_sqr());
        m.add(1, 1, ym / 2.0);
        return Some(SiStamp {
            kind: ElementKind::Transformer,
            id: t.id,
            pins: vec![p1, p2],
            bases: vec![b1, b2],
            ports: vec![
                Port::Conductor { side: Side::From, node: t.from, terminal: Terminal::A },
                Port::Conductor { side: Side::To, node: t.to, terminal: Terminal::A },
            ],
            y: m,
            ties: Ties::All,
        });
    }

    let mut stamp_pins: Vec<Pin> = Vec::new();
    let mut ports = Vec::new();
    let mut bases = Vec::new();
    let mut pairs = Vec::new();
    let mut earthings: Vec<(usize, usize, C)> = Vec::new();
    // Per side: phase pin indices and the star point index.
    let mut sides: Vec<([usize; 3], Option<usize>)> = Vec::new();
    for (side, node, closed, winding, other, earthing, base) in [
        (Side::From, t.from, t.from_status, t.winding_from, t.winding_to, t.earthing_from, b1),
        (Side::To, t.to, t.to_status, t.winding_to, t.winding_from, t.earthing_to, b2),
    ] {
        let mut phase = [0; 3];
        for (k, &terminal) in Terminal::PHASES.iter().enumerate() {
            phase[k] = stamp_pins.len();
            stamp_pins.push(side_pin(pins, node, terminal, closed));
            ports.push(Port::Conductor { side, node, terminal });
            bases.push(base);
        }
        // Only differences of limb voltages act on a zigzag, so nothing fixes the star point of
        // an unearthed star opposite one: it carries no pin.
        let star = if winding == Winding::D || (winding == Winding::Y && other.zigzag()) {
            None
        } else {
            {
                let open = !closed || !pins.energized(node);
                let node_n = pins.of(node, Terminal::N);
                let pin = if open {
                    Pin::Open
                } else if winding.earthed() && node_n != Pin::Open {
                    node_n
                } else if winding.earthed() && earthing.is_solid() {
                    Pin::Earth
                } else {
                    pins.new_free(base, Owner::Internal(ElementKind::Transformer, t.id))
                };
                let index = stamp_pins.len();
                stamp_pins.push(pin);
                ports.push(if winding.earthed() && node_n != Pin::Open && !open {
                    Port::Conductor { side, node, terminal: Terminal::N }
                } else {
                    Port::Internal
                });
                bases.push(base);
                if winding.earthed() && node_n == Pin::Open && !earthing.is_solid() && !open {
                    let e = stamp_pins.len();
                    pairs.push((index, e));
                    stamp_pins.push(Pin::Earth);
                    ports.push(Port::Internal);
                    bases.push(base);
                    earthings.push((index, e, 1.0 / C::new(earthing.r.0, earthing.x.0)));
                }
                Some(index)
            }
        };
        // Differences between the phases act on every winding but a star's. A star's phases are
        // tied to its star point by the magnetising branch, by a delta on the other side, which
        // closes the zero-sequence path, or by a zigzag's own one; else see `couplings`.
        let star_tied = ym != C::new(0.0, 0.0) || winding.zigzag() || other == Winding::D;
        if star.is_none() || star_tied || other.zigzag() {
            pairs.extend([(phase[0], phase[1]), (phase[0], phase[2])]);
        }
        if star_tied {
            pairs.extend(star.map(|s| (phase[0], s)));
        }
        sides.push((phase, star));
    }
    if stamp_pins.iter().all(|p| matches!(p, Pin::Open | Pin::Earth)) {
        return None;
    }
    let m = stamp_pins.len();
    let mut y = Dense::zeros(m, m);
    for (a, b, yg) in earthings {
        y.add(a, a, yg);
        y.add(b, b, yg);
        y.add(a, b, -yg);
        y.add(b, a, -yg);
    }
    if t.winding_from.zigzag() || t.winding_to.zigzag() {
        zigzag(t, &sides, &mut y)?;
        y = turn(t, &sides, &y).unwrap_or(y);
        return Some(SiStamp {
            kind: ElementKind::Transformer,
            id: t.id,
            pins: stamp_pins,
            bases,
            ports,
            y,
            ties: Ties::Some { pairs, couplings: Vec::new() },
        });
    }
    // Windings: (plus, minus) pin indices and nominal angle of the balanced winding voltage.
    let windings = |phase: [usize; 3], star: Option<usize>, reversed: bool| -> Vec<(usize, usize, f64)> {
        let mut out = Vec::new();
        for k in 0u8..3 {
            let k_ = usize::from(k);
            let a = -2.0 * PI / 3.0 * f64::from(k);
            if let Some(s) = star {
                out.push((phase[k_], s, a));
                if reversed {
                    out.push((s, phase[k_], a + PI));
                }
            } else {
                out.push((phase[k_], phase[(k_ + 1) % 3], a + FRAC_PI_6));
                if reversed {
                    out.push((phase[(k_ + 1) % 3], phase[k_], a + FRAC_PI_6 + PI));
                }
            }
        }
        out
    };
    let (Some(&(ph1, st1)), Some(&(ph2, st2))) = (sides.first(), sides.get(1)) else { return None };
    let w1 = windings(ph1, st1, false);
    let w2 = windings(ph2, st2, true);
    let uw = |u: f64, w: Winding| if w == Winding::D { u } else { u / 3f64.sqrt() };
    let (uw1, uw2) = (uw(u1, t.winding_from), uw(u2, t.winding_to));
    let zw = z * uw2 * uw2 / (t.sn.0 / 3.0);
    let yw = 1.0 / zw;
    let ymw = ym * (t.sn.0 / 3.0) / (uw2 * uw2);
    let n = uw1 / uw2;
    let shift = f64::from(clock) * FRAC_PI_6;
    let star_star = st1.is_some() && st2.is_some() && ym == C::new(0.0, 0.0);
    let mut couplings = Vec::new();
    for &(p, q, angle) in &w1 {
        // w₂ = w₁/n keeps the angle; the side-2 winding whose balanced voltage lags by the
        // clock angle must therefore nominally lead w₁ by it.
        let target = angle + shift;
        let &(x, yq, _) = w2.iter().find(|&&(_, _, a)| {
            let d = (a - target).rem_euclid(2.0 * PI);
            d < 1e-6 || 2.0 * PI - d < 1e-6
        })?;
        if star_star {
            couplings.push([p, q, x, yq]);
        }
        let mut unit = Dense::zeros(2, 2);
        unit.set(0, 0, yw / (n * n));
        unit.set(0, 1, -yw / n);
        unit.set(1, 0, -yw / n);
        unit.set(1, 1, yw);
        unit.add(0, 0, ymw / 2.0 / (n * n));
        unit.add(1, 1, ymw / 2.0);
        let mut c = Dense::zeros(2, m);
        c.set(0, p, C::new(1.0, 0.0));
        c.set(0, q, C::new(-1.0, 0.0));
        c.set(1, x, C::new(1.0, 0.0));
        c.set(1, yq, C::new(-1.0, 0.0));
        let add = unit.congruence(&c);
        for (dst, src) in y.data.iter_mut().zip(add.data) {
            *dst += src;
        }
    }
    y = turn(t, &sides, &y).unwrap_or(y);
    let ties = Ties::Some { pairs, couplings };
    Some(SiStamp { kind: ElementKind::Transformer, id: t.id, pins: stamp_pins, bases, ports, y, ties })
}

/// Adds the windings of a transformer with one zigzag side to its admittance matrix `y`.
///
/// Each phase of the zigzag is two half windings in series opposition on two limbs, so its
/// voltage is the difference of two limb voltages `w` of the other side (Kersting 2017, ch. 8
/// for the limb voltages): `v_p = (wᵢ − wⱼ)/n`, `n = 3·|w|/u_z`, where (i, j) is the pair whose
/// balanced voltage has the phase the clock number gives. Between `v_p` and `wᵢ − wⱼ` lies the
/// rated short-circuit impedance.
///
/// Zero sequence cancels in `wᵢ − wⱼ`, so the sides are uncoupled in it and the zigzag side
/// has an impedance of its own. It is a tenth of the short-circuit impedance, a convention
/// that reproduces Power Grid Model's results; so does the magnetising branch, which the
/// zigzag's zero sequence does not have and the other side's has in full.
fn zigzag(t: &Transformer, sides: &[([usize; 3], Option<usize>)], y: &mut Dense) -> Option<()> {
    let (u1, u2) = tapped(t);
    let (z, ym) = rating(t);
    let on_from = t.winding_from.zigzag();
    let (near, far) = if on_from { (0, 1) } else { (1, 0) };
    let (uz, uo, other) = if on_from { (u1, u2, t.winding_to) } else { (u2, u1, t.winding_from) };
    let (&(zp, zs), &(op, os)) = (sides.get(near)?, sides.get(far)?);
    let m = y.rows;
    let row = |terms: &[(usize, f64)]| {
        let mut r = vec![0.0; m];
        for &(k, a) in terms {
            if let Some(v) = r.get_mut(k) {
                *v += a;
            }
        }
        r
    };
    let combine = |terms: &[(&Vec<f64>, f64)]| -> Vec<f64> {
        (0..m).map(|k| terms.iter().map(|(r, a)| a * r.get(k).copied().unwrap_or(0.0)).sum()).collect()
    };
    let zs = zs?;
    let v = zp.map(|p| row(&[(p, 1.0), (zs, -1.0)]));
    let delta = other == Winding::D;
    let [a, b, c] = op;
    let w = [[a, b, c], [b, c, a], [c, a, b]].map(|[p, next, last]| match os {
        _ if delta => row(&[(p, 1.0), (next, -1.0)]),
        Some(star) => row(&[(p, 1.0), (star, -1.0)]),
        None => row(&[(p, 2.0 / 3.0), (next, -1.0 / 3.0), (last, -1.0 / 3.0)]),
    });
    let uw = if delta { uo } else { uo / 3f64.sqrt() };
    let n = 3.0 * uw / uz;
    let zk = z * uz * uz / t.sn.0;
    let yk = 1.0 / zk;
    let mut add = |g: C, left: &[f64], right: &[f64]| {
        for (i, &l) in left.iter().enumerate().filter(|(_, l)| **l != 0.0) {
            for (j, &r) in right.iter().enumerate().filter(|(_, r)| **r != 0.0) {
                y.add(i, j, g * l * r);
            }
        }
    };
    // Balanced limb voltages, in the other side's frame: star 0°, delta +30°.
    let lead = if delta { FRAC_PI_6 } else { 0.0 };
    let limb = |k: f64| math::polar(1.0, lead - 2.0 * PI / 3.0 * k);
    let shift = f64::from(t.clock.rem_euclid(12)) * FRAC_PI_6 * if on_from { 1.0 } else { -1.0 };
    let pairs = [(0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)];
    for (p, k) in v.iter().zip([0.0, 1.0, 2.0]) {
        let target = math::polar(3f64.sqrt(), shift - 2.0 * PI / 3.0 * k);
        let &(i, j) = pairs
            .iter()
            .find(|&&(i, j)| math::abs(limb(f64::from(i)) - limb(f64::from(j)) - target) < 1e-6)?;
        let d = combine(&[(w.get(usize::try_from(i).ok()?)?, 1.0), (w.get(usize::try_from(j).ok()?)?, -1.0)]);
        add(yk / (n * n), &d, &d);
        add(-yk / n, &d, p);
        add(-yk / n, p, &d);
        add(yk, p, p);
    }
    // Zero sequence of the zigzag: y₀ = y + 3·(3y) = 10·y.
    let [va, vb, vc] = &v;
    let sum = combine(&[(va, 1.0), (vb, 1.0), (vc, 1.0)]);
    add(3.0 * yk, &sum, &sum);
    let gz = ym * t.sn.0 / (uz * uz) / 2.0;
    for p in &v {
        let e = combine(&[(p, 1.0), (&sum, -1.0 / 3.0)]);
        add(gz, &e, &e);
    }
    let go = ym * (t.sn.0 / 3.0) / (uw * uw) / 2.0;
    let [wa, wb, wc] = &w;
    let total = combine(&[(wa, 1.0), (wb, 1.0), (wc, 1.0)]);
    for limb in &w {
        add(go, limb, limb);
    }
    add(go / 3.0, &total, &total);
    Some(())
}

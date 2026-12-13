//! Series impedance of conductors with earth return, and the four-core cable equivalent to a
//! line's positive-sequence impedance.
//!
//! Carson's equations truncated to their first terms ("modified Carson's equations"; Carson
//! 1926, *Wave propagation in overhead wires with ground return*, Bell System Technical Journal
//! 5(4), 539–554, with P ≈ π/8 and Q ≈ −0.0386 + ½·ln(2/k); Kersting 2017, *Distribution System
//! Modeling and Analysis*, 4th ed., §4.1.4), per metre in SI units:
//!
//! `z_ii = r_i + ωμ₀/8 + j·(ωμ₀/2π)·ln(D_e/GMR_i)`, `z_ij = ωμ₀/8 + j·(ωμ₀/2π)·ln(D_e/D_ij)`,
//! `D_e = 2·e^(1/2 − γ)·√(ρ/(ωμ₀))` (≈ 658.9·√(ρ/f) m).
//!
//! The neglected terms grow with `k = 2h·√(ωμ₀/ρ)`: at 50 Hz and 100 Ω·m they are 0.03 % for
//! conductors 0.7 m from the earth's surface and 0.3 % at 8 m (against `FullCarson` of OpenDSS).
//! Conductor heights drop out, so buried cables and overhead lines take the same form.

use crate::math;
use core::f64::consts::PI;
use num_complex::Complex64 as C;

/// Permeability of free space (H/m), the value Carson's and Kersting's constants rest on.
const MU0: f64 = 4.0e-7 * PI;
/// Euler's constant γ.
const EULER: f64 = 0.577_215_664_901_532_9;
/// Resistivity of hard-drawn aluminium at 20 °C, Ω·m (IEC 60889:1987, 0.028264 Ω·mm²/m).
const ALUMINIUM: f64 = 2.8264e-8;

/// A conductor of the cross-section: position, geometric mean radius (m), resistance (Ω/m).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wire {
    pub x: f64,
    pub y: f64,
    pub gmr: f64,
    pub r: f64,
}

/// The series impedance matrix per metre over `wires` (row-major), earth of resistivity `rho`
/// (Ω·m) at `frequency` (Hz); `None` when a value is not finite or two wires coincide.
pub(crate) fn matrix(wires: &[Wire], rho: f64, frequency: f64) -> Option<Vec<C>> {
    let omega = 2.0 * PI * frequency;
    let earth = omega * MU0 / 8.0;
    let w = omega * MU0 / (2.0 * PI);
    let ln_de = core::f64::consts::LN_2 + 0.5 - EULER + 0.5 * math::ln(rho / (omega * MU0));
    let n = wires.len();
    let mut z = Vec::with_capacity(n * n);
    for (i, a) in wires.iter().enumerate() {
        for (j, b) in wires.iter().enumerate() {
            let d = if i == j { a.gmr } else { math::hypot(a.x - b.x, a.y - b.y) };
            if d.is_nan() || d <= 0.0 {
                return None;
            }
            let r = if i == j { a.r + earth } else { earth };
            z.push(C::new(r, w * (ln_de - math::ln(d))));
        }
    }
    z.iter().all(|v| v.re.is_finite() && v.im.is_finite()).then_some(z)
}

/// The four-core cable (a, b, c, n at the corners of a square, in turn) whose phases have the
/// positive-sequence impedance `r1 + j·x1` per metre and whose neutral has `ratio` times a
/// phase's cross-section:
///
/// 1. phase cross-section `A = ρ_Al/r1` (aluminium, IEC 60889:1987), radius `a = √(A/π)`,
///    `GMR = a·e^(−1/4)` (solid round conductor; Kersting 2017, §4.1);
/// 2. side `s` of the square such that the phases' geometric mean distance `s·2^(1/6)` gives
///    `x1 = (ωμ₀/2π)·ln(s·2^(1/6)/GMR)`, so that the mean self minus the mean mutual impedance of
///    the phases is exactly `r1 + j·x1`;
/// 3. neutral resistance `r1/ratio`, GMR `GMR·√ratio`.
///
/// Only the size of the cable is assumed (through the conductor's resistivity); it enters every
/// element alike, as the impedance of the earth return. `None` when the result is not finite.
pub(crate) fn four_core(r1: f64, x1: f64, ratio: f64, rho: f64, frequency: f64) -> Option<Vec<C>> {
    if !(r1 > 0.0 && ratio > 0.0 && x1.is_finite()) {
        return None;
    }
    let w = 2.0 * PI * frequency * MU0 / (2.0 * PI);
    let gmr = (ALUMINIUM / r1 / PI).sqrt() * math::exp(-0.25);
    let side = gmr * math::exp(x1 / w - math::ln(2.0) / 6.0);
    let phase = |x, y| Wire { x, y, gmr, r: r1 };
    let wires = [
        phase(0.0, 0.0),
        phase(side, 0.0),
        phase(side, side),
        Wire { x: 0.0, y: side, gmr: gmr * ratio.sqrt(), r: r1 / ratio },
    ];
    matrix(&wires, rho, frequency)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_phases_keep_their_positive_sequence() {
        let (r1, x1) = (0.206_7e-3, 0.080_424_8e-3);
        let z = four_core(r1, x1, 1.0, 100.0, 50.0).unwrap();
        let phases = [0, 1, 2];
        let (mut diag, mut off) = (C::new(0.0, 0.0), C::new(0.0, 0.0));
        for &i in &phases {
            for &j in &phases {
                if i == j { diag += z[i * 4 + j] } else { off += z[i * 4 + j] }
            }
        }
        let z1 = diag / 3.0 - off / 6.0;
        assert!((z1.re - r1).abs() < 1e-15 && (z1.im - x1).abs() < 1e-15, "{z1}");
        // The neutral of a four-core cable of equal cores.
        assert!((z[15].re - z[0].re).abs() < 1e-15);
    }

    #[test]
    fn earth_return_is_kerstings_at_60_hz() {
        // Kersting 2017, §4.1.4: 0.09530 Ω/mile and 7.6786 + ½·ln(ρ/f) with GMR in feet.
        let mile = 1609.344;
        let foot = 0.3048;
        let z = matrix(&[Wire { x: 0.0, y: 0.0, gmr: foot, r: 0.0 }], 100.0, 60.0).unwrap();
        assert!((z[0].re * mile - 0.09530).abs() < 5e-5, "{}", z[0].re * mile);
        let x = 0.12134 * (7.6786 + 0.5 * math::ln(100.0 / 60.0));
        assert!((z[0].im * mile - x).abs() < 2e-4, "{} {x}", z[0].im * mile);
    }

    #[test]
    fn nonsense_is_none() {
        assert!(four_core(0.0, 1e-4, 1.0, 100.0, 50.0).is_none());
        assert!(four_core(1e-4, 1e300, 1.0, 100.0, 50.0).is_none());
        assert!(four_core(1e-4, f64::NAN, 1.0, 100.0, 50.0).is_none());
        let w = Wire { x: 0.0, y: 0.0, gmr: 0.01, r: 1e-4 };
        assert!(matrix(&[w, w], 100.0, 50.0).is_none());
    }
}

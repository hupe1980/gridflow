//! Elementary functions that give the same bits on every platform.
//!
//! The platform's mathematical library differs between systems in the last bit (Gladman,
//! Innocente, Mather & Zimmermann 2024, *Accuracy of Mathematical Functions in Single, Double,
//! Double Extended, and Quadruple Precision*, HAL hal-03141101). Every function here comes from the
//! `libm` crate, a port of musl's library, itself from Sun's fdlibm (1993), the same code a
//! WebAssembly build of the standard library uses. Square roots and the four operations are
//! correctly rounded everywhere (IEEE 754-2019, §5.4.1) and need no library. Clippy refuses the
//! platform functions (`clippy.toml`).

use num_complex::Complex64;

/// Sine.
pub(crate) fn sin(x: f64) -> f64 {
    libm::sin(x)
}

/// Cosine.
pub(crate) fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// Sine and cosine.
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    libm::sincos(x)
}

/// Arcsine.
pub(crate) fn asin(x: f64) -> f64 {
    libm::asin(x)
}

/// Tangent.
#[cfg(feature = "cim")]
pub(crate) fn tan(x: f64) -> f64 {
    libm::tan(x)
}

/// Arctangent, in (−π/2, π/2).
#[cfg(feature = "cim")]
pub(crate) fn atan(x: f64) -> f64 {
    libm::atan(x)
}

/// The angle of the point `(x, y)`, in (−π, π].
pub(crate) fn atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

/// e to the power `x`.
pub(crate) fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// 2 to the power `x`.
pub(crate) fn exp2(x: f64) -> f64 {
    libm::exp2(x)
}

/// `x` to a small integer power `n`, as a product from the left.
pub(crate) fn powi(x: f64, n: i32) -> f64 {
    let p = (0..n.unsigned_abs()).fold(1.0, |p, _| p * x);
    if n < 0 { 1.0 / p } else { p }
}

/// Natural logarithm.
pub(crate) fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// `x` to the power `y`.
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

/// `sqrt(x² + y²)` without overflow on the way.
pub(crate) fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

/// Magnitude of a complex number, as the root of its squared norm: quantities of a grid stay far
/// inside the range where the square neither overflows nor underflows (1e±154).
pub(crate) fn abs(z: Complex64) -> f64 {
    z.norm_sqr().sqrt()
}

/// Angle of a complex number, in (−π, π].
pub(crate) fn arg(z: Complex64) -> f64 {
    atan2(z.im, z.re)
}

/// `r·e^{jθ}`.
pub(crate) fn polar(r: f64, theta: f64) -> Complex64 {
    let (s, c) = sin_cos(theta);
    Complex64::new(r * c, r * s)
}

/// e to the power of a complex number.
pub(crate) fn cexp(z: Complex64) -> Complex64 {
    polar(exp(z.re), z.im)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_the_definitions() {
        let z = Complex64::new(0.3, -1.2);
        assert!((abs(z) - 1.236_931_687_685_298).abs() < 1e-15);
        assert!((polar(abs(z), arg(z)) - z).norm_sqr() < 1e-30);
        assert!((cexp(Complex64::new(0.0, core::f64::consts::PI)) + 1.0).norm_sqr() < 1e-30);
        assert_eq!(powi(1.5, 3), 1.5 * 1.5 * 1.5);
        assert_eq!(powi(2.0, -2), 0.25);
        assert!((ln(exp(1.5)) - 1.5).abs() < 1e-15);
        assert_eq!(sin_cos(0.7), (sin(0.7), cos(0.7)));
    }
}

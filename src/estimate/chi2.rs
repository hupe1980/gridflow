//! The quantile of the χ² distribution, for the bad-data test of an estimate.
//!
//! `P(χ²_k ≤ x) = P(k/2, x/2)`, the regularized lower incomplete gamma function, from its series
//! below `a + 1` (Abramowitz & Stegun 1964, *Handbook of Mathematical Functions*, 6.5.29) and
//! its continued fraction above (6.5.31, evaluated by the modified Lentz method; Thompson &
//! Barnett 1986, J. Comput. Phys. 64(2)), with `ln Γ` from Stirling's series (6.1.40) after
//! the recurrence `Γ(z + 1) = z·Γ(z)`. The quantile is found by bisection.

use crate::math;

/// `ln Γ(z)` for `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    let mut shift = 0.0;
    let mut z = z;
    while z < 10.0 {
        shift += math::ln(z);
        z += 1.0;
    }
    let r = 1.0 / (z * z);
    let series = (1.0 / 12.0
        - r * (1.0 / 360.0
            - r * (1.0 / 1260.0 - r * (1.0 / 1680.0 - r * (1.0 / 1188.0 - r * 691.0 / 360_360.0)))))
        / z;
    (z - 0.5) * math::ln(z) - z + 0.5 * math::ln(2.0 * core::f64::consts::PI) + series - shift
}

/// The regularized lower incomplete gamma function `P(a, x)`.
fn lower_gamma(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let front = math::exp(a * math::ln(x) - x - ln_gamma(a));
    if x < a + 1.0 {
        // Σ xⁿ/(a(a+1)…(a+n)).
        let (mut term, mut sum, mut d) = (1.0 / a, 1.0 / a, a);
        for _ in 0..1000 {
            d += 1.0;
            term *= x / d;
            sum += term;
            if term < sum * 1e-16 {
                break;
            }
        }
        (front * sum).min(1.0)
    } else {
        // 1/(x + 1 − a − 1·(1 − a)/(x + 3 − a − 2·(2 − a)/(x + 5 − a − …))), the even part of
        // 6.5.31.
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut f = d;
        for i in 1..1000 {
            let an = -f64::from(i) * (f64::from(i) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (1.0 - front * f).max(0.0)
    }
}

/// The value a χ² variable with `k` degrees of freedom stays below with probability
/// `confidence` (in (0, 1)); NaN for `k = 0`.
pub(crate) fn quantile(k: usize, confidence: f64) -> f64 {
    if k == 0 || !(confidence > 0.0 && confidence < 1.0) {
        return f64::NAN;
    }
    let a = k as f64 / 2.0;
    let mut high = k as f64 + 10.0;
    while lower_gamma(a, high / 2.0) < confidence {
        high *= 2.0;
    }
    let mut low = 0.0;
    for _ in 0..200 {
        let mid = f64::midpoint(low, high);
        if lower_gamma(a, mid / 2.0) < confidence {
            low = mid;
        } else {
            high = mid;
        }
        if high - low <= 1e-12 * high {
            break;
        }
    }
    f64::midpoint(low, high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_match_tables() {
        // Abramowitz & Stegun 1964, table 26.8, to more digits (SciPy 1.x, chi2.ppf).
        for (k, c, x) in [
            (1, 0.95, 3.841_458_820_694_124),
            (2, 0.99, 9.210_340_371_976_184),
            (10, 0.99, 23.209_251_158_954_356),
            (30, 0.95, 43.772_971_825_742_19),
            (100, 0.95, 124.342_113_404_004_08),
            (1000, 0.99, 1_106.968_994_352_217),
        ] {
            let q = quantile(k, c);
            assert!((q - x).abs() < 1e-9 * x, "k {k}, {c}: {q} vs {x}");
        }
        assert!(quantile(0, 0.95).is_nan());
        assert!((ln_gamma(0.5) - math::ln(core::f64::consts::PI.sqrt())).abs() < 1e-14);
    }
}

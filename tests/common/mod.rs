//! Invariants every solution must satisfy, whatever the grid.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]
#![allow(dead_code)]

pub mod cgmes;

use gridflow::{ElementKind, Grid, Solution};

/// Power balance: sources + generators = loads + shunts + losses (relative 1e-6 or 1 mW),
/// every value finite, de-energized nodes at zero.
pub fn check(grid: &Grid, sol: &Solution) {
    let _ = grid;
    let a = sol.appliances();
    let (mut fed, mut drawn) = (0.0, 0.0);
    for k in 0..a.len() {
        assert!(a.p[k].is_finite() && a.q[k].is_finite(), "appliance {} not finite", a.id[k]);
        match a.kind[k] {
            ElementKind::Source | ElementKind::Generator => fed += a.p[k],
            _ => drawn += a.p[k],
        }
    }
    // Connection rows sum to their appliance's totals.
    let c = sol.connections();
    for k in 0..a.len() {
        let (p, q) = (0..c.len())
            .filter(|&r| c.id[r] == a.id[k] && c.kind[r] == a.kind[k])
            .fold((0.0, 0.0), |(p, q), r| (p + c.p[r], q + c.q[r]));
        let tol = 1e-9 * a.p[k].abs().max(a.q[k].abs()) + 1e-6;
        assert!(
            (p - a.p[k]).abs() <= tol && (q - a.q[k]).abs() <= tol,
            "connections of {} do not sum",
            a.id[k]
        );
    }
    // Kirchhoff's current law per island, independent of the solver's step test.
    let islands = sol.islands();
    for k in 0..islands.len() {
        assert!(
            islands.relative[k] <= 1e-6,
            "island {} off by {:.3e} A ({:.3e}) at {:?} {} {:?}",
            islands.island[k],
            islands.mismatch[k],
            islands.relative[k],
            islands.kind[k],
            islands.id[k],
            islands.terminal[k]
        );
    }
    let balance = fed - drawn - sol.losses();
    assert!(balance.abs() <= 1e-6 * fed.abs().max(drawn.abs()) + 1e-3, "power balance off by {balance} W");
    let n = sol.nodes();
    for k in 0..n.len() {
        assert!(n.voltage[k].re.is_finite() && n.voltage[k].im.is_finite());
        if !n.energized[k] {
            assert_eq!(n.voltage[k].norm(), 0.0);
        }
    }
    let b = sol.branches();
    for k in 0..b.len() {
        assert!(b.p_from[k].is_finite() && b.p_to[k].is_finite() && b.i_from[k].is_finite());
        if b.kind[k] == ElementKind::Line || b.kind[k] == ElementKind::Link {
            assert!(
                b.p_from[k] + b.p_to[k] >= -1e-6 * b.p_from[k].abs().max(1.0),
                "branch {} generates power",
                b.id[k]
            );
        }
    }
}

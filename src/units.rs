//! Physical quantities at the public boundary.
//!
//! Every quantity that enters or leaves the crate carries its unit in its type: a resistance is
//! [`Ohms`], never a bare `f64`. Constructors read like the quantity: `kv(0.4)`, `kw(11.0)`,
//! `ohm(0.206)`. In JSON the same quantities are plain numbers whose field name carries the
//! unit (`u_rated_v`, `p_w`, `r_ohm`). Per-unit values exist only inside the solver.

use core::fmt;
use serde::{Deserialize, Serialize};

macro_rules! unit {
    ($(#[$doc:meta])* $name:ident, $symbol:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub f64);

        impl $name {
            /// The value in the SI unit of this type.
            #[must_use]
            pub const fn value(self) -> f64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match f.precision() {
                    Some(p) => write!(f, "{:.*} {}", p, self.0, $symbol),
                    None => write!(f, "{} {}", self.0, $symbol),
                }
            }
        }
    };
}

unit!(
    /// Voltage in volts.
    Volts,
    "V"
);
unit!(
    /// Current in amperes.
    Amperes,
    "A"
);
unit!(
    /// Length in meters.
    Meters,
    "m"
);
unit!(
    /// Resistance or reactance in ohms.
    Ohms,
    "Ω"
);
unit!(
    /// Conductance or susceptance in siemens.
    Siemens,
    "S"
);
unit!(
    /// Capacitance in farads.
    Farads,
    "F"
);
unit!(
    /// Active power in watts.
    Watts,
    "W"
);
unit!(
    /// Reactive power in volt-amperes reactive.
    Vars,
    "var"
);
unit!(
    /// Apparent power in volt-amperes.
    VoltAmperes,
    "VA"
);

/// Volts.
#[must_use]
pub const fn v(value: f64) -> Volts {
    Volts(value)
}
/// Kilovolts.
#[must_use]
pub const fn kv(value: f64) -> Volts {
    Volts(value * 1e3)
}
/// Amperes.
#[must_use]
pub const fn a(value: f64) -> Amperes {
    Amperes(value)
}
/// Meters.
#[must_use]
pub const fn m(value: f64) -> Meters {
    Meters(value)
}
/// Kilometers.
#[must_use]
pub const fn km(value: f64) -> Meters {
    Meters(value * 1e3)
}
/// Ohms.
#[must_use]
pub const fn ohm(value: f64) -> Ohms {
    Ohms(value)
}
/// Siemens.
#[must_use]
pub const fn siemens(value: f64) -> Siemens {
    Siemens(value)
}
/// Farads.
#[must_use]
pub const fn farad(value: f64) -> Farads {
    Farads(value)
}
/// Microfarads.
#[must_use]
pub const fn uf(value: f64) -> Farads {
    Farads(value * 1e-6)
}
/// Nanofarads.
#[must_use]
pub const fn nf(value: f64) -> Farads {
    Farads(value * 1e-9)
}
/// Watts.
#[must_use]
pub const fn w(value: f64) -> Watts {
    Watts(value)
}
/// Kilowatts.
#[must_use]
pub const fn kw(value: f64) -> Watts {
    Watts(value * 1e3)
}
/// Megawatts.
#[must_use]
pub const fn mw(value: f64) -> Watts {
    Watts(value * 1e6)
}
/// Volt-amperes reactive.
#[must_use]
pub const fn var(value: f64) -> Vars {
    Vars(value)
}
/// Kilovolt-amperes reactive.
#[must_use]
pub const fn kvar(value: f64) -> Vars {
    Vars(value * 1e3)
}
/// Volt-amperes.
#[must_use]
pub const fn va(value: f64) -> VoltAmperes {
    VoltAmperes(value)
}
/// Kilovolt-amperes.
#[must_use]
pub const fn kva(value: f64) -> VoltAmperes {
    VoltAmperes(value * 1e3)
}
/// Megavolt-amperes.
#[must_use]
pub const fn mva(value: f64) -> VoltAmperes {
    VoltAmperes(value * 1e6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_scale_to_si() {
        assert_eq!(kv(0.4), Volts(400.0));
        assert_eq!(kw(11.0).value(), 11_000.0);
        assert_eq!(mva(0.63), VoltAmperes(630_000.0));
        assert!((nf(250.0).value() - 250e-9).abs() < 1e-20);
        assert_eq!(format!("{:.1}", kv(0.4)), "400.0 V");
    }
}

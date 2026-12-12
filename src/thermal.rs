//! The temperature of oil-immersed transformers (IEC 60076-7:2005, read as its identical
//! adoption IS 2026 (Part 7):2009).
//!
//! The top-oil temperature `θ_o` and the two parts of the hot-spot gradient follow linear
//! differential equations (8.2.3, equations C.1 to C.5), with the load factor `K` (load
//! current over rated current) and the outside temperature `θ_a`:
//!
//! - `k_11·τ_o·dθ_o/dt = ((1 + K²R)/(1 + R))^x·Δθ_or + θ_a − θ_o`
//! - `k_22·τ_w·dΔθ_h1/dt = k_21·K^y·Δθ_hr − Δθ_h1`
//! - `(τ_o/k_22)·dΔθ_h2/dt = (k_21 − 1)·K^y·Δθ_hr − Δθ_h2`
//! - hot spot `θ_h = θ_o + Δθ_h1 − Δθ_h2`
//!
//! While `K` and `θ_a` are constant each solution is an exponential, so a step of any length is
//! exact. The relative ageing rate (6.2) is `V = 2^((θ_h − 98)/6)` for plain paper and
//! `V = exp(15000/(110 + 273) − 15000/(θ_h + 273))` for thermally upgraded paper; the loss of
//! life (6.3) is `∫V dt`, here by Gauss-Legendre quadrature.
#![deny(clippy::indexing_slicing)]

use crate::error::{Error, Problem};
use crate::math;
use crate::model::{Cooling, ElementKind, Id, Thermal, Transformer};

/// The longest step: 31 days (s).
pub(crate) const LONGEST_STEP_S: f64 = 31.0 * 86_400.0;

/// Temperatures and ageing over a series of steps, one row per step; see
/// [`Thermal::temperatures`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalSeries {
    /// Top-oil temperature at the end of the step (°C).
    pub top_oil_c: Vec<f64>,
    /// Hot-spot temperature at the end of the step (°C).
    pub hot_spot_c: Vec<f64>,
    /// Highest hot-spot temperature within the step (°C).
    pub hot_spot_max_c: Vec<f64>,
    /// Mean relative ageing rate over the step; 1 is normal ageing.
    pub ageing_rate: Vec<f64>,
    /// Life lost since the start, in hours of normal ageing.
    pub loss_of_life_h: Vec<f64>,
}

impl Thermal {
    /// The transformer data of one kind of cooling, all from the standard's tables.
    #[must_use]
    pub fn new(cooling: Cooling) -> Thermal {
        Thermal { cooling, ..Thermal::default() }
    }

    /// The temperatures of a transformer without a grid: one load factor (load current over
    /// rated current) and one outside temperature (°C) per step of `seconds`, each constant
    /// within its step. It starts in the steady state of the first step. The result does not
    /// depend on how a constant load is divided into steps.
    ///
    /// # Errors
    /// [`Error::Invalid`] for data out of range, a missing [`Thermal::loss_ratio`], series of
    /// different length, a negative or non-finite load factor, a temperature that is not
    /// finite or below −273 °C, and a step that is not positive or longer than 31 days.
    ///
    /// ```
    /// use gridflow::{Cooling, Thermal};
    ///
    /// let transformer = Thermal { loss_ratio: Some(6.0), ..Thermal::new(Cooling::Distribution) };
    /// // Two hours at 130 % load on a cold evening, after a day at 60 %.
    /// let t = transformer.temperatures(&[0.6, 1.3, 1.3], &[5.0; 3], 3600.0)?;
    /// println!("{:.0} °C, {:.2} h of life", t.hot_spot_c[2], t.loss_of_life_h[2]);
    /// # Ok::<(), gridflow::Error>(())
    /// ```
    pub fn temperatures(
        &self,
        loading: &[f64],
        ambient_c: &[f64],
        seconds: f64,
    ) -> Result<ThermalSeries, Error> {
        let mut found = problems(self, None, self.loss_ratio);
        let mut bad = |message: String, fix: &str| {
            found.push(Problem::new(
                ElementKind::Transformer,
                None,
                Some("thermal"),
                "out_of_range",
                message,
                fix,
            ));
        };
        if loading.len() != ambient_c.len() {
            bad(
                format!("{} load factors and {} temperatures", loading.len(), ambient_c.len()),
                "give one outside temperature per load factor",
            );
        }
        if let Some(k) = loading.iter().find(|k| !(k.is_finite() && **k >= 0.0)) {
            bad(
                format!("the load factor {k} is out of range"),
                "give load current over rated current, e.g. 0.8",
            );
        }
        if let Some(t) = ambient_c.iter().find(|t| !valid_ambient(**t)) {
            bad(format!("the outside temperature {t} is out of range"), "give it in °C");
        }
        if !valid_duration(seconds) {
            bad(format!("a step of {seconds} s is out of range"), "give a step above 0 s and up to 31 days");
        }
        let (true, Some(model)) = (found.is_empty(), Params::new(self, self.loss_ratio)) else {
            return Err(Error::Invalid(found));
        };
        let mut out = ThermalSeries::default();
        let mut state: Option<Heat> = None;
        let mut lost = 0.0;
        for (&k, &ambient) in loading.iter().zip(ambient_c) {
            let target = model.steady(Some(k), ambient);
            let passed = model.advance(state.unwrap_or(target), target, seconds);
            lost += passed.ageing_s;
            out.top_oil_c.push(passed.heat.oil);
            out.hot_spot_c.push(passed.heat.hot_spot());
            out.hot_spot_max_c.push(passed.hottest);
            out.ageing_rate.push(passed.ageing_s / seconds);
            out.loss_of_life_h.push(lost / 3600.0);
            state = Some(passed.heat);
        }
        Ok(out)
    }
}

/// Whether a step of `seconds` can be taken.
pub(crate) fn valid_duration(seconds: f64) -> bool {
    seconds > 0.0 && seconds <= LONGEST_STEP_S
}

/// Whether `celsius` is a temperature.
pub(crate) fn valid_ambient(celsius: f64) -> bool {
    celsius.is_finite() && celsius > -273.0
}

/// The loss ratio of `t`: given, or load over no-load losses.
pub(crate) fn loss_ratio(t: &Transformer) -> Option<f64> {
    t.thermal.and_then(|h| h.loss_ratio).or_else(|| (t.p0.0 > 0.0).then(|| t.pk.0 / t.p0.0))
}

/// Every problem of `t`, for the transformer `id` with the loss ratio `ratio`.
pub(crate) fn problems(t: &Thermal, id: Option<Id>, ratio: Option<f64>) -> Vec<Problem> {
    let mut out = Vec::new();
    let mut push = |rule: &'static str, message: String, fix: &str| {
        out.push(Problem::new(ElementKind::Transformer, id, Some("thermal"), rule, message, fix));
    };
    if ratio.is_none() {
        push(
            "missing",
            "the ratio of load to no-load losses is not given".into(),
            if id.is_some() { "give p0_w and pk_w, or thermal.loss_ratio" } else { "give loss_ratio" },
        );
    }
    let rises = "give the rated temperature rise in K, or leave it out";
    let minutes = "give the time constant in minutes, at least 1, or leave it out";
    let exponent = "give the exponent as a number above 0 and up to 3, or leave it out";
    let constant = "give the constant between 0.1 and 10 (k21 at least 1), or leave it out";
    for (name, value, lo, hi, fix) in [
        ("loss_ratio", t.loss_ratio, 0.0, 1e3, "give load losses over no-load losses, e.g. 6"),
        ("top_oil_rise_k", t.top_oil_rise_k, 1.0, 200.0, rises),
        ("hot_spot_rise_k", t.hot_spot_rise_k, 1.0, 200.0, rises),
        ("oil_minutes", t.oil_minutes, 1.0, 1e4, minutes),
        ("winding_minutes", t.winding_minutes, 1.0, 1e4, minutes),
        ("oil_exponent", t.oil_exponent, f64::MIN_POSITIVE, 3.0, exponent),
        ("winding_exponent", t.winding_exponent, f64::MIN_POSITIVE, 3.0, exponent),
        ("k11", t.k11, 0.1, 10.0, constant),
        ("k21", t.k21, 1.0, 10.0, constant),
        ("k22", t.k22, 0.1, 10.0, constant),
    ] {
        if let Some(value) = value {
            if !(lo..=hi).contains(&value) {
                push("out_of_range", format!("{name} {value} is out of range"), fix);
            }
        }
    }
    out
}

/// The constants of one transformer, times in seconds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    ratio: f64,
    oil_rise: f64,
    hot_spot_rise: f64,
    x: f64,
    y: f64,
    k21: f64,
    /// `k_11·τ_o`, `k_22·τ_w` and `τ_o/k_22`.
    tau: [f64; 3],
    upgraded: bool,
}

/// The temperatures of one transformer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Heat {
    /// Top oil (°C).
    pub oil: f64,
    /// The two parts of the hot-spot gradient (K).
    h1: f64,
    h2: f64,
}

impl Heat {
    /// Hot-spot temperature (°C).
    pub fn hot_spot(&self) -> f64 {
        self.oil + self.h1 - self.h2
    }
}

/// What happened in an interval.
pub(crate) struct Passed {
    pub heat: Heat,
    /// Highest hot-spot temperature (°C).
    pub hottest: f64,
    /// Time of normal ageing that costs the same life (s).
    pub ageing_s: f64,
}

/// Nodes and weights of the four-point Gauss-Legendre rule on [0, 1].
const GAUSS: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.173_927_422_568_726_93),
    (0.330_009_478_207_571_87, 0.326_072_577_431_273_07),
    (0.669_990_521_792_428_1, 0.326_072_577_431_273_07),
    (0.930_568_155_797_026_3, 0.173_927_422_568_726_93),
];

impl Params {
    /// The constants of `t`: given, or from Table 5 (exponents, `k`, time constants) and
    /// Table E.1 (rated rises) of the standard. `None` without a loss ratio.
    pub fn new(t: &Thermal, ratio: Option<f64>) -> Option<Params> {
        // x, y, k11, k21, k22, τ_o and τ_w (min), Δθ_or and Δθ_hr (K).
        let [x, y, k11, k21, k22, oil, winding, oil_rise, hot_spot_rise] = match t.cooling {
            Cooling::Distribution => [0.8, 1.6, 1.0, 1.0, 2.0, 180.0, 4.0, 55.0, 23.0],
            Cooling::Onan => [0.8, 1.3, 0.5, 2.0, 2.0, 210.0, 10.0, 52.0, 26.0],
            Cooling::Onaf => [0.8, 1.3, 0.5, 2.0, 2.0, 150.0, 7.0, 52.0, 26.0],
            Cooling::Of => [1.0, 1.3, 1.0, 1.3, 1.0, 90.0, 7.0, 56.0, 22.0],
            Cooling::Od => [1.0, 2.0, 1.0, 1.0, 1.0, 90.0, 7.0, 49.0, 29.0],
        };
        let k22 = t.k22.unwrap_or(k22);
        let oil = 60.0 * t.oil_minutes.unwrap_or(oil);
        Some(Params {
            ratio: ratio?,
            oil_rise: t.top_oil_rise_k.unwrap_or(oil_rise),
            hot_spot_rise: t.hot_spot_rise_k.unwrap_or(hot_spot_rise),
            x: t.oil_exponent.unwrap_or(x),
            y: t.winding_exponent.unwrap_or(y),
            k21: t.k21.unwrap_or(k21),
            tau: [t.k11.unwrap_or(k11) * oil, k22 * 60.0 * t.winding_minutes.unwrap_or(winding), oil / k22],
            upgraded: t.upgraded_paper,
        })
    }

    /// The steady state at the load factor `k` (`None`: not energized, so without losses) and
    /// the outside temperature `ambient` (°C).
    pub fn steady(&self, k: Option<f64>, ambient: f64) -> Heat {
        let Some(k) = k else { return Heat { oil: ambient, h1: 0.0, h2: 0.0 } };
        let gradient = math::pow(k, self.y) * self.hot_spot_rise;
        Heat {
            oil: ambient + math::pow((1.0 + k * k * self.ratio) / (1.0 + self.ratio), self.x) * self.oil_rise,
            h1: self.k21 * gradient,
            h2: (self.k21 - 1.0) * gradient,
        }
    }

    /// Relative ageing rate at the hot-spot temperature `c` (°C).
    fn ageing(&self, c: f64) -> f64 {
        if self.upgraded {
            math::exp(15_000.0 / (110.0 + 273.0) - 15_000.0 / (c + 273.0))
        } else {
            math::exp2((c - 98.0) / 6.0)
        }
    }

    /// `seconds` from `from` towards the steady state `to`.
    pub fn advance(&self, from: Heat, to: Heat, seconds: f64) -> Passed {
        let [oil, winding, flow] = self.tau;
        let at = |t: f64| Heat {
            oil: to.oil + (from.oil - to.oil) * math::exp(-t / oil),
            h1: to.h1 + (from.h1 - to.h1) * math::exp(-t / winding),
            h2: to.h2 + (from.h2 - to.h2) * math::exp(-t / flow),
        };
        let shortest = oil.min(winding).min(flow);
        let (mut t, mut ageing_s) = (0.0, 0.0);
        let mut hottest = from.hot_spot();
        // Panels grow with the time passed: the fast exponentials have faded by then, so a
        // step of a month takes about a hundred panels.
        while t < seconds {
            let panel = (0.1 * (shortest + t)).min(seconds - t);
            for (node, weight) in GAUSS {
                let c = at(t + node * panel).hot_spot();
                hottest = hottest.max(c);
                ageing_s += weight * panel * self.ageing(c);
            }
            let next = t + panel;
            t = if next > t { next } else { seconds };
        }
        let heat = at(seconds);
        Passed { heat, hottest: hottest.max(heat.hot_spot()), ageing_s }
    }
}

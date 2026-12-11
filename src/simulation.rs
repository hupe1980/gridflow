//! Simulation over time: steps that depend on the step before.
//!
//! The caller advances a [`Simulation`] step by step with the loads of each step, constant
//! within it. Between two tap movements nothing in the grid changes, so a step jumps from one
//! movement to the next: solve, measure the controlled voltages, wait for the earliest delay to
//! end, move, solve again. A regulator acts with definite-time delays: the first movement when
//! its voltage has been on one side of the band for [`Regulator::delay_s`], each further one
//! [`Regulator::step_delay_s`] later, one position at a time, as the `Delay` and `TapDelay`
//! properties of `OpenDSS`'s `RegControl` act in time mode (EPRI, `OpenDSS` documentation).
//!
//! A battery's energy follows `dE/dt = η_c·P` charging and `dE/dt = −P/η_d` discharging, with
//! the power `P` at the grid connection (`OpenDSS` documentation, `Storage`: `%EffCharge`,
//! `%EffDischarge`). Transformer temperatures follow IEC 60076-7, see
//! [`Thermal`](crate::model::Thermal).
//!
//! A step works on a copy of the state and keeps it only when everything succeeded.
#![deny(clippy::indexing_slicing)]

use crate::batch::Net;
use crate::error::{Error, Problem};
use crate::model::{ElementKind, Id, Model, Storage};
use crate::regulate::Search;
use crate::solve::batch::{Plan, Switching};
use crate::solve::{self, Options, Symmetry, Taps};
use crate::thermal::{self, Heat, Params};
use crate::{Batch, Grid, RegulatorTable, Solution};
use std::sync::Arc;

#[cfg(doc)]
use crate::Regulator;

/// Most tap movements in one step.
const MOVEMENTS: usize = 10_000;

/// Times closer than this are the same (s).
const SAME_TIME: f64 = 1e-6;

/// A grid that is stepped through time.
///
/// Each [`Simulation::step`] takes the loads, generation, source voltages and switching of that
/// step as a [`Batch`] of one scenario; what it leaves out keeps the grid's value, not the last
/// step's. Tap positions, states of charge and transformer temperatures carry over. Control is
/// ordinary code between the steps, and a clone tries an action without taking it.
///
/// ```
/// use gridflow::model::{Load, Storage};
/// use gridflow::units::{Vars, Watts};
/// use gridflow::{Batch, Grid, Options, Profile};
///
/// let mut model = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?.model().clone();
/// // A battery of 50 kWh at node 3.
/// model.generators.push(Load::new(90, 3, Watts(0.0), Vars(0.0)).storing(Storage::new(50e3)));
/// let mut sim = Grid::new(model)?.simulation(&Options::default())?;
///
/// let mut battery_w = 0.0;
/// for load_w in [60e3, 90e3, 120e3] {
///     let step = sim.step(
///         900.0,
///         &Batch::new(1)
///             .load(Profile::new(40).p_w(vec![load_w]))
///             .generator(Profile::new(90).p_w(vec![battery_w])),
///     )?;
///     // The caller's control: the next step's battery power from this step's loading.
///     let loading = step.solution.branches().loading.iter().flatten().fold(0.0f64, |a, &b| a.max(b));
///     battery_w = if loading > 0.6 { 20e3 } else { 0.0 };
/// }
/// assert!(sim.soc(90).unwrap() <= 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct Simulation {
    grid: Grid,
    options: Options,
    symmetry: Symmetry,
    /// The switched-on regulators; `None` when there are none or taps are held.
    search: Option<Search>,
    /// The delays of `search`'s regulators (s): before the first movement, between movements.
    delays: Vec<(f64, f64)>,
    /// Batteries: position in the model's generators, and their data.
    batteries: Vec<(usize, Storage)>,
    /// Transformers with thermal data: position in the model's transformers, and constants.
    heated: Vec<(usize, Params)>,
    ambient_c: f64,
    state: State,
    /// The network of the grid as given, and the last one at other taps or switching.
    base: Arc<Net<'static>>,
    other: Option<(Key, Arc<Net<'static>>)>,
}

/// What distinguishes a network from the grid's: switching, and tap positions (transformer
/// index, position) other than the grid's.
type Key = (Switching, Vec<(usize, i32)>);

/// What a step changes.
#[derive(Clone, Debug)]
struct State {
    time_s: f64,
    /// Per regulator of the search: its position and running delay.
    taps: Vec<(i32, Option<Timer>)>,
    /// Per battery: its energy (Wh).
    energy: Vec<f64>,
    /// Per heated transformer: its temperatures (`None` before the first step) and the life
    /// it has lost (s).
    heat: Vec<(Option<Heat>, f64)>,
}

/// A voltage outside the band, waiting for its movement.
#[derive(Clone, Copy, Debug)]
struct Timer {
    side: i8,
    left_s: f64,
}

/// One movement of a tap changer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TapMovement {
    /// When, in seconds since the start of the simulation.
    pub time_s: f64,
    /// The regulator that moved it.
    pub regulator: Id,
    /// The position before.
    pub from: i32,
    /// The position after.
    pub to: i32,
}

/// The batteries of a [`Step`], one row per generator with storage, in model order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatteryTable {
    /// Generator id.
    pub id: Vec<Id>,
    /// The power asked for (W; positive discharges).
    pub requested_w: Vec<f64>,
    /// The mean power delivered over the step (W).
    pub power_w: Vec<f64>,
    /// State of charge at the end of the step.
    pub soc: Vec<f64>,
    /// Energy at the end of the step (Wh).
    pub energy_wh: Vec<f64>,
}

/// The transformers with thermal data of a [`Step`], in model order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TemperatureTable {
    /// Transformer id.
    pub id: Vec<Id>,
    /// Loading of its most loaded phase at the end of the step (the load factor `K`); NaN when
    /// it is not energized.
    pub loading: Vec<f64>,
    /// Top-oil temperature at the end of the step (°C).
    pub top_oil_c: Vec<f64>,
    /// Hot-spot temperature at the end of the step (°C).
    pub hot_spot_c: Vec<f64>,
    /// Highest hot-spot temperature within the step (°C).
    pub hot_spot_max_c: Vec<f64>,
    /// Mean relative ageing rate over the step; 1 is normal ageing.
    pub ageing_rate: Vec<f64>,
    /// Life lost since the start of the simulation, in hours of normal ageing.
    pub loss_of_life_h: Vec<f64>,
}

/// The result of [`Simulation::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// The end of the step, in seconds since the start of the simulation.
    pub time_s: f64,
    /// The power flow at the end of the step, after its last tap movement.
    pub solution: Solution,
    /// The tap movements within the step, in order.
    pub movements: Vec<TapMovement>,
    /// The batteries.
    pub batteries: BatteryTable,
    /// The transformers with thermal data.
    pub temperatures: TemperatureTable,
}

impl core::fmt::Debug for Simulation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Simulation")
            .field("grid", &self.grid)
            .field("time_s", &self.state.time_s)
            .finish_non_exhaustive()
    }
}

impl Simulation {
    pub(crate) fn new(grid: &Grid, options: &Options) -> Result<Simulation, Error> {
        options.check()?;
        if !matches!(options.taps, Taps::Band | Taps::Hold) {
            return Err(Error::Unsupported {
                what: format!(
                    "taps {} in a simulation: they follow their delays (band) or are held (hold)",
                    options.taps.as_str()
                ),
            });
        }
        let model = grid.model();
        let search = Search::new(model, options.taps);
        let taps: Vec<(usize, i32)> = search.iter().flat_map(Search::taps).collect();
        let symmetry = options.symmetry.resolve(model);
        let batteries: Vec<(usize, Storage)> =
            model.generators.iter().enumerate().filter_map(|(i, g)| Some((i, g.storage?))).collect();
        let heated: Vec<(usize, Params)> = model
            .transformers
            .iter()
            .enumerate()
            .filter_map(|(i, t)| Some((i, Params::new(t.thermal.as_ref()?, thermal::loss_ratio(t))?)))
            .collect();
        let state = State {
            time_s: 0.0,
            taps: taps.iter().map(|&(_, position)| (position, None)).collect(),
            energy: batteries.iter().map(|(_, s)| s.soc * s.energy_wh).collect(),
            heat: vec![(None, 0.0); heated.len()],
        };
        let prep = grid.prepared(symmetry)?;
        let plan = Plan::new(&prep, model, Arc::new(Batch::new(1)))?;
        let base = Arc::new(grid.net(symmetry, &plan, 0)?.into_owned());
        Ok(Simulation {
            delays: taps
                .iter()
                .filter_map(|&(r, _)| model.regulators.get(r).map(|r| (r.delay_s, r.step_delay_s)))
                .collect(),
            grid: grid.clone(),
            options: *options,
            symmetry,
            search,
            batteries,
            heated,
            ambient_c: 20.0,
            state,
            base,
            other: None,
        })
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// The time since the start (s).
    #[must_use]
    pub fn time_s(&self) -> f64 {
        self.state.time_s
    }

    /// The state of charge of the battery `generator`; `None` when it has no storage.
    #[must_use]
    pub fn soc(&self, generator: Id) -> Option<f64> {
        let model = self.grid.model();
        let k = self
            .batteries
            .iter()
            .position(|&(i, _)| model.generators.get(i).map(|g| g.id) == Some(generator))?;
        Some(self.state.energy.get(k)? / self.batteries.get(k)?.1.energy_wh)
    }

    /// Set the temperature around the transformers (°C) from the next step on; 20 °C at the
    /// start.
    pub fn set_ambient(&mut self, celsius: f64) {
        self.ambient_c = celsius;
    }

    /// Advance by `seconds` with `inputs`, a batch of one scenario, constant within the step.
    ///
    /// A battery delivers the active power its generator is asked for, cut to its limits and to
    /// the constant power that reaches the end of its range at the end of the step. A tap
    /// movement that falls on the end of the step belongs to it.
    ///
    /// # Errors
    /// On any error the simulation is as before the step. [`Error::Invalid`] for a step that is
    /// not positive or longer than 31 days, an outside temperature that is none, and a batch
    /// with other than one scenario or invalid profiles; the errors of [`Grid::solve`];
    /// [`Error::Regulation`] when taps still move after 10,000 movements, as with a band
    /// narrower than one position.
    pub fn step(&mut self, seconds: f64, inputs: &Batch) -> Result<Step, Error> {
        self.check(seconds, inputs)?;
        let grid = self.grid.clone();
        let model = grid.model();
        let prep = grid.prepared(self.symmetry)?;
        let mut plan = Plan::new(&prep, model, Arc::new(inputs.clone()))?;
        let requested = self.cut(&mut plan, &prep, inputs, seconds)?;
        let mut next = self.state.clone();
        let mut delivered_wh = vec![0.0; self.batteries.len()];
        let mut passed = vec![(f64::NEG_INFINITY, 0.0); self.heated.len()];
        let mut movements = Vec::new();
        let mut left = seconds;
        let (solution, loading) = loop {
            let net = self.network(&plan, &next)?;
            let case = plan
                .cases_of(&net.prep, &net.base, &[0])
                .pop()
                .ok_or_else(|| Error::Unsupported { what: "an empty step".into() })?;
            let converged = solve::run(&net.prep, &case, &self.options)?;
            let u = self.search.as_ref().map(|s| s.measure(&net.prep.network, &case.fixed, &converged.v));
            let regulators = if net.model.regulators.is_empty() {
                RegulatorTable::default()
            } else {
                Search::held(&net.model, &net.prep.network, &case.fixed, &converged.v)
            };
            let solution = Grid::solution_on(
                &net.model,
                &net.topology,
                &net.prep,
                &case,
                self.symmetry,
                self.options.tolerance,
                converged,
                regulators,
            );

            // The time to the next movement, or to the end.
            self.wait(&mut next, u.as_deref().unwrap_or_default());
            let wait = next.taps.iter().filter_map(|t| t.1).map(|t| t.left_s).fold(f64::INFINITY, f64::min);
            let moves = wait <= left + SAME_TIME;
            let interval = if moves { wait.min(left) } else { left };

            let powers = self.powers(model, &solution);
            for ((&(_, storage), energy), (p, delivered)) in
                self.batteries.iter().zip(&mut next.energy).zip(powers.into_iter().zip(&mut delivered_wh))
            {
                let wh = p * interval / 3600.0;
                *delivered += wh;
                let taken =
                    if p < 0.0 { wh * storage.efficiency_charge } else { wh / storage.efficiency_discharge };
                // The cut keeps the range up to rounding.
                *energy = (*energy - taken)
                    .clamp(storage.soc_min * storage.energy_wh, storage.soc_max * storage.energy_wh);
            }
            let loading = self.loading(model, &solution);
            for (((_, params), &k), ((heat, lost), (hottest, ageing))) in
                self.heated.iter().zip(&loading).zip(next.heat.iter_mut().zip(&mut passed))
            {
                let target = params.steady(Some(k).filter(|k| k.is_finite()), self.ambient_c);
                let p = params.advance(heat.unwrap_or(target), target, interval);
                *heat = Some(p.heat);
                *lost += p.ageing_s;
                *hottest = hottest.max(p.hottest);
                *ageing += p.ageing_s;
            }
            left -= interval;
            for timer in next.taps.iter_mut().filter_map(|t| t.1.as_mut()) {
                timer.left_s -= interval;
            }
            if !moves {
                break (solution, loading);
            }
            let time_s = next.time_s + (seconds - left);
            self.advance_taps(&mut next, u.as_deref().unwrap_or_default(), time_s, &mut movements);
            if movements.len() > MOVEMENTS {
                return Err(hunting(&movements));
            }
        };
        next.time_s += seconds;

        let mut batteries = BatteryTable::default();
        for (k, &(i, storage)) in self.batteries.iter().enumerate() {
            let at = |v: &[f64]| v.get(k).copied().unwrap_or(f64::NAN);
            batteries.id.push(model.generators.get(i).map_or(0, |g| g.id));
            batteries.requested_w.push(at(&requested));
            batteries.power_w.push(at(&delivered_wh) * 3600.0 / seconds);
            batteries.energy_wh.push(at(&next.energy));
            batteries.soc.push(at(&next.energy) / storage.energy_wh);
        }
        let mut temperatures = TemperatureTable::default();
        for (((&(i, _), &loading), &(heat, lost)), &(hottest, ageing)) in
            self.heated.iter().zip(&loading).zip(&next.heat).zip(&passed)
        {
            temperatures.id.push(model.transformers.get(i).map_or(0, |t| t.id));
            temperatures.loading.push(loading);
            temperatures.top_oil_c.push(heat.map_or(f64::NAN, |h| h.oil));
            temperatures.hot_spot_c.push(heat.map_or(f64::NAN, |h| h.hot_spot()));
            temperatures.hot_spot_max_c.push(hottest);
            temperatures.ageing_rate.push(ageing / seconds);
            temperatures.loss_of_life_h.push(lost / 3600.0);
        }
        let time_s = next.time_s;
        self.state = next;
        Ok(Step { time_s, solution, movements, batteries, temperatures })
    }

    /// Check the arguments of a step; every problem at once.
    fn check(&self, seconds: f64, inputs: &Batch) -> Result<(), Error> {
        let mut problems = Vec::new();
        let mut bad = |field: &'static str, rule: &'static str, message: String, fix: &str| {
            problems.push(Problem::new(ElementKind::Scenario, None, Some(field), rule, message, fix));
        };
        if !thermal::valid_duration(seconds) {
            bad(
                "seconds",
                "out_of_range",
                format!("a step of {seconds} s is out of range"),
                "give a step above 0 s and up to 31 days",
            );
        }
        if !thermal::valid_ambient(self.ambient_c) {
            bad(
                "ambient_c",
                "out_of_range",
                format!("the outside temperature {} is out of range", self.ambient_c),
                "give it in °C",
            );
        }
        if inputs.len() != 1 {
            bad(
                "inputs",
                "wrong_length",
                format!("a step takes a batch of one scenario, not {}", inputs.len()),
                "give Batch::new(1), or one scenario of a longer batch with Batch::scenario",
            );
        }
        if !inputs.lines().is_empty() {
            bad(
                "inputs",
                "line_parameters",
                "lines keep their parameters over a simulation".into(),
                "give the line its parameters in the grid",
            );
        }
        if problems.is_empty() { Ok(()) } else { Err(Error::Invalid(problems)) }
    }

    /// The power asked of every battery (W), and `plan` with the powers they can deliver over
    /// the step.
    fn cut(
        &self,
        plan: &mut Plan,
        prep: &solve::Prepared,
        inputs: &Batch,
        seconds: f64,
    ) -> Result<Vec<f64>, Error> {
        let model = self.grid.model();
        let mut out = Vec::with_capacity(self.batteries.len());
        let mut changed: Option<Batch> = None;
        for (&(i, s), &energy) in self.batteries.iter().zip(&self.state.energy) {
            let Some(generator) = model.generators.get(i) else { continue };
            let powers = plan.requested(generator, model, 0);
            let asked: f64 = powers.iter().sum();
            out.push(asked);
            let per_hour = 3600.0 / seconds;
            let (limit, available) = if asked < 0.0 {
                (s.charge_max_w, (s.soc_max * s.energy_wh - energy) * per_hour / s.efficiency_charge)
            } else {
                (s.discharge_max_w, (energy - s.soc_min * s.energy_wh) * per_hour * s.efficiency_discharge)
            };
            let most = limit.unwrap_or(f64::INFINITY).min(available.max(0.0));
            if asked.abs() > most {
                let share = most / asked.abs();
                let cut = powers.iter().map(|p| p * share).collect();
                changed = Some(changed.unwrap_or_else(|| inputs.clone()).with_power(generator.id, cut));
            }
        }
        if let Some(batch) = changed {
            *plan = Plan::new(prep, model, Arc::new(batch))?;
        }
        Ok(out)
    }

    /// The network of `plan`'s switching at the taps of `state`.
    fn network(&mut self, plan: &Plan, state: &State) -> Result<Arc<Net<'static>>, Error> {
        let model = self.grid.model();
        let switching = plan.state_of(0);
        let taps: Vec<(usize, i32)> = self
            .search
            .iter()
            .flat_map(|s| state.taps.iter().enumerate().filter_map(|(k, t)| Some((s.transformer(k)?, t.0))))
            .filter(|&(t, position)| {
                model.transformers.get(t).and_then(|t| t.tap).is_some_and(|tap| tap.pos != position)
            })
            .collect();
        let key =
            (plan.states().get(switching as usize).map(|s| s.switching.clone()).unwrap_or_default(), taps);
        if key == Key::default() {
            return Ok(Arc::clone(&self.base));
        }
        if let Some((_, net)) = self.other.as_ref().filter(|(k, _)| *k == key) {
            return Ok(Arc::clone(net));
        }
        let mut net = self.grid.net(self.symmetry, plan, switching)?;
        if !key.1.is_empty() {
            net = Grid::tapped(&net, self.symmetry, key.1.iter().copied())?;
        }
        let net = Arc::new(net.into_owned());
        self.other = Some((key, Arc::clone(&net)));
        Ok(net)
    }

    /// Start, keep or stop every regulator's delay at the controlled voltages `u`.
    fn wait(&self, state: &mut State, u: &[f64]) {
        let Some(search) = &self.search else { return };
        for (k, ((tap, &u), &(first, _))) in state.taps.iter_mut().zip(u).zip(&self.delays).enumerate() {
            tap.1 = match (search.towards_band(k, tap.0, u), tap.1) {
                (None, _) => None,
                (Some((_, side)), Some(timer)) if timer.side == side => Some(timer),
                (Some((_, side)), _) => Some(Timer { side, left_s: first }),
            };
        }
    }

    /// Move every tap whose delay is over and start its delay between movements.
    fn advance_taps(&self, state: &mut State, u: &[f64], time_s: f64, movements: &mut Vec<TapMovement>) {
        let Some(search) = &self.search else { return };
        let model = self.grid.model();
        for (k, (((index, _), tap), (&u, &(_, next)))) in
            search.taps().zip(&mut state.taps).zip(u.iter().zip(&self.delays)).enumerate()
        {
            let Some(timer) = tap.1.as_mut().filter(|t| t.left_s <= SAME_TIME) else { continue };
            let Some((to, _)) = search.towards_band(k, tap.0, u) else { continue };
            timer.left_s = next;
            let regulator = model.regulators.get(index).map_or(0, |r| r.id);
            movements.push(TapMovement { time_s, regulator, from: tap.0, to });
            tap.0 = to;
        }
    }

    /// The active power every battery delivers (W).
    fn powers(&self, model: &Model, solution: &Solution) -> Vec<f64> {
        let t = solution.appliances();
        self.batteries
            .iter()
            .map(|&(i, _)| {
                let id = model.generators.get(i).map(|g| g.id);
                t.id.iter()
                    .position(|&x| Some(x) == id)
                    .and_then(|row| t.p.get(row).copied())
                    .filter(|p| p.is_finite())
                    .unwrap_or(0.0)
            })
            .collect()
    }

    /// The loading of every heated transformer; NaN when it is not energized.
    fn loading(&self, model: &Model, solution: &Solution) -> Vec<f64> {
        let t = solution.branches();
        self.heated
            .iter()
            .map(|&(i, _)| {
                let id = model.transformers.get(i).map(|t| t.id);
                t.id.iter()
                    .position(|&x| Some(x) == id)
                    .filter(|&row| t.energized.get(row) == Some(&true))
                    .and_then(|row| t.loading.get(row).copied().flatten())
                    .unwrap_or(f64::NAN)
            })
            .collect()
    }
}

/// The error of taps that do not come to rest, naming the regulators of the last movements.
fn hunting(movements: &[TapMovement]) -> Error {
    let mut regulators: Vec<Id> = movements.iter().rev().take(100).map(|m| m.regulator).collect();
    regulators.sort_unstable();
    regulators.dedup();
    Error::Regulation {
        regulators,
        message: format!(
            "the taps still move after {MOVEMENTS} movements in one step: the band may be narrower than one \
             position"
        ),
    }
}

//! Simulation over time: tap changer delays, batteries and transformer temperatures.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Control, Load, PowerSpec, Storage, Thermal};
use gridflow::units::{Vars, VoltAmperes, Volts, Watts};
use gridflow::{
    Batch, BranchProfile, Cooling, Error, Grid, Model, Options, Profile, Regulator, Simulation,
    SourceProfile, Step, TapMovement, Taps, Terminal,
};

fn oracle(name: &str) -> String {
    std::fs::read_to_string(format!("tests/data/oracle/{name}.json")).unwrap()
}

fn json(name: &str) -> serde_json::Value {
    serde_json::from_str(&oracle(name)).unwrap()
}

#[test]
fn taps_move_when_opendss_moves_them() {
    let grid = Grid::from_json(&oracle("simulation_taps.gridflow")).unwrap();
    let answer = json("simulation_taps.dss");
    let steps: Vec<[f64; 3]> = serde_json::from_value(answer["steps"].clone()).unwrap();
    let expected: Vec<(f64, i64, i32, i32)> = serde_json::from_value(answer["movements"].clone()).unwrap();
    let tan = |pf: f64| (1.0 - pf * pf).sqrt() / pf;
    let mut sim = grid.simulation(&Options::default()).unwrap();
    let mut found = Vec::new();
    for (k, &[start, mv, lv]) in steps.iter().enumerate() {
        let end = steps.get(k + 1).map_or(86_400.0, |s| s[0]);
        let (mv, lv) = (mv * 1e3, lv * 1e3);
        let batch = Batch::new(1)
            .load(Profile::new(40).p_w(vec![mv]).q_var(vec![mv * tan(0.95)]))
            .load(Profile::new(41).p_w(vec![lv]).q_var(vec![lv * tan(0.97)]));
        let step = sim.step(end - start, &batch).unwrap();
        common::check(&grid, &step.solution);
        assert!((step.time_s - end).abs() < 1e-6);
        found.extend(step.movements.iter().map(|m| (m.time_s.round(), m.regulator, m.from, m.to)));
    }
    assert!(expected.len() > 20);
    // Once the voltage crosses to the other side of the band while a movement is pending:
    // OpenDSS makes the pending movement in the new direction, gridflow starts the first delay
    // (60 s) when the voltage crosses, at 37 375 s.
    let crossing = expected.iter().position(|m| m.2 == -2 && m.3 == -1 && m.0 > 37_000.0).unwrap();
    let mut expected = expected;
    expected[crossing].0 = 37_375.0 + 60.0;
    assert_eq!(found, expected);
}

#[test]
fn a_battery_charges_as_in_opendss() {
    let mut sim = Grid::from_json(&oracle("simulation_battery.gridflow"))
        .unwrap()
        .simulation(&Options::default())
        .unwrap();
    let answer = json("simulation_battery.dss");
    let powers: Vec<f64> = serde_json::from_value(answer["power_w"].clone()).unwrap();
    let expected: Vec<f64> = serde_json::from_value(answer["soc"].clone()).unwrap();
    assert_eq!(powers.len(), expected.len());
    for (&p, &soc) in powers.iter().zip(&expected) {
        let step = sim.step(900.0, &battery_power(50, p)).unwrap();
        assert_eq!((step.batteries.requested_w[0], step.batteries.id[0]), (p, 50));
        assert!((step.batteries.power_w[0] - p).abs() < 1e-6);
        assert!((step.batteries.soc[0] - soc).abs() < 1e-4, "{} and {soc}", step.batteries.soc[0]);
        assert_eq!(sim.soc(50), Some(step.batteries.soc[0]));
    }
    assert_eq!(sim.soc(1), None);
}

fn battery_power(id: i64, p: f64) -> Batch {
    Batch::new(1).generator(Profile::new(id).p_w(vec![p]))
}

/// 20 kV / 0.4 kV: a regulated 400 kVA transformer with thermal data, a load (40) and a
/// battery (50) of 100 kWh.
fn substation(storage: Storage) -> Model {
    let mut model: Model = serde_json::from_str(
        r#"{"nodes": [{"id": 1, "u_rated_v": 20000}, {"id": 2, "u_rated_v": 400}],
        "sources": [{"id": 10, "node": 1}],
        "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "i0": 0.003, "p0_w": 600, "winding_from": "d", "winding_to": "yn", "clock": 5,
          "tap": {"side": "from", "pos": 0, "min": -4, "max": 4, "size_v": 300}, "thermal": {}}],
        "loads": [{"id": 40, "node": 2, "p_w": 100000}],
        "regulators": [{"id": 80, "transformer": 20, "u_set_v": 400, "u_band_v": 8}]}"#,
    )
    .unwrap();
    model.generators.push(Load::new(50, 2, Watts(0.0), Vars(0.0)).storing(storage));
    model
}

fn start(model: Model) -> Simulation {
    Grid::new(model).unwrap().simulation(&Options::default()).unwrap()
}

fn loads(values: &[(i64, f64)]) -> Batch {
    values.iter().fold(Batch::new(1), |b, &(id, p)| b.load(Profile::new(id).p_w(vec![p])))
}

/// The substation with other delays.
fn delayed(first: f64, next: f64) -> Model {
    let mut model = substation(Storage::new(100e3));
    model.regulators[0] = Regulator::new(80, 20, Volts(400.0), Volts(8.0)).delays(first, next);
    model
}

/// A load that pulls the voltage one position below the band.
const HEAVY: f64 = 380e3;

fn times(step: &Step) -> Vec<(f64, i32)> {
    step.movements.iter().map(|m| (m.time_s, m.to)).collect()
}

#[test]
fn the_first_delay_starts_anew_after_a_return_to_the_band() {
    let mut sim = start(delayed(60.0, 5.0));
    let source = |u: f64| Batch::new(1).source(SourceProfile::new(10).u_ref_pu(vec![u]));
    // 40 s low, 1 s in the band, then low: the movement comes 60 s after the second start.
    assert_eq!(times(&sim.step(40.0, &source(0.95)).unwrap()), []);
    assert_eq!(times(&sim.step(1.0, &source(1.0)).unwrap()), []);
    assert_eq!(times(&sim.step(59.0, &source(0.95)).unwrap()), []);
    let step = sim.step(1.0, &source(0.95)).unwrap();
    assert_eq!(step.movements, [TapMovement { time_s: 101.0, regulator: 80, from: 0, to: -1 }]);
    // The result is the grid after the movement.
    assert_eq!(step.solution.regulators().tap, [-1]);
    // From low to high without a solve in the band: a new first delay.
    assert_eq!(times(&sim.step(4.0, &source(0.95)).unwrap()), []);
    let up = sim.step(120.0, &source(1.06)).unwrap();
    assert_eq!(times(&up)[0], (165.0, 0));
}

#[test]
fn taps_stop_in_the_band_at_their_limit_and_when_held() {
    let source = |u: f64| Batch::new(1).source(SourceProfile::new(10).u_ref_pu(vec![u]));
    let mut sim = start(delayed(15.0, 2.0));
    let step = sim.step(900.0, &source(0.97)).unwrap();
    assert_eq!(times(&step), [(15.0, -1), (17.0, -2)]);
    assert_eq!(step.solution.regulators().state[0].as_str(), "in_band");
    let step = sim.step(900.0, &source(0.85)).unwrap();
    assert_eq!(times(&step), [(915.0, -3), (917.0, -4)]);
    assert_eq!(step.solution.regulators().state[0].as_str(), "at_limit");

    let grid = Grid::new(delayed(15.0, 2.0)).unwrap();
    let mut held = grid.simulation(&Options { taps: Taps::Hold, ..Options::default() }).unwrap();
    let step = held.step(900.0, &source(0.97)).unwrap();
    assert_eq!(times(&step), []);
    assert_eq!(step.solution.regulators().state[0].as_str(), "outside");
    for taps in [Taps::Lowest, Taps::Highest] {
        let refused = grid.simulation(&Options { taps, ..Options::default() }).unwrap_err();
        assert_eq!(refused.kind(), "unsupported");
        assert!(refused.to_string().contains(taps.as_str()));
    }
}

#[test]
fn a_band_narrower_than_a_position_ends_in_an_error_that_names_the_regulator() {
    let mut model = delayed(1.0, 1.0);
    model.regulators[0].u_band = Volts(0.5);
    model.regulators[0].u_set = Volts(402.5);
    let mut sim = start(model);
    // Shorter steps show the hunting; a step of a day gives up.
    assert!(times(&sim.step(60.0, &Batch::new(1)).unwrap()).len() > 10);
    let mut other = sim.clone();
    let Error::Regulation { regulators, .. } = sim.step(86_400.0, &Batch::new(1)).unwrap_err() else {
        panic!("not a regulation error")
    };
    assert_eq!(regulators, [80]);
    // Ten thousand movements later the simulation is where it was.
    assert_eq!(sim.step(60.0, &Batch::new(1)).unwrap(), other.step(60.0, &Batch::new(1)).unwrap());
}

#[test]
fn one_long_step_equals_many_short_ones() {
    let inputs = loads(&[(40, HEAVY)])
        .generator(Profile::new(50).p_w(vec![15e3]))
        .source(SourceProfile::new(10).u_ref_pu(vec![0.97]));
    let warm = loads(&[(40, 60e3)]);
    let (mut long, mut short) = (start(delayed(47.0, 9.0)), start(delayed(47.0, 9.0)));
    for sim in [&mut long, &mut short] {
        sim.set_ambient(8.0);
        sim.step(3600.0, &warm).unwrap();
    }
    let a = long.step(900.0, &inputs).unwrap();
    let mut movements = Vec::new();
    let (mut hottest, mut b) = (f64::NEG_INFINITY, None);
    for _ in 0..900 {
        let step = short.step(1.0, &inputs).unwrap();
        movements.extend(step.movements.iter().copied());
        hottest = hottest.max(step.temperatures.hot_spot_max_c[0]);
        b = Some(step);
    }
    let b = b.unwrap();
    assert!(a.movements.len() > 1);
    assert_eq!(a.movements.len(), movements.len());
    for (x, y) in a.movements.iter().zip(&movements) {
        assert!((x.time_s - y.time_s).abs() < 1e-5);
        assert_eq!((x.regulator, x.from, x.to), (y.regulator, y.from, y.to));
    }
    assert_eq!(a.solution.nodes(), b.solution.nodes());
    assert!((a.batteries.soc[0] - b.batteries.soc[0]).abs() < 1e-9);
    let (x, y) = (&a.temperatures, &b.temperatures);
    assert!((x.top_oil_c[0] - y.top_oil_c[0]).abs() < 1e-6);
    assert!((x.hot_spot_c[0] - y.hot_spot_c[0]).abs() < 1e-6);
    assert!((x.hot_spot_max_c[0] - hottest).abs() < 1e-6);
    assert!((x.loss_of_life_h[0] / y.loss_of_life_h[0] - 1.0).abs() < 1e-6);
}

#[test]
fn a_failed_step_changes_nothing() {
    let mut sim = start(delayed(15.0, 2.0));
    let mut other = sim.clone();
    for s in [&mut sim, &mut other] {
        s.step(10.0, &loads(&[(40, HEAVY)])).unwrap();
    }
    // Far beyond what the transformer can carry: no solution.
    let err = sim.step(900.0, &loads(&[(40, 50e6)])).unwrap_err();
    assert_eq!(err.kind(), "not_converged");
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 32.0 * 86_400.0] {
        assert_eq!(sim.step(bad, &Batch::new(1)).unwrap_err().kind(), "invalid");
    }
    for count in [0, 2] {
        assert_eq!(sim.step(1.0, &Batch::new(count)).unwrap_err().kind(), "invalid");
    }
    assert_eq!(sim.step(1.0, &loads(&[(99, 1.0)])).unwrap_err().kind(), "invalid");
    sim.set_ambient(f64::NAN);
    assert_eq!(sim.step(1.0, &Batch::new(1)).unwrap_err().kind(), "invalid");
    sim.set_ambient(20.0);
    assert_eq!(sim.time_s(), 10.0);
    let next = loads(&[(40, HEAVY)]).generator(Profile::new(50).p_w(vec![10e3]));
    assert_eq!(sim.step(300.0, &next).unwrap(), other.step(300.0, &next).unwrap());
}

#[test]
fn copies_go_their_own_way() {
    let mut sim = start(substation(Storage::new(100e3)));
    let mut trial = sim.clone();
    trial.step(3600.0, &battery_power(50, 40e3)).unwrap();
    assert!(trial.soc(50).unwrap() < 0.1);
    assert_eq!((sim.soc(50), sim.time_s()), (Some(0.5), 0.0));
    let idle = sim.step(3600.0, &Batch::new(1)).unwrap();
    assert_eq!(idle.batteries.soc, [0.5]);
}

#[test]
fn a_battery_delivers_what_its_energy_and_limits_allow() {
    let storage = Storage { soc_min: 0.1, soc_max: 0.9, ..Storage::new(100e3) };
    let mut sim = start(substation(storage.soc(0.2).limits(30e3, 50e3)));
    // 10 kWh above the minimum: 9.5 kWh at the connection, 38 kW over a quarter hour.
    let step = sim.step(900.0, &battery_power(50, 45e3)).unwrap();
    let b = &step.batteries;
    assert_eq!(b.requested_w, [45e3]);
    assert!((b.power_w[0] - 38e3).abs() < 1e-6, "{}", b.power_w[0]);
    assert!((b.soc[0] - 0.1).abs() < 1e-12);
    // The grid sees the delivered power.
    let a = step.solution.appliances();
    let row = a.id.iter().position(|&i| i == 50).unwrap();
    assert!((a.p[row] - 38e3).abs() < 1e-6);
    // Empty: nothing to discharge.
    let step = sim.step(900.0, &battery_power(50, 45e3)).unwrap();
    assert!(step.batteries.power_w[0].abs() < 1e-9);
    // Charging: the power limit, then the rest of the range.
    let step = sim.step(3600.0, &battery_power(50, -60e3)).unwrap();
    assert!((step.batteries.power_w[0] + 30e3).abs() < 1e-6);
    assert!((step.batteries.soc[0] - (0.1 + 0.95 * 0.3)).abs() < 1e-12);
    let step = sim.step(7200.0, &battery_power(50, -60e3)).unwrap();
    assert!((step.batteries.soc[0] - 0.9).abs() < 1e-12);
    assert!((step.batteries.power_w[0] + (0.9 - 0.385) * 100e3 / 0.95 / 2.0).abs() < 1e-6);
    // Switched off, or asked for nothing: nothing changes.
    let off = Batch::new(1).generator(Profile::new(50).p_w(vec![20e3]).status(vec![false]));
    let step = sim.step(900.0, &off).unwrap();
    assert_eq!((step.batteries.requested_w[0], step.batteries.power_w[0]), (0.0, 0.0));
    assert!((step.batteries.soc[0] - 0.9).abs() < 1e-12);
}

#[test]
fn a_cut_keeps_the_share_of_every_phase() {
    let mut model = substation(Storage::new(1e3));
    model.generators[0].p = PowerSpec::PerPhase(vec![3e3, 0.0, 1e3]);
    model.generators.push(Load {
        phases: Some(vec![Terminal::B]),
        ..Load::new(51, 2, Watts(2e3), Vars(0.0)).storing(Storage::new(10e3))
    });
    // The grid's own powers are asked for: 4 kW for an hour from 500 Wh.
    let step = start(model).step(3600.0, &Batch::new(1)).unwrap();
    let c = step.solution.connections();
    let p: Vec<f64> = (0..c.len()).filter(|&r| c.id[r] == 50).map(|r| c.p[r]).collect();
    for (p, share) in p.iter().zip([0.75, 0.0, 0.25]) {
        assert!((p - 475.0 * share).abs() < 1e-6, "{p}");
    }
    assert_eq!(step.batteries.requested_w, [4e3, 2e3]);
    assert!(step.batteries.soc[0].abs() < 1e-12);
    assert!((step.batteries.soc[1] - (0.5 - 2e3 / 0.95 / 10e3)).abs() < 1e-12);
}

#[test]
fn the_state_of_charge_follows_a_power_that_the_voltage_reduces() {
    let mut model = substation(Storage::new(100e3));
    model.regulators.clear();
    model.generators[0].sn = Some(VoltAmperes(50e3));
    model.generators[0].control = Some(Control::PU { start_pu: 1.0, end_pu: 1.1 });
    model.sources[0].u_ref_pu = 1.05;
    let mut sim = start(model);
    let step = sim.step(3600.0, &battery_power(50, 30e3)).unwrap();
    let p = step.batteries.power_w[0];
    assert!(p > 10e3 && p < 20e3, "{p}");
    assert!((step.batteries.soc[0] - (0.5 - p / 0.95 / 100e3)).abs() < 1e-12);
    // Charging lowers the voltage: P(U) leaves it alone.
    let step = sim.step(3600.0, &battery_power(50, -30e3)).unwrap();
    assert!((step.batteries.power_w[0] + 30e3).abs() < 1e-6);
}

#[test]
fn switching_between_steps_takes_the_supply_away_and_gives_it_back() {
    let mut sim = start(substation(Storage::new(100e3)));
    let warm = sim.step(3600.0, &loads(&[(40, 300e3)])).unwrap();
    let open = Batch::new(1)
        .branch(BranchProfile::new(20).status(vec![false]))
        .generator(Profile::new(50).p_w(vec![20e3]));
    let off = sim.step(86_400.0, &open).unwrap();
    assert!(!off.solution.nodes().energized.iter().skip(3).any(|&e| e));
    // No voltage, no power; the transformer cools down to the outside temperature.
    assert_eq!(off.batteries.power_w, [0.0]);
    assert_eq!(off.batteries.soc, [0.5]);
    let t = &off.temperatures;
    assert!(t.loading[0].is_nan());
    assert!(warm.temperatures.hot_spot_c[0] > 50.0);
    assert!((t.hot_spot_c[0] - 20.0).abs() < 0.05, "{}", t.hot_spot_c[0]);
    assert!((t.hot_spot_max_c[0] - warm.temperatures.hot_spot_c[0]).abs() < 1e-9);
    let back = sim.step(900.0, &Batch::new(1)).unwrap();
    assert!(back.solution.nodes().energized.iter().all(|&e| e));
}

#[test]
fn a_step_solves_the_grid_as_solve_does() {
    let model = substation(Storage::new(100e3));
    let mut plain = model.clone();
    plain.regulators.clear();
    plain.generators[0].storage = None;
    plain.transformers[0].thermal = None;
    let mut unregulated = model.clone();
    unregulated.regulators.clear();
    // Delays, storage and thermal data change no power flow.
    let a = Grid::new(plain).unwrap().solve(&Options::default()).unwrap();
    let grid = Grid::new(unregulated).unwrap();
    assert_eq!(a, grid.solve(&Options::default()).unwrap());
    let step = grid.simulation(&Options::default()).unwrap().step(60.0, &Batch::new(1)).unwrap();
    assert_eq!(a, step.solution);
    // The grid and its state survive a round trip through JSON.
    assert_eq!(Grid::from_json(&Grid::new(model.clone()).unwrap().to_json()).unwrap().model(), &model);
}

#[test]
fn a_longer_batch_is_stepped_scenario_by_scenario() {
    let day = Batch::new(3).load(Profile::new(40).p_w(vec![50e3, 100e3, 150e3]));
    let mut sim = start(substation(Storage::new(100e3)));
    for (k, p) in [50e3, 100e3, 150e3].into_iter().enumerate() {
        let step = sim.step(900.0, &day.scenario(k)).unwrap();
        let a = step.solution.appliances();
        let row = a.id.iter().position(|&i| i == 40).unwrap();
        assert!((a.p[row] - p).abs() < 1e-6);
    }
    assert_eq!(day.scenario(3).len(), 0);

    // One value for three scenarios does not become the value of each.
    let short = Batch::new(3).load(Profile::new(40).p_w(vec![50e3]));
    let Err(Error::Invalid(problems)) = sim.step(900.0, &short.scenario(0)) else { panic!("accepted") };
    assert_eq!(problems[0].rule, "wrong_length");
}

/// The example of IEC 60076-7:2005, C.5: rated rises 45 K and 35 K, R = 8, ONAF constants.
fn example() -> Thermal {
    Thermal {
        loss_ratio: Some(8.0),
        top_oil_rise_k: Some(45.0),
        hot_spot_rise_k: Some(35.0),
        upgraded_paper: true,
        ..Thermal::new(Cooling::Onaf)
    }
}

/// Table C.1: outside temperature (°C) and load factor every three minutes.
const AMBIENT: [f64; 41] = [
    30.3, 29.9, 29.8, 29.5, 29.6, 29.5, 29.5, 28.9, 29.0, 28.6, 28.0, 28.7, 27.8, 28.1, 27.9, 27.1, 26.9,
    26.7, 27.2, 26.7, 26.9, 26.5, 26.2, 26.3, 25.4, 25.6, 25.3, 24.8, 24.5, 24.3, 24.1, 24.3, 24.1, 23.4,
    23.6, 23.8, 23.1, 23.3, 23.1, 22.3, 22.2,
];
const FACTOR: [f64; 41] = [
    0.81, 0.87, 0.88, 0.86, 0.90, 0.92, 0.95, 0.96, 0.97, 1.0, 1.7, 1.7, 1.73, 1.72, 1.69, 1.68, 1.71, 1.69,
    1.67, 1.68, 1.63, 1.59, 1.53, 1.49, 1.41, 1.38, 1.32, 1.28, 1.21, 1.19, 0.87, 0.88, 0.87, 0.86, 0.85,
    0.87, 0.83, 0.86, 0.85, 0.82, 0.86,
];
/// Table C.2: hot-spot temperature (°C); the loss of life at the end is 8851 min.
const HOT_SPOT: [f64; 41] = [
    90.5, 91.6, 92.7, 93.2, 94.3, 95.6, 97.2, 98.6, 100.0, 101.6, 118.6, 132.1, 143.5, 152.4, 158.8, 163.6,
    168.2, 171.5, 173.6, 175.7, 176.1, 175.6, 173.8, 171.5, 167.8, 164.3, 160.1, 156.0, 151.1, 146.8, 136.9,
    129.1, 122.8, 117.5, 113.1, 110.0, 106.6, 104.5, 102.6, 100.4, 99.3,
];

/// The standard's difference equations (C.6 to C.14) with `parts` steps per three minutes:
/// hot-spot temperatures and the loss of life (min).
fn difference_equations(parts: u32) -> (Vec<f64>, f64) {
    let (x, y, r, k11, k21, k22, oil, winding) = (0.8, 1.3, 8.0, 0.5, 2.0, 2.0, 150.0, 7.0);
    let top = |k: f64| ((1.0 + k * k * r) / (1.0 + r)).powf(x) * 45.0;
    let gradient = |k: f64| k.powf(y) * 35.0;
    let dt = 3.0 / f64::from(parts);
    let mut o = top(FACTOR[0]) + AMBIENT[0];
    let mut h1 = k21 * gradient(FACTOR[0]);
    let mut h2 = (k21 - 1.0) * gradient(FACTOR[0]);
    let (mut out, mut lost) = (vec![o + h1 - h2], 0.0);
    for (&k, &a) in FACTOR.iter().zip(&AMBIENT).skip(1) {
        for _ in 0..parts {
            o += dt / (k11 * oil) * (top(k) - (o - a));
            h1 += dt / (k22 * winding) * (k21 * gradient(k) - h1);
            h2 += dt / (oil / k22) * ((k21 - 1.0) * gradient(k) - h2);
            lost += dt * (15_000.0 / 383.0 - 15_000.0 / (o + h1 - h2 + 273.0)).exp();
        }
        out.push(o + h1 - h2);
    }
    (out, lost)
}

#[test]
fn temperatures_follow_the_standards_equations() {
    // With its steps of three minutes the scheme gives the standard's table.
    let (coarse, lost) = difference_equations(1);
    for (a, b) in coarse.iter().zip(&HOT_SPOT) {
        assert!((a - b).abs() < 0.06, "{a} and {b}");
    }
    assert!((lost - 8851.0).abs() < 1.0);
    // With ever finer steps it approaches gridflow's exact solution.
    let t = example().temperatures(&FACTOR, &AMBIENT, 180.0).unwrap();
    let (fine, lost) = difference_equations(4000);
    for (a, b) in t.hot_spot_c.iter().zip(&fine) {
        assert!((a - b).abs() < 0.01, "{a} and {b}");
    }
    // The first row of the series is the steady state; its life is three minutes' worth more.
    let first = t.ageing_rate[0] * 3.0;
    assert!(((t.loss_of_life_h[40] * 60.0 - first) / lost - 1.0).abs() < 1e-3);
}

#[test]
fn the_standards_overload_example_is_met() {
    // E: an OF transformer at 0.8, 30 min at 1.4, then 0.8 for the rest of the day, at 20 °C.
    let of = Thermal { loss_ratio: Some(6.0), ..Thermal::new(Cooling::Of) };
    let load: Vec<f64> = (0..1440).map(|k| if k < 30 { 1.4 } else { 0.8 }).collect();
    // The steady state before: one step at 0.8.
    let load: Vec<f64> = std::iter::once(0.8).chain(load).collect();
    let t = of.temperatures(&load, &vec![20.0; load.len()], 60.0).unwrap();
    assert!((t.top_oil_c[0] - 58.7).abs() < 0.06, "{}", t.top_oil_c[0]);
    assert!((t.hot_spot_c[0] - 75.2).abs() < 0.06, "{}", t.hot_spot_c[0]);
    assert!((t.top_oil_c[30] - 76.7).abs() < 0.06, "{}", t.top_oil_c[30]);
    assert!((t.hot_spot_c[30] - 114.2).abs() < 0.06, "{}", t.hot_spot_c[30]);
    assert!((t.hot_spot_c[1440] - 75.2).abs() < 0.06);
    assert!((t.loss_of_life_h[1440] / 24.0 - 0.14).abs() < 0.01, "{}", t.loss_of_life_h[1440] / 24.0);
}

#[test]
fn ageing_has_the_standards_rates() {
    // Table 2: hot-spot temperature, rate of plain and of thermally upgraded paper.
    let rows = [(80.0, 0.125, 0.036), (98.0, 1.0, 0.282), (110.0, 4.0, 1.0), (140.0, 128.0, 17.2)];
    for (hot_spot, plain, upgraded) in rows {
        for (upgraded_paper, rate) in [(false, plain), (true, upgraded)] {
            // At rated load the distribution transformer's hot spot is 78 K above the outside.
            let t = Thermal { loss_ratio: Some(5.0), upgraded_paper, ..Thermal::default() };
            let t = t.temperatures(&[1.0], &[hot_spot - 78.0], 3600.0).unwrap();
            assert!((t.hot_spot_c[0] - hot_spot).abs() < 1e-9);
            assert!((t.ageing_rate[0] / rate - 1.0).abs() < 0.02, "{hot_spot}: {}", t.ageing_rate[0]);
        }
    }
}

#[test]
fn a_series_gives_the_temperatures_of_the_simulation() {
    let mut model = substation(Storage::new(100e3));
    model.regulators.clear();
    let thermal = Thermal { loss_ratio: Some(4600.0 / 600.0), ..Thermal::default() };
    let mut sim = start(model);
    let (mut loading, mut hot, mut lost) = (Vec::new(), Vec::new(), 0.0);
    let ambient = [5.0, 2.0, -3.0, 0.0];
    for (&c, p) in ambient.iter().zip([100e3, 420e3, 480e3, 200e3]) {
        sim.set_ambient(c);
        let t = sim.step(3600.0, &loads(&[(40, p)])).unwrap().temperatures;
        loading.push(t.loading[0]);
        hot.push(t.hot_spot_c[0]);
        lost = t.loss_of_life_h[0];
    }
    let t = thermal.temperatures(&loading, &ambient, 3600.0).unwrap();
    for (a, b) in hot.iter().zip(&t.hot_spot_c) {
        assert!((a - b).abs() < 1e-9);
    }
    assert!((lost - t.loss_of_life_h[3]).abs() < 1e-9);
}

#[test]
fn the_most_loaded_phase_heats_the_transformer() {
    let mut model = substation(Storage::new(100e3));
    model.regulators.clear();
    let balanced = start(model.clone()).step(60.0, &loads(&[(40, 120e3)])).unwrap();
    model.loads[0].phases = Some(vec![Terminal::A]);
    let single = start(model).step(60.0, &loads(&[(40, 120e3)])).unwrap();
    let ratio = single.temperatures.loading[0] / balanced.temperatures.loading[0];
    assert!((2.8..3.3).contains(&ratio), "{ratio}");
    assert!(single.temperatures.hot_spot_c[0] > balanced.temperatures.hot_spot_c[0] + 20.0);
}

#[test]
fn a_series_out_of_range_is_refused_with_every_problem() {
    let err = Thermal { k22: Some(0.0), ..Thermal::default() }
        .temperatures(&[1.0, -0.1], &[f64::NAN], 0.0)
        .unwrap_err();
    let text = err.to_string();
    for part in ["loss", "k22 0", "2 load factors", "-0.1", "NaN", "0 s"] {
        assert!(text.contains(part), "{part} in {text}");
    }
}

#[test]
fn docs_simulation_example_runs() -> Result<(), Error> {
    let grid = Grid::from_json(include_str!("../examples/substation.json"))?;
    let mut lost = [0.0; 2];
    for (with, lost) in [true, false].into_iter().zip(&mut lost) {
        let mut sim = grid.simulation(&Options::default())?;
        sim.set_ambient(25.0);
        let mut battery_w = 0.0;
        for load_w in [120e3, 200e3, 300e3, 400e3, 420e3, 350e3, 220e3, 120e3] {
            let inputs = Batch::new(1)
                .load(Profile::new(40).p_w(vec![load_w]))
                .generator(Profile::new(50).p_w(vec![battery_w]));
            let step = sim.step(3600.0, &inputs)?;
            let loading = step.temperatures.loading[0];
            if with {
                battery_w = if loading > 0.8 {
                    80e3
                } else if loading < 0.4 {
                    -40e3
                } else {
                    0.0
                };
            }
            *lost = step.temperatures.loss_of_life_h[0];
        }
    }
    assert!((lost[0] - 0.36).abs() < 0.005 && (lost[1] - 0.73).abs() < 0.005, "{lost:?}");

    let transformer = Thermal { loss_ratio: Some(7.7), ..Thermal::new(Cooling::Distribution) };
    let day = transformer.temperatures(&[0.5, 1.2, 0.8], &[30.0; 3], 3600.0)?;
    assert!((day.hot_spot_max_c[1] - 97.5).abs() < 0.1);
    Ok(())
}

#[test]
fn battery_energy_uses_inverter_limited_charging_power() {
    let mut m = substation(Storage::new(100e3).soc(0.5));
    m.generators[0].sn = Some(VoltAmperes(5000.0));
    m.generators[0].control = Some(Control::Vde4105Qu { q_max_var: 2000.0, watt_priority: true });
    let step = start(m).step(3600.0, &battery_power(50, -8000.0)).unwrap();
    let b = &step.batteries;
    assert_eq!(b.requested_w, [-8000.0]);
    assert!((b.power_w[0] + 5000.0).abs() < 1e-6);
    assert!((b.energy_wh[0] - 54750.0).abs() < 1e-6);
}

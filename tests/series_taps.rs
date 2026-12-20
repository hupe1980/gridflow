//! Taps estimated once from a series of steps: recovery where single steps fall short,
//! steps at the estimated taps, unobservable taps, refused steps, a one-step series against
//! the snapshot, and an exhaustive search over positions as the independent check.
#![allow(clippy::disallowed_methods)]

use gridflow::{
    Batch, BatchSolution, Error, Estimation, Grid, MeasurementProfile, Options, Profile, SourceProfile,
    Symmetry, TapSelection, TapTable, Terminal,
};

/// An MV feeder from source node 1 with one 20/0.4 kV transformer per entry of `taps` (MV side
/// tap, ±2 steps of 2.5 %), two LV nodes behind each with a load at each. A smart meter reads
/// the voltage at the far LV node of each transformer (id `100_000 + k`); `anchor` adds a
/// voltage reading at the source node (id 9000); `parallel` puts a second transformer beside
/// the first, between the same nodes.
fn feeder(taps: &[i32], anchor: bool, parallel: bool) -> String {
    let mut nodes = vec![r#"{"id": 1, "u_rated_v": 20000}"#.to_string()];
    let (mut lines, mut transformers, mut loads, mut measurements) = (vec![], vec![], vec![], vec![]);
    let transformer = |id: u32, from: u32, to: u32, pos: i32| {
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
               "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5,
               "tap": {{"side": "from", "pos": {pos}, "min": -2, "max": 2, "size_v": 500}}}}"#
        )
    };
    for (k, &pos) in taps.iter().enumerate() {
        let k = k as u32;
        let (mv, lv1, lv2) = (10_000 + k, 20_000 + k, 30_000 + k);
        nodes.push(format!(r#"{{"id": {mv}, "u_rated_v": 20000}}"#));
        nodes.push(format!(r#"{{"id": {lv1}, "u_rated_v": 400}}"#));
        nodes.push(format!(r#"{{"id": {lv2}, "u_rated_v": 400}}"#));
        let from = if k == 0 { 1 } else { 9_999 + k };
        lines.push(format!(
            r#"{{"id": {}, "from": {from}, "to": {mv}, "sequence": {{"r1_ohm": 0.4, "x1_ohm": 0.35, "r0_ohm": 1.2, "x0_ohm": 1.0}}}}"#,
            40_000 + k
        ));
        lines.push(format!(
            r#"{{"id": {}, "from": {lv1}, "to": {lv2}, "sequence": {{"r1_ohm": 0.06, "x1_ohm": 0.025, "r0_ohm": 0.24, "x0_ohm": 0.1}}}}"#,
            50_000 + k
        ));
        transformers.push(transformer(60_000 + k, mv, lv1, pos));
        if parallel && k == 0 {
            transformers.push(transformer(61_000, mv, lv1, pos));
        }
        for (j, node) in [lv1, lv2].into_iter().enumerate() {
            let p = base_load(k, j as u32);
            loads.push(format!(
                r#"{{"id": {}, "node": {node}, "p_w": {p}, "q_var": {}}}"#,
                70_000 + 2 * k + j as u32,
                0.2 * p
            ));
        }
        measurements.push(format!(
            r#"{{"kind": "voltage", "id": {}, "node": {lv2}, "u_v": 230, "sigma_v": {METER_SIGMA}}}"#,
            100_000 + k
        ));
    }
    if anchor {
        measurements
            .push(r#"{"kind": "voltage", "id": 9000, "node": 1, "u_v": 11547, "sigma_v": 23}"#.into());
    }
    format!(
        r#"{{"nodes": [{}], "sources": [{{"id": 10, "node": 1}}], "lines": [{}], "transformers": [{}],
            "loads": [{}], "measurements": [{}]}}"#,
        nodes.join(","),
        lines.join(","),
        transformers.join(","),
        loads.join(","),
        measurements.join(",")
    )
}

/// The smart meters' noise (V).
const METER_SIGMA: f64 = 2.0;

/// The scheduled load at LV node `j` behind transformer `k`.
fn base_load(k: u32, j: u32) -> f64 {
    40_000.0 + 9_000.0 * f64::from((k * 7 + j * 3) % 5)
}

/// Standard normal numbers from a fixed seed (a linear congruential generator and the
/// Box–Muller transform).
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (a, b) = (self.uniform(), self.uniform());
        (-2.0 * a.ln()).sqrt() * (2.0 * core::f64::consts::PI * b).cos()
    }
}

fn options() -> Options {
    Options::default().symmetry(Symmetry::Symmetric)
}

/// A recorded series on the feeder at `truth`: per step a daily load shape scaling the
/// schedule, each load off it by 30 % at random, and an MV voltage between 0.98 and 1.04 pu.
/// Holds per load its schedule and per meter its noisy readings.
struct Series {
    loads: Vec<(i64, Vec<f64>)>,
    readings: Vec<(i64, Vec<f64>)>,
}

impl Series {
    fn new(truth: &[i32], steps: usize, seed: u64, anchor: bool) -> Series {
        let n = truth.len() as u32;
        let mut noise = Noise(seed);
        let tau = 2.0 * core::f64::consts::PI;
        let shape: Vec<f64> = (0..steps).map(|s| 0.6 + 0.4 * (tau * s as f64 / 96.0).sin().abs()).collect();
        let mut truth_batch = Batch::new(steps).source(
            SourceProfile::new(10)
                .u_ref_pu((0..steps).map(|s| 1.01 + 0.03 * (tau * s as f64 / 48.0).sin()).collect()),
        );
        let mut loads = Vec::new();
        for k in 0..n {
            for j in 0..2 {
                let id = i64::from(70_000 + 2 * k + j);
                let p0 = base_load(k, j);
                let actual: Vec<f64> =
                    shape.iter().map(|f| p0 * f * (1.0 + 0.3 * noise.normal()).max(0.1)).collect();
                let q = actual.iter().map(|p| 0.2 * p).collect();
                truth_batch = truth_batch.load(Profile::new(id).p_w(actual).q_var(q));
                loads.push((id, shape.iter().map(|f| p0 * f).collect()));
            }
        }
        let flow = Grid::from_json(&feeder(truth, false, false))
            .unwrap()
            .solve_batch(truth_batch, &options())
            .unwrap();
        let u = |s: usize, node: i64| flow.solution(s).unwrap().voltage(node, Terminal::A).unwrap().norm();
        let mut readings = Vec::new();
        for k in 0..n {
            let node = i64::from(30_000 + k);
            readings.push((
                i64::from(100_000 + k),
                (0..steps).map(|s| u(s, node) + METER_SIGMA * noise.normal()).collect(),
            ));
        }
        if anchor {
            readings.push((9000, (0..steps).map(|s| u(s, 1) * (1.0 + 0.002 * noise.normal())).collect()));
        }
        Series { loads, readings }
    }

    /// The estimate's batch of `steps`: the schedules and the readings.
    fn batch(&self, steps: &[usize]) -> Batch {
        let pick = |v: &[f64]| steps.iter().map(|&s| v[s]).collect::<Vec<f64>>();
        let mut batch = Batch::new(steps.len());
        for (id, p) in &self.loads {
            let p = pick(p);
            let q = p.iter().map(|p| 0.2 * p).collect();
            batch = batch.load(Profile::new(*id).p_w(p).q_var(q));
        }
        for (id, u) in &self.readings {
            batch = batch.measurement(MeasurementProfile::new(*id, pick(u)));
        }
        batch
    }

    fn all(&self) -> Batch {
        self.batch(&(0..self.loads[0].1.len()).collect::<Vec<_>>())
    }
}

fn all_taps() -> Estimation {
    Estimation::default().taps(TapSelection::All)
}

fn truth(n: usize) -> Vec<i32> {
    (0..n).map(|k| [2, -1, 1, -2, 0][k % 5]).collect()
}

fn correct(result: &BatchSolution, truth: &[i32]) -> usize {
    result.estimated_taps().position.iter().zip(truth).filter(|(a, b)| a == b).count()
}

#[test]
fn a_series_recovers_every_tap_where_single_steps_do_not() {
    let truth = truth(30);
    let grid = Grid::from_json(&feeder(&[0; 30], true, false)).unwrap();
    let (mut series_right, mut single_right, mut singles) = (0, 0, 0);
    for seed in [1, 2] {
        let data = Series::new(&truth, 96, seed, true);
        let result = grid.estimate_batch_with(data.all(), &all_taps(), &options()).unwrap();
        assert_eq!(result.failed(), 0);
        series_right += correct(&result, &truth);
        // Taps at ±2 that the series pushes past their range are held there and flagged.
        let taps = result.estimated_taps();
        for (&x, &flag) in taps.estimated.iter().zip(&taps.at_limit) {
            assert!(x.abs() <= 2.0);
            assert_eq!(flag, (x.abs() - 2.0).abs() < f64::EPSILON, "{x}");
        }
        assert!(taps.at_limit.iter().any(|&f| f));
        // Single steps of the same series, each on its own.
        for step in [0, 24, 48, 72] {
            let one = grid.estimate_batch_with(data.batch(&[step]), &all_taps(), &options()).unwrap();
            single_right += correct(&one, &truth);
            singles += truth.len();
            for (series_sigma, step_sigma) in
                result.estimated_taps().sigma.iter().zip(&one.estimated_taps().sigma)
            {
                assert!(series_sigma < step_sigma, "{series_sigma} vs {step_sigma}");
            }
        }
    }
    assert_eq!(series_right, 2 * truth.len());
    assert!((single_right as f64) < 0.9 * singles as f64, "single steps: {single_right} of {singles}");
}

#[test]
fn every_step_is_the_batch_estimate_at_the_estimated_taps() {
    let truth = truth(5);
    let grid = Grid::from_json(&feeder(&[0; 5], true, false)).unwrap();
    let batch = Series::new(&truth, 12, 3, true).all();
    let result = grid.estimate_batch_with(batch.clone(), &all_taps(), &options()).unwrap();
    let taps = result.estimated_taps();
    let set = Grid::from_json(&feeder(&taps.position, true, false)).unwrap();
    let again = set.estimate_batch(batch, &options()).unwrap();
    for step in 0..12 {
        let (a, b) = (result.objective(step).unwrap(), again.objective(step).unwrap());
        assert!((a - b).abs() < 1e-9 * b.max(1.0), "step {step}: {a} vs {b}");
    }
}

#[test]
fn a_tap_without_an_anchor_is_unobservable_however_long_the_series() {
    let grid = Grid::from_json(&feeder(&[0], false, false)).unwrap();
    for steps in [1, 96] {
        let result = grid
            .estimate_batch_with(Series::new(&[2], steps, 4, false).all(), &all_taps(), &options())
            .unwrap();
        let taps = result.estimated_taps();
        assert!(!taps.observable[0], "{steps} steps: {taps:?}");
        assert_eq!(taps.position[0], 0);
    }
}

#[test]
fn parallel_transformers_are_each_unobservable() {
    let grid = Grid::from_json(&feeder(&[0, 0], true, true)).unwrap();
    let batch = Series::new(&[0, 0], 24, 5, true).all();
    let result = grid
        .estimate_batch_with(
            batch,
            &Estimation::default().taps(TapSelection::Only(vec![60_000, 61_000])),
            &options(),
        )
        .unwrap();
    let taps = result.estimated_taps();
    assert_eq!(taps.id, [60_000, 61_000]);
    assert_eq!(taps.observable, [false, false], "{taps:?}");
}

#[test]
fn failing_steps_refuse_the_estimate_by_name() {
    let grid = Grid::from_json(&feeder(&[0; 3], true, false)).unwrap();
    let mut batch = Batch::new(6);
    // Step 3 reads no voltage at all.
    for id in [9000, 100_000, 100_001, 100_002] {
        let mut values = vec![if id == 9000 { 11547.0 } else { 230.0 }; 6];
        values[3] = f64::NAN;
        batch = batch.measurement(MeasurementProfile::new(id, values));
    }
    let Err(Error::Invalid(problems)) = grid.estimate_batch_with(batch, &all_taps(), &options()) else {
        panic!("estimated from a subset")
    };
    assert_eq!(problems.len(), 1);
    assert_eq!((problems[0].id, problems[0].rule), (Some(3), "not_observable"));
}

#[test]
fn a_one_step_series_is_the_snapshot_estimate() {
    let truth = truth(5);
    let data = Series::new(&truth, 1, 6, true);
    let grid = Grid::from_json(&feeder(&[0; 5], true, false)).unwrap();
    let result = grid.estimate_batch_with(data.all(), &all_taps(), &options()).unwrap();
    // The snapshot of the same step: its readings and schedules in the grid.
    let mut doc: serde_json::Value = serde_json::from_str(&feeder(&[0; 5], true, false)).unwrap();
    for m in doc["measurements"].as_array_mut().unwrap() {
        let id = m["id"].as_i64().unwrap();
        m["u_v"] = serde_json::json!(data.readings.iter().find(|r| r.0 == id).unwrap().1[0]);
    }
    for l in doc["loads"].as_array_mut().unwrap() {
        let p = data.loads.iter().find(|r| r.0 == l["id"].as_i64().unwrap()).unwrap().1[0];
        l["p_w"] = serde_json::json!(p);
        l["q_var"] = serde_json::json!(0.2 * p);
    }
    let snapshot = Grid::from_json(&doc.to_string()).unwrap().estimate_with(&all_taps(), &options()).unwrap();
    let (a, b) = (result.estimated_taps(), snapshot.taps());
    assert_eq!(a.position, b.position);
    for (x, y) in a.estimated.iter().zip(&b.estimated) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
    for (x, y) in a.sigma.iter().zip(&b.sigma) {
        assert!((x - y).abs() < 1e-5 * y, "{x} vs {y}");
    }
}

#[test]
fn the_series_minimises_the_objective_over_every_position() {
    // Exhaustive search over the 25 positions of two transformers: the sum over the steps
    // of each step's objective at those positions.
    let truth = [1, -2];
    let batch = Series::new(&truth, 8, 7, true).all();
    let grid = Grid::from_json(&feeder(&[0, 0], true, false)).unwrap();
    let result = grid.estimate_batch_with(batch.clone(), &all_taps(), &options()).unwrap();
    let mut best = (f64::INFINITY, [0, 0]);
    for a in -2..=2 {
        for b in -2..=2 {
            let at = Grid::from_json(&feeder(&[a, b], true, false)).unwrap();
            let steps = at.estimate_batch(batch.clone(), &options()).unwrap();
            let j: f64 = (0..8).map(|s| steps.objective(s).unwrap()).sum();
            if j < best.0 {
                best = (j, [a, b]);
            }
        }
    }
    assert_eq!(result.estimated_taps().position, best.1);
    assert_eq!(best.1, truth);
}

#[test]
fn held_out_meters_inform_no_tap_in_a_series() {
    let grid = Grid::from_json(&feeder(&[0; 2], true, false)).unwrap();
    let settings = all_taps().held_out(vec![100_001]);
    let result =
        grid.estimate_batch_with(Series::new(&[1, -1], 24, 8, true).all(), &settings, &options()).unwrap();
    let taps = result.estimated_taps();
    assert_eq!(taps.observable, [true, false], "{taps:?}");
    assert_eq!(taps.position, [1, 0]);
    assert_eq!(result.held_out(0).unwrap().count, 1);
}

#[test]
fn taps_in_chunks_are_refused() {
    let grid = Grid::from_json(&feeder(&[0], true, false)).unwrap();
    let Err(Error::Unsupported { what }) =
        grid.estimate_batch_chunks_with(Batch::new(4), &all_taps(), &options(), 2)
    else {
        panic!("taps estimated per chunk")
    };
    assert!(what.contains("estimate_batch_with"), "{what}");
}

#[test]
fn the_estimated_taps_stream_in_chunks() {
    let truth = truth(5);
    let grid = Grid::from_json(&feeder(&[0; 5], true, false)).unwrap();
    let batch = Series::new(&truth, 12, 3, true).all();
    let result = grid.estimate_batch_with(batch.clone(), &all_taps(), &options()).unwrap();
    let set = grid.at_taps(result.estimated_taps()).unwrap();
    let mut seen = 0;
    for (start, part) in set.estimate_batch_chunks(batch, &options(), 5).unwrap() {
        for j in 0..part.len() {
            let (a, b) = (part.objective(j).unwrap(), result.objective(start + j).unwrap());
            assert!((a - b).abs() < 1e-9 * b.max(1.0), "step {}: {a} vs {b}", start + j);
            seen += 1;
        }
    }
    assert_eq!(seen, 12);
}

#[test]
fn taps_of_another_grid_are_refused_by_name() {
    let grid = Grid::from_json(&feeder(&[0], true, false)).unwrap();
    let table = |id, position| TapTable { id: vec![id], position: vec![position], ..TapTable::default() };
    let rule = |t: &TapTable| match grid.at_taps(t) {
        Err(Error::Invalid(p)) => (p[0].id, p[0].rule),
        other => panic!("{other:?}"),
    };
    assert_eq!(rule(&table(424_242, 0)), (Some(424_242), "unknown_tap"));
    let id = grid.estimate_with(&all_taps(), &options()).unwrap().taps().id[0];
    assert_eq!(rule(&table(id, 3)), (Some(id), "tap_out_of_range"));
    assert!(grid.at_taps(&table(id, -2)).is_ok());
}

/// Release timing: `cargo test --release --test series_taps timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing: run in release"]
fn timing() {
    let truth = truth(30);
    let grid = Grid::from_json(&feeder(&[0; 30], true, false)).unwrap();
    let data = Series::new(&truth, 96, 1, true);
    let best = |f: &dyn Fn()| {
        (0..3)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let fixed = best(&|| {
        grid.estimate_batch(data.all(), &options()).unwrap();
    });
    let series = best(&|| {
        grid.estimate_batch_with(data.all(), &all_taps(), &options()).unwrap();
    });
    println!("96 steps: given taps {fixed:.3} s, series taps {series:.3} s ({:.2}×)", series / fixed);
    assert!(series <= 12.0 * fixed, "{series} vs {fixed}");
}

/// The taps' system is K×K whatever the length: 2,000 steps give one table of 5 taps, and
/// every step its estimate at those taps.
#[test]
fn a_long_series_gives_one_table_of_its_taps() {
    let truth = truth(5);
    let grid = Grid::from_json(&feeder(&[0; 5], true, false)).unwrap();
    let long = Series::new(&truth, 2000, 2, true);
    let result = grid.estimate_batch_with(long.all(), &all_taps(), &options()).unwrap();
    let taps = result.estimated_taps();
    assert_eq!(taps.len(), 5);
    assert_eq!(correct(&result, &truth), 5);
    assert_eq!(result.len(), 2000);
    assert!((0..2000).all(|k| result.objective(k).is_some()));
}

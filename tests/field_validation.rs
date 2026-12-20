//! Estimates on recorded data: missing readings in batches, held-out measurements and the
//! held-out voltage errors.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

use gridflow::{Batch, Error, Estimation, Grid, MeasurementProfile, Options, Quantity, Terminal, examples};

fn measured() -> Grid {
    Grid::from_json(examples::MEASURED).unwrap()
}

/// The measured example without the measurements of `ids`.
fn without(ids: &[i64]) -> Grid {
    let mut doc: serde_json::Value = serde_json::from_str(examples::MEASURED).unwrap();
    doc["measurements"].as_array_mut().unwrap().retain(|m| !ids.contains(&m["id"].as_i64().unwrap()));
    Grid::from_json(&doc.to_string()).unwrap()
}

/// The measured example with `extra` appended to its measurements.
fn with_measurement(extra: serde_json::Value) -> String {
    let mut doc: serde_json::Value = serde_json::from_str(examples::MEASURED).unwrap();
    doc["measurements"].as_array_mut().unwrap().push(extra);
    doc.to_string()
}

fn u(sol: &gridflow::Solution, node: i64) -> f64 {
    sol.voltage(node, Terminal::A).unwrap().norm()
}

#[test]
fn a_held_out_reading_does_not_enter_the_fit() {
    let options = Options::default();
    let held = measured().estimate_with(&Estimation::default().held_out(vec![51, 53]), &options).unwrap();
    let plain = without(&[51, 53]).estimate(&options).unwrap();
    for node in [1, 2, 3] {
        assert!((u(held.solution(), node) - u(plain.solution(), node)).abs() < 1e-6, "node {node}");
    }
    assert!((held.objective() - plain.objective()).abs() < 1e-9 * plain.objective().max(1.0));
    assert_eq!(held.degrees_of_freedom(), plain.degrees_of_freedom());
    let bad = held.bad_data(0.99);
    let clean = plain.bad_data(0.99);
    assert_eq!((bad.degrees_of_freedom, bad.detected), (clean.degrees_of_freedom, clean.detected));

    let table = held.measurements();
    let rows: Vec<usize> = (0..table.len()).filter(|&k| table.held_out[k]).collect();
    assert_eq!(rows.iter().map(|&k| table.id[k]).collect::<Vec<_>>(), [51, 53]);
    for &k in &rows {
        assert!((table.residual[k] - (table.measured[k] - table.estimated[k])).abs() < 1e-9);
        assert!(table.normalized[k].is_nan());
    }
    // The voltage summary covers 51 only: 53 is a current.
    let errors = held.held_out();
    let r51 = rows.iter().copied().find(|&k| table.quantity[k] == Quantity::U).unwrap();
    assert_eq!(errors.count, 1);
    assert!((errors.mean_abs_v - table.residual[r51].abs()).abs() < 1e-12);
    assert_eq!(errors.mean_abs_v, errors.rms_v);
    assert_eq!(errors.mean_abs_v, errors.max_abs_v);
}

#[test]
fn an_estimate_without_held_out_readings_reports_none() {
    let est = measured().estimate(&Options::default()).unwrap();
    assert!(est.measurements().held_out.iter().all(|&h| !h));
    let errors = est.held_out();
    assert_eq!(errors.count, 0);
    assert!(errors.mean_abs_v.is_nan());
}

#[test]
fn an_unknown_held_out_id_is_refused_by_name() {
    let settings = Estimation::default().held_out(vec![51, 999]);
    for result in [
        measured().estimate_with(&settings, &Options::default()).err(),
        measured().estimate_batch_with(Batch::new(2), &settings, &Options::default()).err(),
        measured().observability(&settings, &Options::default()).err(),
    ] {
        let Some(Error::Invalid(problems)) = result else { panic!("not refused: {result:?}") };
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].id, Some(999));
        assert_eq!(problems[0].rule, "unknown_measurement");
    }
}

#[test]
fn holding_out_every_voltage_leaves_the_level_unknown() {
    let settings = Estimation::default().held_out(vec![50, 51]);
    let Err(Error::NotObservable { message }) = measured().estimate_with(&settings, &Options::default())
    else {
        panic!("estimated without a voltage")
    };
    assert!(message.contains("held out or missing"), "{message}");
    assert_ne!(measured().observability(&settings, &Options::default()).unwrap().sources, Vec::<i64>::new());
}

#[test]
fn a_metered_load_held_out_falls_back_to_its_schedule() {
    let json = with_measurement(serde_json::json!(
        {"kind": "power", "id": 54, "element": 40, "p_w": 60000, "q_var": 12000, "sigma_w": 100}
    ));
    let grid = Grid::from_json(&json).unwrap();
    let options = Options::default();
    let held = grid.estimate_with(&Estimation::default().held_out(vec![54]), &options).unwrap();
    let plain = measured().estimate(&options).unwrap();
    for node in [1, 2, 3] {
        assert!((u(held.solution(), node) - u(plain.solution(), node)).abs() < 1e-6, "node {node}");
    }
    assert_eq!(held.degrees_of_freedom(), plain.degrees_of_freedom());
    // In the fit, the reading replaces the schedule: one row, no added redundancy.
    let fitted = grid.estimate(&options).unwrap();
    assert_eq!(fitted.degrees_of_freedom(), plain.degrees_of_freedom());
}

#[test]
fn exact_readings_are_reproduced_at_held_out_meters() {
    // Readings from the power flow itself: an estimate from half of them reproduces the other.
    let grid = measured();
    let flow = grid.solve(&Options::default()).unwrap();
    let mut doc: serde_json::Value = serde_json::from_str(examples::MEASURED).unwrap();
    doc["measurements"] = serde_json::json!([
        {"kind": "voltage", "id": 50, "node": 2, "u_v": u(&flow, 2), "sigma_v": 1},
        {"kind": "voltage", "id": 51, "node": 3, "u_v": u(&flow, 3), "sigma_v": 1},
    ]);
    let exact = Grid::from_json(&doc.to_string()).unwrap();
    let est = exact.estimate_with(&Estimation::default().held_out(vec![51]), &Options::default()).unwrap();
    let errors = est.held_out();
    assert_eq!(errors.count, 1);
    assert!(errors.max_abs_v < 0.01, "{errors:?}");
}

#[test]
fn a_missing_reading_drops_out_of_its_step_only() {
    let grid = measured();
    let options = Options::default();
    let batch = Batch::new(3).measurement(MeasurementProfile::new(51, vec![220.0, f64::NAN, 221.0]));
    let result = grid.estimate_batch(batch, &options).unwrap();
    assert_eq!(result.failed(), 0);
    let gap = without(&[51]).estimate(&options).unwrap();
    assert!((result.objective(1).unwrap() - gap.objective()).abs() < 1e-9 * gap.objective().max(1.0));
    let step = result.solution(1).unwrap();
    for node in [1, 2, 3] {
        assert!((u(&step, node) - u(gap.solution(), node)).abs() < 1e-6, "node {node}");
    }
    let first = grid.estimate(&options).unwrap();
    assert!((result.objective(0).unwrap() - first.objective()).abs() < 1e-9 * first.objective().max(1.0));

    // The step in full: one degree of freedom fewer, the reading reported missing.
    let full = result.estimate(1).unwrap();
    assert_eq!(full.degrees_of_freedom(), first.degrees_of_freedom() - 1);
    assert_eq!(full.degrees_of_freedom(), gap.degrees_of_freedom());
    assert!((full.objective() - result.objective(1).unwrap()).abs() < 1e-12);
    let table = full.measurements();
    let row = (0..table.len()).find(|&k| table.id[k] == 51).unwrap();
    assert!(table.measured[row].is_nan() && table.residual[row].is_nan() && !table.held_out[row]);
    assert_eq!(full.bad_data(0.99).degrees_of_freedom, gap.bad_data(0.99).degrees_of_freedom);
    // Step 2 reads 221 V where the grid reads 220 V: it equals the grid with 221 V.
    let read = Grid::from_json(&examples::MEASURED.replace(r#""u_v": 220.0"#, r#""u_v": 221.0"#)).unwrap();
    let snapshot = read.estimate(&options).unwrap();
    let step = result.estimate(2).unwrap();
    assert!((step.objective() - snapshot.objective()).abs() < 1e-9 * snapshot.objective().max(1.0));
    assert_eq!(step.degrees_of_freedom(), snapshot.degrees_of_freedom());
    assert_eq!(step.measurements().measured[row], 221.0);
}

#[test]
fn the_estimate_of_a_step_needs_an_estimate_batch() {
    let flow = measured().solve_batch(Batch::new(1), &Options::default()).unwrap();
    assert!(matches!(flow.estimate(0), Err(Error::Unsupported { .. })));
    let est = measured().estimate_batch(Batch::new(1), &Options::default()).unwrap();
    assert!(matches!(est.estimate(1), Err(Error::Unsupported { .. })));
}

#[test]
fn a_missing_reactive_power_drops_only_itself() {
    let grid = measured();
    let options = Options::default();
    let batch = Batch::new(1).measurement(MeasurementProfile::new(52, vec![94000.0]).q_var(vec![f64::NAN]));
    let result = grid.estimate_batch(batch, &options).unwrap();
    assert!(result.ok(0));
    let full = grid.estimate(&options).unwrap();
    let gone = without(&[52]).estimate(&options).unwrap();
    let j = result.objective(0).unwrap();
    assert!((j - full.objective()).abs() > 1e-9 && (j - gone.objective()).abs() > 1e-9, "{j}");
}

#[test]
fn a_step_without_any_voltage_fails_alone() {
    let batch = Batch::new(3)
        .measurement(MeasurementProfile::new(50, vec![230.5, f64::NAN, 230.5]))
        .measurement(MeasurementProfile::new(51, vec![220.0, f64::NAN, 220.0]));
    let result = measured().estimate_batch(batch, &Options::default()).unwrap();
    assert!(result.ok(0) && result.ok(2));
    assert!(matches!(result.error(1), Some(Error::NotObservable { .. })), "{:?}", result.error(1));
}

#[test]
fn a_batch_reports_held_out_errors_per_step() {
    let batch = Batch::new(2).measurement(MeasurementProfile::new(51, vec![220.0, f64::NAN]));
    let settings = Estimation::default().held_out(vec![51]);
    let result = measured().estimate_batch_with(batch, &settings, &Options::default()).unwrap();
    assert_eq!(result.held_out(0).unwrap().count, 1);
    // Missing in step 1: nothing to compare.
    assert_eq!(result.held_out(1).unwrap().count, 0);
    let single = measured().estimate_with(&settings, &Options::default()).unwrap();
    assert!((result.held_out(0).unwrap().mean_abs_v - single.held_out().mean_abs_v).abs() < 1e-6);
}

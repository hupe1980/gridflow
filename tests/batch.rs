//! Batches: Power Grid Model batch oracle, batch = single solves, bitwise determinism.

mod common;

use gridflow::model::PowerSpec;
use gridflow::{Batch, Grid, Method, Options, Profile, SourceProfile, Symmetry, Terminal};
use serde_json::Value;
use std::path::PathBuf;

fn read(name: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle").join(name))
        .unwrap()
}

#[test]
fn agrees_with_power_grid_model_batch() {
    for name in ["batch_lv", "batch_regulated"] {
        let grid = Grid::from_pgm_json(&read(&format!("{name}.input.json"))).unwrap();
        let batch = grid.batch_from_pgm_json(&read(&format!("{name}.update.json"))).unwrap();
        let answer: Value = serde_json::from_str(&read(&format!("{name}.batch.json"))).unwrap();
        let solution = grid.solve_batch(batch, &Options::default().symmetry(Symmetry::Symmetric)).unwrap();
        assert_eq!(solution.len(), 40);
        assert_eq!(solution.failed(), 0);
        let ids: Vec<i64> =
            answer["node"]["id"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let mut worst: f64 = 0.0;
        for k in 0..solution.len() {
            let sol = solution.solution(k).unwrap();
            common::check(&grid, &sol);
            for (j, &id) in ids.iter().enumerate() {
                let u = answer["node"]["u_pu"][k][j].as_f64().unwrap();
                worst = worst.max((sol.u_pu(id, Terminal::A).unwrap() - u).abs());
            }
        }
        assert!(worst < 1e-6, "{name}: largest deviation {worst:e} pu");
    }
}

/// Load scale of load `j` in scenario `k`, and its status.
fn scale(k: usize, j: usize) -> (f64, bool) {
    (0.3 + ((k * 7 + j * 13) % 17) as f64 / 10.0, (k + j) % 23 != 0)
}

fn source_pu(k: usize) -> f64 {
    0.98 + (k % 5) as f64 * 0.01
}

fn scenarios(grid: &Grid, count: usize) -> Batch {
    let mut batch = Batch::new(count);
    for (j, l) in grid.model().loads.iter().enumerate() {
        let (p, q) = (l.p.total(), l.q.total());
        batch = batch.load(
            Profile::new(l.id)
                .status((0..count).map(|k| scale(k, j).1).collect())
                .p_w((0..count).map(|k| p * scale(k, j).0).collect())
                .q_var((0..count).map(|k| q * scale(k, j).0).collect()),
        );
    }
    batch.source(SourceProfile::new(grid.model().sources[0].id).u_ref_pu((0..count).map(source_pu).collect()))
}

/// Every value of the flows as bits, so NaN (failed scenarios, unrated links) compares equal.
fn bits(f: &gridflow::BatchFlows) -> Vec<u64> {
    [&f.p_from, &f.q_from, &f.p_to, &f.q_to, &f.i_from, &f.i_to, &f.loading, &f.p, &f.q, &f.losses]
        .iter()
        .flat_map(|c| c.iter().map(|x| x.to_bits()))
        .collect()
}

#[test]
fn batch_equals_single_solves_and_is_bitwise_deterministic() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    let batch = scenarios(&grid, 70);
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        let options = Options { symmetry, threads: Some(1), ..Options::default() };
        let one = grid.solve_batch(batch.clone(), &options).unwrap();
        let four = grid.solve_batch(batch.clone(), &Options { threads: Some(4), ..options }).unwrap();
        assert_eq!(one.nodes(), four.nodes(), "bitwise identical for 1 and 4 threads");
        assert_eq!(bits(one.flows()), bits(four.flows()), "flows bitwise identical for 1 and 4 threads");
        for k in [0, 31, 32, 69] {
            let mut model = grid.model().clone();
            for (j, l) in model.loads.iter_mut().enumerate() {
                let (s, on) = scale(k, j);
                l.status = on;
                l.p = PowerSpec::Total(l.p.total() * s);
                l.q = PowerSpec::Total(l.q.total() * s);
            }
            model.sources[0].u_ref_pu = source_pu(k);
            let single = Grid::new(model).unwrap().solve(&options).unwrap();
            let from_batch = one.solution(k).unwrap();
            common::check(&grid, &from_batch);
            // The batch flows are this scenario's tables.
            let f = one.flows();
            let (b, a) = (from_batch.branches(), from_batch.appliances());
            assert_eq!(f.branch_id, b.id);
            assert_eq!(f.appliance_id, a.id);
            let rows = b.len();
            assert_eq!(&f.p_from[k * rows..(k + 1) * rows], &b.p_from[..]);
            assert_eq!(&f.p[k * a.len()..(k + 1) * a.len()], &a.p[..]);
            assert_eq!(f.losses[k], from_batch.losses());
            for (a, b) in single.nodes().voltage.iter().zip(&from_batch.nodes().voltage) {
                let base = 230.0;
                assert!((a - b).norm() / base < 1e-7, "scenario {k}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn a_failing_scenario_does_not_fail_the_batch() {
    let grid = Grid::from_pgm_json(&read("trafo_dyn5.input.json")).unwrap();
    let load = grid.model().loads[0].id;
    let batch =
        Batch::new(3).load(Profile::new(load).p_w([50e3, 5e7, 60e3].iter().flat_map(|&p| [p; 3]).collect()));
    let solution = grid.solve_batch(batch, &Options { method: Method::Auto, ..Options::default() }).unwrap();
    assert!(solution.ok(0) && solution.ok(2));
    assert!(!solution.ok(1));
    let error = solution.error(1).unwrap();
    assert_eq!(error.kind(), "not_converged");
    let f = solution.flows();
    let rows = f.branch_id.len();
    assert!(f.losses[1].is_nan() && f.losses[0].is_finite() && f.losses[2].is_finite());
    assert!(f.p_from[rows..2 * rows].iter().all(|x| x.is_nan()), "a failed scenario is NaN");
    let n = solution.nodes();
    let rows = n.rows();
    assert_eq!(n.voltage.len(), 3 * rows);
    assert!(n.voltage[rows..2 * rows].iter().all(|x| x.re.is_nan()) && n.voltage[0].re.is_finite());
    assert!(error.to_string().contains("newton"), "{error}");
}

#[test]
fn unknown_ids_in_a_batch_are_reported_together() {
    let grid = Grid::from_pgm_json(&read("trafo_dyn5.input.json")).unwrap();
    let load = grid.model().loads[0].id;
    let batch = Batch::new(2)
        .load(Profile::new(999))
        .load(Profile::new(load).p_w(vec![1.0; 5]))
        .source(SourceProfile::new(998).u_ref_pu(vec![1.0, 1.0]))
        .source(SourceProfile::new(grid.model().sources[0].id).u_ref_pu(vec![1.0, -1.0]));
    let error = grid.solve_batch(batch, &Options::default()).unwrap_err();
    let rules: Vec<_> = error.problems().iter().map(|p| p.rule).collect();
    assert_eq!(rules, ["unknown_element", "wrong_length", "unknown_element", "not_positive"], "{error}");
}

#[test]
fn nan_keeps_the_grids_value() {
    let grid = Grid::from_pgm_json(&read("trafo_dyn5.input.json")).unwrap();
    let load = grid.model().loads[0].id;
    let batch = Batch::new(2).load(Profile::new(load).p_w(vec![f64::NAN, 1.0]));
    let solution = grid.solve_batch(batch, &Options::default()).unwrap();
    let single = grid.solve(&Options::default()).unwrap();
    assert_eq!(solution.solution(0).unwrap().nodes().voltage, single.nodes().voltage);
    assert_ne!(solution.solution(1).unwrap().nodes().voltage, single.nodes().voltage);
}

/// The example of the batches guide.
#[test]
fn docs_batch_example_runs() -> Result<(), gridflow::Error> {
    let grid = Grid::from_json(include_str!("../examples/feeder.json"))?;
    let batch = Batch::new(3)
        .load(Profile::new(40).p_w(vec![60e3, 90e3, 120e3]).q_var(vec![10e3, 20e3, 30e3]))
        .source(SourceProfile::new(10).u_ref_pu(vec![1.0, 1.02, f64::NAN]));
    let result = grid.solve_batch(batch, &Options::default())?;
    let u: Vec<f64> =
        (0..result.len()).map(|k| result.solution(k).unwrap().u_pu(3, Terminal::A).unwrap()).collect();
    assert!(u[0] > u[2] && u[1] > u[2], "{u:?}");
    let nodes = result.nodes();
    assert_eq!((nodes.rows(), nodes.voltage.len()), (3, 3 * 3));
    assert!(nodes.u_pu()[2] > 0.9);
    Ok(())
}

#[test]
fn an_all_failed_batch_keeps_its_row_keys() {
    let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
    let batch = Batch::new(2).load(Profile::new(40).p_w(vec![5e8, 5e8]));
    let result = grid.solve_batch(batch, &Options::default()).unwrap();
    assert_eq!(result.failed(), 2);
    let nodes = result.nodes();
    assert_eq!(nodes.rows(), 3);
    assert!(nodes.voltage.iter().all(|v| v.re.is_nan()));
    let flows = result.flows();
    assert!(!flows.branch_id.is_empty() && flows.p_from.iter().all(|x| x.is_nan()));
}

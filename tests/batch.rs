//! Batches: Power Grid Model batch oracle, batch = single solves, bitwise determinism.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::PowerSpec;
use gridflow::units::{Amperes, Farads, Ohms};
use gridflow::{
    Batch, BranchProfile, EnvelopeOptions, Grid, LineProfile, Method, Options, Profile, SourceProfile,
    Symmetry, Terminal,
};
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
    (0.3 + ((k * 7 + j * 13) % 17) as f64 / 10.0, !(k + j).is_multiple_of(23))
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

fn check_loadings(batch: &gridflow::BatchSolution) {
    let slim = batch.loadings();
    let full = batch.flows();
    assert_eq!(slim.id, full.branch_id);
    assert_eq!(slim.kind, full.branch_kind);
    assert_eq!(slim.loading.len(), batch.len() * slim.rows());
    for (r, (&a, &b)) in slim.loading.iter().zip(&full.loading).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "row {r}: {a} vs {b}");
    }
    assert!(batch.loadings().loading.iter().zip(&slim.loading).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn batch_equals_single_solves_and_is_bitwise_deterministic() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    let batch = scenarios(&grid, 70);
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        let options = Options { symmetry, threads: Some(1), ..Options::default() };
        let one = grid.solve_batch(batch.clone(), &options).unwrap();
        let four = grid.solve_batch(batch.clone(), &Options { threads: Some(4), ..options }).unwrap();
        check_loadings(&one);
        check_loadings(&four);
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

/// Line parameters per scenario: some the grid's (blank), some repeated, some of their own.
fn draws(grid: &Grid, count: usize, zero: bool) -> Batch {
    let factor = |k: usize, j: usize| match k % 4 {
        0 => f64::NAN,
        1 => 1.5,
        _ => 0.6 + ((k * 5 + j * 3) % 11) as f64 / 10.0,
    };
    let mut batch = Batch::new(count);
    for (j, l) in grid.model().lines.iter().enumerate() {
        let s = l.sequence.as_ref().unwrap();
        let of = |v: f64| (0..count).map(|k| v * factor(k, j)).collect::<Vec<f64>>();
        let mut profile = LineProfile::new(l.id).r1_ohm(of(s.r1.0)).x1_ohm(of(s.x1.0)).c1_f(of(s.c1.0));
        if zero {
            profile = profile.r0_ohm(of(s.r0.unwrap().0)).x0_ohm(of(s.x0.unwrap().0)).c0_f(of(s.c0.0));
        }
        if let Some(i) = l.i_rated {
            profile = profile.i_rated_a(of(i.0));
        }
        batch = batch.line(profile);
    }
    batch
}

/// The grid with the line parameters and statuses of scenario `k` in its model.
fn built(grid: &Grid, batch: &Batch, k: usize) -> Grid {
    let mut model = grid.model().clone();
    for p in batch.lines() {
        let line = model.lines.iter_mut().find(|l| l.id == p.id).unwrap();
        let at = |v: &Option<Vec<f64>>| v.as_ref().map(|v| v[k]).filter(|v| !v.is_nan());
        let s = line.sequence.as_mut().unwrap();
        s.r1 = at(&p.r1_ohm).map_or(s.r1, Ohms);
        s.x1 = at(&p.x1_ohm).map_or(s.x1, Ohms);
        s.c1 = at(&p.c1_f).map_or(s.c1, Farads);
        s.r0 = at(&p.r0_ohm).map(Ohms).or(s.r0);
        s.x0 = at(&p.x0_ohm).map(Ohms).or(s.x0);
        s.c0 = at(&p.c0_f).map_or(s.c0, Farads);
        line.i_rated = at(&p.i_rated_a).map(Amperes).or(line.i_rated);
    }
    for p in batch.branches() {
        let line = model.lines.iter_mut().find(|l| l.id == p.id).unwrap();
        line.from_status = p.from_status.as_ref().unwrap()[k];
        line.to_status = p.to_status.as_ref().unwrap()[k];
    }
    Grid::new(model).unwrap()
}

#[test]
fn line_parameters_equal_grids_built_with_them() {
    let count = 23;
    for (name, symmetry) in [
        ("batch_lv.input.json", Symmetry::Asymmetric),
        ("mv_mesh.input.json", Symmetry::Symmetric),
        ("batch_regulated.input.json", Symmetry::Symmetric),
    ] {
        let grid = Grid::from_pgm_json(&read(name)).unwrap();
        let mut batch = draws(&grid, count, symmetry == Symmetry::Asymmetric);
        if name.starts_with("mv_mesh") {
            let id = grid.model().lines[2].id;
            batch = batch.branch(BranchProfile::new(id).status((0..count).map(|k| k % 3 != 0).collect()));
        }
        let options = Options { symmetry, tolerance: 1e-12, ..Options::default() };
        let solution = grid.solve_batch(batch.clone(), &options).unwrap();
        assert_eq!(solution.failed(), 0, "{name}");
        check_loadings(&solution);
        let all = solution.nodes();
        for (start, part) in grid.solve_batch_chunks(batch.clone(), &options, 7).unwrap() {
            let span = start * all.rows()..(start + part.len()) * all.rows();
            assert_eq!(part.nodes().voltage, all.voltage[span]);
        }
        let (nodes, flows) = (solution.nodes(), solution.flows());
        let (rows, branches) = (nodes.rows(), flows.branch_id.len());
        let mut changed = 0;
        for k in 0..count {
            let alone = built(&grid, &batch, k).solve(&options).unwrap();
            let one = solution.solution(k).unwrap();
            common::check(&built(&grid, &batch, k), &one);
            assert_eq!(one.regulators().tap, alone.regulators().tap);
            for (r, (a, b)) in alone.nodes().voltage.iter().zip(&one.nodes().voltage).enumerate() {
                let base = nodes.base[r];
                assert!((a - b).norm() / base < 1e-12, "{name}, scenario {k}, row {r}");
                assert!((b - nodes.voltage[k * rows + r]).norm() / base < 1e-14);
            }
            for (r, (a, b)) in alone.branches().loading.iter().zip(&one.branches().loading).enumerate() {
                let (a, b) = (a.unwrap_or(0.0), b.unwrap_or(0.0));
                let row = flows.loading[k * branches + r];
                assert!((a - b).abs() < 1e-9 && (row.is_nan() || (b - row).abs() < 1e-12), "{name} {k} {r}");
            }
            changed += usize::from(alone.nodes().voltage != grid.solve(&options).unwrap().nodes().voltage);
        }
        assert!(changed > count / 2, "{name}: {changed} scenarios differ from the grid");
    }
}

#[test]
fn ratings_alone_change_loadings_alone() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    let line = grid.model().lines[0].id;
    let batch = Batch::new(3).line(LineProfile::new(line).i_rated_a(vec![100.0, f64::NAN, 200.0]));
    let solution = grid.solve_batch(batch, &Options::default()).unwrap();
    check_loadings(&solution);
    let of = |k: usize| solution.solution(k).unwrap();
    assert_eq!(of(0).nodes().voltage, of(1).nodes().voltage);
    let loading = |k: usize| of(k).branches().loading[0].unwrap();
    assert!((loading(0) - 2.0 * loading(2)).abs() < 1e-12);
    assert_eq!(solution.flows().loading[0], loading(0));
}

#[test]
fn line_parameters_obey_the_rules_of_a_line() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    let ids: Vec<i64> = grid.model().lines.iter().map(|l| l.id).collect();
    let nan = f64::NAN;
    let batch = Batch::new(3)
        .line(LineProfile::new(ids[0]).r1_ohm(vec![0.1, -0.1, nan]).i_rated_a(vec![0.0, 1.0, f64::INFINITY]))
        .line(LineProfile::new(ids[1]).r1_ohm(vec![0.0, 0.1, 0.1]).x1_ohm(vec![0.0, 0.0, nan]))
        .line(LineProfile::new(ids[2]).c1_f(vec![1e-9]))
        .line(LineProfile::new(ids[0]))
        .line(LineProfile::new(-7));
    let error = grid.solve_batch(batch, &Options::default()).unwrap_err();
    let found: Vec<(i64, &str, &str)> =
        error.problems().iter().map(|p| (p.id.unwrap(), p.field.unwrap(), p.rule)).collect();
    assert_eq!(
        found,
        [
            (ids[0], "i_rated_a", "not_positive"),
            (ids[0], "r1_ohm", "negative"),
            (ids[0], "i_rated_a", "not_finite"),
            (ids[1], "r1_ohm", "zero_impedance"),
            (ids[2], "c1_f", "wrong_length"),
            (ids[0], "id", "duplicate_profile"),
            (-7, "id", "unknown_element"),
        ]
    );
    assert!(error.to_string().contains("scenario 1: -0.1 must not be negative"), "{error}");

    // One zero-sequence value where the grid has none; a line of matrices; many at once.
    let mut model = grid.model().clone();
    for l in &mut model.lines {
        let s = l.sequence.as_mut().unwrap();
        (s.r0, s.x0) = (None, None);
    }
    let bare = Grid::new(model).unwrap();
    let one = Batch::new(1).line(LineProfile::new(ids[0]).r0_ohm(vec![0.1]));
    assert_eq!(bare.solve_batch(one, &Options::default()).unwrap_err().problems()[0].rule, "incomplete");
    let many = Batch::new(5000).line(LineProfile::new(ids[0]).r1_ohm(vec![-1.0; 5000]));
    assert_eq!(grid.solve_batch(many, &Options::default()).unwrap_err().problems().len(), 101);
    let feeder = Grid::from_pgm_json(&read("asym_lines.input.json")).unwrap();
    let matrix = feeder.model().lines.iter().find(|l| l.matrix.is_some()).unwrap().id;
    let batch = Batch::new(1).line(LineProfile::new(matrix).i_rated_a(vec![100.0]));
    assert_eq!(feeder.solve_batch(batch, &Options::default()).unwrap_err().problems()[0].rule, "matrix_line");
}

#[test]
fn studies_with_a_fixed_network_refuse_line_parameters() {
    let grid = Grid::from_json(&std::fs::read_to_string("examples/measured.json").unwrap()).unwrap();
    let batch = Batch::new(1).line(LineProfile::new(grid.model().lines[0].id).r1_ohm(vec![0.1]));
    let error = grid.estimate_batch(batch.clone(), &Options::default()).unwrap_err();
    assert!(error.to_string().contains("line profiles"), "{error}");
    let error = grid.simulation(&Options::default()).unwrap().step(60.0, &batch).unwrap_err();
    assert_eq!(error.problems()[0].rule, "line_parameters");
}

#[test]
fn envelopes_take_line_parameters() {
    let grid = Grid::from_pgm_json(&read("batch_lv.input.json")).unwrap();
    let batch = draws(&grid, 3, false);
    let options = EnvelopeOptions::default();
    let all = grid.envelopes(Some(&batch), &options).unwrap();
    for k in 0..3 {
        let alone = built(&grid, &batch, k).envelopes(None, &options).unwrap();
        assert_eq!(all.import_limit[k], alone.import_limit[0]);
        assert!((all.import_w[k] - alone.import_w[0]).abs() <= 2e-3 * alone.import_w[0].abs().max(1.0));
    }
    assert!((all.import_w[0] - all.import_w[1]).abs() > 1.0);
}

#[test]
fn chunks_validate_before_the_first_pull() {
    let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
    let chunks = |b, size| grid.solve_batch_chunks(b, &Options::default(), size);
    assert!(chunks(Batch::new(1), 0).is_err());
    assert!(chunks(Batch::new(1_000_001), 1).is_err());
    assert_eq!(chunks(Batch::new(0), 32).unwrap().next().map(|x| x.0), None);
    let mut p = vec![60e3; 65];
    p[64] = f64::INFINITY;
    assert!(chunks(Batch::new(65).load(Profile::new(40).p_w(p)), 32).is_err());
    let mut cursor = chunks(Batch::new(65), usize::MAX).unwrap();
    assert_eq!(cursor.len(), 1);
    let (_, part) = cursor.next().unwrap();
    assert_eq!(part.len(), 65);
    assert!(cursor.next().is_none());
}

#[test]
fn chunks_match_eager_across_block_boundaries() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    let batch = scenarios(&grid, 65);
    let eager = grid.solve_batch(batch.clone(), &Options::default()).unwrap();
    let nodes = eager.nodes();
    for size in [1, 31, 32, 33, 512] {
        for threads in [1, 4] {
            let options = Options { threads: Some(threads), ..Default::default() };
            let mut seen = 0;
            for (start, part) in grid.solve_batch_chunks(batch.clone(), &options, size).unwrap() {
                assert_eq!(start, seen);
                seen += part.len();
                let range = start * nodes.rows()..seen * nodes.rows();
                let chunk = part.nodes();
                assert_eq!(chunk.voltage, nodes.voltage[range.clone()]);
                assert_eq!(chunk.energized, nodes.energized[range]);
                assert_eq!(part.flows().losses, eager.flows().losses[start..seen]);
                for k in 0..part.len() {
                    assert_eq!(part.iterations(k), eager.iterations(start + k));
                }
            }
            assert_eq!(seen, 65);
        }
    }
}

#[test]
fn projected_voltages_match_switched_four_wire_rows() {
    use gridflow::{FourWire, model::Impedance};
    let grid = Grid::from_json(include_str!("../examples/feeder.json"))
        .unwrap()
        .four_wire(&FourWire::new(Some(Impedance::ohm(10.0))))
        .unwrap();
    let mut load = vec![60000.; 65];
    load[32] = 5e8;
    let mut status = vec![true; 65];
    status[33] = false;
    let batch = Batch::new(65).load(Profile::new(40).p_w(load)).branch(BranchProfile::new(30).status(status));
    let full = grid.solve_batch(batch.clone(), &Options::default()).unwrap();
    assert!(!full.ok(32) && full.ok(33) && full.ok(34));
    let nodes = full.nodes();
    let expected = nodes.u_neutral_pu();
    assert!(nodes.terminal.contains(&Terminal::N));
    for size in [1, 32, 65] {
        let options = Options { threads: Some(4), ..Options::default() };
        for (start, part) in grid.solve_batch_chunks(batch.clone(), &options, size).unwrap() {
            check_loadings(&part);
            let v = part.voltages();
            assert_eq!(v.node, nodes.node);
            assert_eq!(v.terminal, nodes.terminal);
            let range = start * v.rows()..(start + part.len()) * v.rows();
            assert_eq!(v.energized, nodes.energized[range.clone()]);
            assert_eq!(v.u_neutral_pu.len(), range.len());
            for (a, b) in v.u_neutral_pu.iter().zip(&expected[range]) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
}

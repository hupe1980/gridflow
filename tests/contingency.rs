//! Switching in batches and contingency analysis: every switched scenario equals a single
//! solve of the switched grid; results do not depend on the thread count.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Model, PowerSpec};
use gridflow::{
    Batch, BranchProfile, Complex64, ContingencyOptions, Grid, Id, Options, Profile, Symmetry, Taps, Terminal,
};
use std::path::PathBuf;

fn read(name: &str) -> String {
    std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle").join(name))
        .unwrap()
}

/// Every branch with its statuses in the grid.
fn branches(model: &Model) -> Vec<(Id, bool, bool)> {
    model
        .lines
        .iter()
        .map(|l| (l.id, l.from_status, l.to_status))
        .chain(model.links.iter().map(|l| (l.id, l.from_status, l.to_status)))
        .chain(model.transformers.iter().map(|t| (t.id, t.from_status, t.to_status)))
        .collect()
}

/// Scenario `k`: none switched for `k = 0`, else branch `(k − 1) % n` open on both sides,
/// on the from side, on the to side or closed (normally open branches close); loads scaled.
fn switch(k: usize, n: usize) -> Option<(usize, bool, bool)> {
    let j = k.checked_sub(1)?;
    Some(match (j / n) % 4 {
        0 => (j % n, false, false),
        1 => (j % n, false, true),
        2 => (j % n, true, false),
        _ => (j % n, true, true),
    })
}

fn load_scale(k: usize) -> f64 {
    0.5 + (k % 5) as f64 * 0.25
}

fn batch(grid: &Grid, count: usize) -> Batch {
    let model = grid.model();
    let ids = branches(model);
    let mut batch = Batch::new(count);
    for (b, &(id, from_status, to_status)) in ids.iter().enumerate() {
        let side = |from: bool| -> Vec<bool> {
            (0..count)
                .map(|k| match switch(k, ids.len()) {
                    Some((j, f, t)) if j == b => {
                        if from {
                            f
                        } else {
                            t
                        }
                    }
                    _ => {
                        if from {
                            from_status
                        } else {
                            to_status
                        }
                    }
                })
                .collect()
        };
        batch = batch.branch(BranchProfile::new(id).from_status(side(true)).to_status(side(false)));
    }
    for l in &model.loads {
        let (p, q) = (l.p.total(), l.q.total());
        batch = batch.load(
            Profile::new(l.id)
                .p_w((0..count).map(|k| p * load_scale(k)).collect())
                .q_var((0..count).map(|k| q * load_scale(k)).collect()),
        );
    }
    batch
}

/// The grid of scenario `k` as its own model.
fn scenario_model(grid: &Grid, k: usize) -> Model {
    let mut model = grid.model().clone();
    let ids = branches(&model);
    if let Some((j, f, t)) = switch(k, ids.len()) {
        let id = ids[j].0;
        if let Some(l) = model.lines.iter_mut().find(|l| l.id == id) {
            (l.from_status, l.to_status) = (f, t);
        } else if let Some(l) = model.links.iter_mut().find(|l| l.id == id) {
            (l.from_status, l.to_status) = (f, t);
        } else if let Some(tr) = model.transformers.iter_mut().find(|t| t.id == id) {
            (tr.from_status, tr.to_status) = (f, t);
        }
    }
    for l in &mut model.loads {
        l.p = PowerSpec::Total(l.p.total() * load_scale(k));
        l.q = PowerSpec::Total(l.q.total() * load_scale(k));
    }
    model
}

fn bits(f: &gridflow::BatchFlows) -> Vec<u64> {
    [&f.p_from, &f.q_from, &f.p_to, &f.q_to, &f.i_from, &f.i_to, &f.loading, &f.p, &f.q, &f.losses]
        .iter()
        .flat_map(|c| c.iter().map(|x| x.to_bits()))
        .collect()
}

/// Every scenario of the batch against a single solve of its own grid (both to 1e-12):
/// node voltages and branch flows within 1e-9, energized nodes equal, the batch's node rows
/// and flows those of its solution, and 1 vs 4 threads bitwise.
fn equals_single_solves(grid: &Grid, options: &Options) {
    let options = &Options { tolerance: 1e-12, ..*options };
    let n = branches(grid.model()).len();
    let count = 1 + 4 * n;
    let batch = batch(grid, count);
    let one = grid.solve_batch(batch.clone(), &Options { threads: Some(1), ..*options }).unwrap();
    let eager = one.nodes();
    for (start, part) in grid.solve_batch_chunks(batch.clone(), options, 31).unwrap() {
        let span = start * eager.rows()..(start + part.len()) * eager.rows();
        let loadings = part.loadings();
        let range = start * loadings.rows()..(start + part.len()) * loadings.rows();
        assert_eq!(loadings.id, one.flows().branch_id);
        for (a, b) in loadings.loading.iter().zip(&one.flows().loading[range]) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let nodes = part.nodes();
        assert_eq!(nodes.energized, eager.energized[span.clone()]);
        assert_eq!(nodes.voltage, eager.voltage[span]);
    }
    let four = grid.solve_batch(batch, &Options { threads: Some(4), ..*options }).unwrap();
    assert_eq!(one.nodes(), four.nodes(), "nodes bitwise identical for 1 and 4 threads");
    assert_eq!(bits(one.flows()), bits(four.flows()), "flows bitwise identical for 1 and 4 threads");
    let nodes = one.nodes();
    let rows = nodes.rows();
    let flows = one.flows();
    let branch_rows = flows.branch_id.len();
    for k in 0..count {
        let single = Grid::new(scenario_model(grid, k)).unwrap().solve(options);
        match single {
            Err(e) => {
                assert!(!one.ok(k), "scenario {k}: the single solve fails ({e}), the batch does not");
            }
            Ok(single) => {
                assert!(one.ok(k), "scenario {k}: {:?}", one.error(k));
                let from_batch = one.solution(k).unwrap();
                common::check(grid, &from_batch);
                let (s, b) = (single.nodes(), from_batch.nodes());
                assert_eq!(s.node, b.node);
                assert_eq!(s.energized, b.energized, "scenario {k}: energized nodes");
                for r in 0..s.len() {
                    let d = (s.voltage[r] - b.voltage[r]).norm() / s.base[r];
                    assert!(
                        d < 1e-9,
                        "scenario {k}, node {}: {} vs {}",
                        s.node[r],
                        s.voltage[r],
                        b.voltage[r]
                    );
                }
                let (sb, bb) = (single.branches(), from_batch.branches());
                let scale = sb.p_from.iter().chain(&sb.q_from).fold(1.0_f64, |m, x| m.max(x.abs()));
                for r in 0..sb.len() {
                    for (x, y) in [(sb.p_from[r], bb.p_from[r]), (sb.q_to[r], bb.q_to[r])] {
                        assert!(
                            (x - y).abs() <= 1e-9 * scale,
                            "scenario {k}, branch {}: {x} vs {y}",
                            sb.id[r]
                        );
                    }
                }
                // The batch rows are this scenario's nodes and branches.
                assert_eq!(nodes.node, b.node[..rows.min(b.len())].to_vec());
                for r in 0..rows {
                    assert_eq!(nodes.voltage[k * rows + r], b.voltage[r], "scenario {k}: node row {r}");
                }
                let br = from_batch.branches();
                assert_eq!(flows.branch_id, br.id);
                assert_eq!(&flows.p_from[k * branch_rows..(k + 1) * branch_rows], &br.p_from[..]);
                assert_eq!(flows.losses[k], from_batch.losses());
            }
        }
    }
}

#[test]
fn switched_scenarios_equal_single_solves_meshed() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    equals_single_solves(&grid, &Options::default());
}

#[test]
fn switched_scenarios_equal_single_solves_islanding_asymmetric() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
        equals_single_solves(&grid, &Options { symmetry, ..Options::default() });
    }
}

#[test]
fn switched_scenarios_equal_single_solves_four_wire() {
    let grid = Grid::from_json(&read("four_wire_multi_earthed.gridflow.json")).unwrap();
    equals_single_solves(&grid, &Options::default());
}

#[test]
fn switched_scenarios_regulate_their_taps() {
    let grid = Grid::from_pgm_json(&read("taps_batch.input.json")).unwrap();
    for taps in [Taps::Band, Taps::Hold] {
        equals_single_solves(&grid, &Options::default().taps(taps));
    }
}

#[test]
fn a_profile_closes_an_open_branch() {
    let mut model = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap().model().clone();
    let id = model.lines[3].id;
    model.lines[3].to_status = false;
    let grid = Grid::new(model.clone()).unwrap();
    let batch = Batch::new(2).branch(BranchProfile::new(id).to_status(vec![false, true]));
    let out = grid.solve_batch(batch, &Options::default()).unwrap();
    model.lines[3].to_status = true;
    let closed = Grid::new(model).unwrap().solve(&Options::default()).unwrap();
    let open = grid.solve(&Options::default()).unwrap();
    for (k, single) in [(0, open), (1, closed)] {
        let b = out.solution(k).unwrap();
        for (x, y) in single.nodes().voltage.iter().zip(&b.nodes().voltage) {
            assert!((x - y).norm() < 1e-6, "scenario {k}: {x} vs {y}");
        }
    }
}

#[test]
fn invalid_branch_profiles_are_reported_together() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    let line = grid.model().lines[0].id;
    let source = grid.model().sources[0].id;
    let batch = Batch::new(3)
        .branch(BranchProfile::new(999_999).status(vec![true; 3]))
        .branch(BranchProfile::new(source).status(vec![true; 3]))
        .branch(BranchProfile::new(line).status(vec![true; 2]))
        .branch(BranchProfile::new(line).from_status(vec![true; 3]));
    let Err(gridflow::Error::Invalid(problems)) = grid.solve_batch(batch, &Options::default()) else {
        panic!("invalid profiles must be refused");
    };
    let rules: Vec<&str> = problems.iter().map(|p| p.rule).collect();
    assert_eq!(rules.iter().filter(|r| **r == "unknown_element").count(), 2, "{rules:?}");
    assert!(rules.contains(&"wrong_length") && rules.contains(&"duplicate_profile"), "{rules:?}");
}

#[test]
fn an_estimate_refuses_branch_profiles() {
    let grid = Grid::from_pgm_json(&read("se_sym.input.json")).unwrap();
    let line = grid.model().lines[0].id;
    let batch = Batch::new(1).branch(BranchProfile::new(line).status(vec![false]));
    let e = grid.estimate_batch(batch, &Options::default()).unwrap_err();
    assert_eq!(e.kind(), "unsupported");
}

/// Many scenarios of one switching state are solved over all threads, a few of others one
/// thread each; both give the single solves, for any thread count.
#[test]
fn large_and_small_states_equal_single_solves() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    let (line, other) = (grid.model().lines[1].id, grid.model().lines[2].id);
    let count = 300;
    let batch = Batch::new(count)
        .branch(BranchProfile::new(line).status((0..count).map(|k| k % 7 == 0).collect()))
        .branch(BranchProfile::new(other).to_status((0..count).map(|k| k != 5).collect()));
    let one = grid.solve_batch(batch.clone(), &Options { threads: Some(1), ..Options::default() }).unwrap();
    let four = grid.solve_batch(batch, &Options { threads: Some(4), ..Options::default() }).unwrap();
    assert_eq!(one.nodes(), four.nodes());
    for k in [0, 1, 5, 6, 7, 299] {
        let mut model = grid.model().clone();
        model.lines[1].from_status = k % 7 == 0;
        model.lines[1].to_status = k % 7 == 0;
        model.lines[2].to_status = k != 5;
        let single = Grid::new(model).unwrap().solve(&Options::default()).unwrap();
        let b = one.solution(k).unwrap();
        for (x, y) in single.nodes().voltage.iter().zip(&b.nodes().voltage) {
            assert!((x - y).norm() < 1e-6, "scenario {k}: {x} vs {y}");
        }
    }
}

/// Power Grid Model batches that open every branch on both sides, the from side and the to
/// side (`oracle/contingency.py`): node voltages, energized nodes and branch loadings.
#[test]
fn switched_batches_agree_with_power_grid_model() {
    for (name, symmetries) in [
        ("mv_mesh", &[("symmetric", Symmetry::Symmetric)][..]),
        ("mv_lv_unbalanced", &[("symmetric", Symmetry::Symmetric), ("asymmetric", Symmetry::Asymmetric)][..]),
    ] {
        let grid = Grid::from_pgm_json(&read(&format!("{name}.input.json"))).unwrap();
        let batch = grid.batch_from_pgm_json(&read(&format!("n1_{name}.update.json"))).unwrap();
        let answer: serde_json::Value =
            serde_json::from_str(&read(&format!("n1_{name}.batch.json"))).unwrap();
        for &(key, symmetry) in symmetries {
            let out = grid.solve_batch(batch.clone(), &Options::default().symmetry(symmetry)).unwrap();
            let a = &answer[key];
            let ids: Vec<i64> =
                a["node"]["id"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
            let (mut worst_u, mut worst_loading): (f64, f64) = (0.0, 0.0);
            for k in 0..out.len() {
                let sol = out.solution(k).unwrap_or_else(|e| panic!("{name} scenario {k}: {e}"));
                let nodes = sol.nodes();
                for (j, &id) in ids.iter().enumerate() {
                    let energized = a["node"]["energized"][k][j].as_i64().unwrap() != 0;
                    let r = nodes.node.iter().position(|&n| n == id).unwrap();
                    assert_eq!(nodes.energized[r], energized, "{name} {key} scenario {k} node {id}");
                    let u = match symmetry {
                        Symmetry::Asymmetric => Terminal::PHASES
                            .iter()
                            .filter_map(|&t| sol.u_pu(id, t))
                            .fold(f64::INFINITY, f64::min),
                        _ => sol.u_pu(id, Terminal::A).unwrap(),
                    };
                    worst_u = worst_u.max((u - a["node"]["u_pu"][k][j].as_f64().unwrap()).abs());
                }
                let b = sol.branches();
                // Transformer loading is current-based here, power-based there.
                for (_, c) in
                    a["branches"].as_object().unwrap().iter().filter(|(c, _)| c.as_str() != "transformer")
                {
                    for (j, id) in c["id"].as_array().unwrap().iter().enumerate() {
                        let r = b.id.iter().position(|&x| x == id.as_i64().unwrap()).unwrap();
                        let want = c["loading"][k][j].as_f64().unwrap();
                        let got = b.loading[r].unwrap_or(0.0);
                        worst_loading = worst_loading.max((got - want).abs());
                    }
                }
            }
            assert!(worst_u < 1e-6, "{name} {key}: voltage off by {worst_u:e} pu");
            assert!(worst_loading < 1e-5, "{name} {key}: loading off by {worst_loading:e}");
        }
    }
}

/// Every row of the analysis against a single solve of the grid without that branch.
fn rows_equal_single_solves(grid: &Grid, options: &ContingencyOptions) {
    let table = grid.contingencies(options).unwrap();
    let base = grid.solve(&options.solve).unwrap();
    let base_energized: std::collections::HashSet<Id> = (0..base.nodes().len())
        .filter(|&r| base.nodes().energized[r])
        .map(|r| base.nodes().node[r])
        .collect();
    assert_eq!(table.outage[0], None);
    for r in 0..table.len() {
        let mut model = grid.model().clone();
        if let Some(id) = table.outage[r] {
            if let Some(l) = model.lines.iter_mut().find(|l| l.id == id) {
                (l.from_status, l.to_status) = (false, false);
            } else if let Some(l) = model.links.iter_mut().find(|l| l.id == id) {
                (l.from_status, l.to_status) = (false, false);
            } else if let Some(t) = model.transformers.iter_mut().find(|t| t.id == id) {
                (t.from_status, t.to_status) = (false, false);
            }
        }
        let loads: Vec<(Id, f64)> =
            model.loads.iter().filter(|l| l.status).map(|l| (l.node, l.p.total())).collect();
        let single = Grid::new(model).unwrap().solve(&options.solve);
        let Ok(single) = single else {
            assert!(!table.converged[r] && table.violated[r] && table.u_min_pu[r].is_nan(), "row {r}");
            continue;
        };
        assert!(table.converged[r], "row {r}");
        let n = single.nodes();
        let (mut lo, mut hi): (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut energized = std::collections::HashSet::new();
        for i in 0..n.len() {
            if !n.energized[i] || n.terminal[i] == Terminal::N {
                continue;
            }
            energized.insert(n.node[i]);
            let neutral = (0..n.len()).find(|&j| n.node[j] == n.node[i] && n.terminal[j] == Terminal::N);
            let u = (n.voltage[i] - neutral.map_or(Complex64::new(0.0, 0.0), |j| n.voltage[j])).norm()
                / n.base[i];
            (lo, hi) = (lo.min(u), hi.max(u));
        }
        assert!((table.u_min_pu[r] - lo).abs() < 1e-7, "row {r}: {} vs {lo}", table.u_min_pu[r]);
        assert!((table.u_max_pu[r] - hi).abs() < 1e-7, "row {r}: {} vs {hi}", table.u_max_pu[r]);
        let loading = single.branches().loading.iter().flatten().copied().fold(f64::NAN, f64::max);
        assert!(
            (table.loading_max[r] - loading).abs() < 1e-7
                || (loading.is_nan() && table.loading_max[r].is_nan()),
            "row {r}: {} vs {loading}",
            table.loading_max[r]
        );
        let lost: Vec<Id> = base_energized.iter().copied().filter(|id| !energized.contains(id)).collect();
        assert_eq!(table.nodes_lost[r], lost.len(), "row {r}");
        let load_lost: f64 = loads.iter().filter(|(node, _)| lost.contains(node)).map(|(_, p)| p).sum();
        assert!((table.load_lost_w[r] - load_lost).abs() < 1e-6, "row {r}");
        let violated = lo < options.u_min_pu || hi > options.u_max_pu || loading > options.max_loading;
        assert_eq!(table.violated[r], violated, "row {r}");
    }
}

#[test]
fn contingency_rows_equal_single_solves() {
    for (name, symmetry) in [
        ("mv_mesh", Symmetry::Symmetric),
        ("mv_lv_unbalanced", Symmetry::Symmetric),
        ("mv_lv_unbalanced", Symmetry::Asymmetric),
    ] {
        let grid = Grid::from_pgm_json(&read(&format!("{name}.input.json"))).unwrap();
        let options = ContingencyOptions {
            solve: Options::default().symmetry(symmetry),
            ..ContingencyOptions::default()
        };
        rows_equal_single_solves(&grid, &options);
        let table = grid.contingencies(&options).unwrap();
        let outages = grid.model().lines.iter().filter(|l| l.from_status && l.to_status).count()
            + grid.model().transformers.iter().filter(|t| t.from_status && t.to_status).count();
        assert_eq!(
            table.len(),
            1 + outages,
            "{name}: the grid as given and every closed line and transformer"
        );
    }
    let grid = Grid::from_json(&read("four_wire_multi_earthed.gridflow.json")).unwrap();
    rows_equal_single_solves(&grid, &ContingencyOptions::default());
}

#[test]
fn a_radial_outage_loses_its_nodes_and_their_load() {
    let grid = Grid::from_pgm_json(&read("mv_lv_unbalanced.input.json")).unwrap();
    let table = grid.contingencies(&ContingencyOptions::default()).unwrap();
    let r = (0..table.len()).max_by_key(|&r| table.nodes_lost[r]).unwrap();
    assert!(table.nodes_lost[r] > 0 && table.load_lost_w[r] > 0.0, "a radial grid islands nodes");
    assert_eq!(table.nodes_lost[0], 0);
}

#[test]
fn chosen_branches_and_limits() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    let link_or_line = grid.model().links.first().map_or(grid.model().lines[0].id, |l| l.id);
    let line = grid.model().lines[1].id;
    let options = ContingencyOptions {
        branches: Some(vec![line, link_or_line]),
        max_loading: 1e-6,
        ..ContingencyOptions::default()
    };
    let table = grid.contingencies(&options).unwrap();
    assert_eq!(table.outage, vec![None, Some(line), Some(link_or_line)]);
    assert!(table.violated.iter().all(|&v| v), "a tiny loading limit flags every row");
    assert_eq!(table.violations().count(), 3);
    rows_equal_single_solves(&grid, &options);
}

#[test]
fn a_failed_outage_is_a_violated_row_not_an_error() {
    // A heavy load fed over two parallel lines: one alone cannot carry it.
    let text =
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/feeder.json"))
            .unwrap();
    let mut model = Grid::from_json(&text).unwrap().model().clone();
    let mut twin = model.lines[0].clone();
    twin.id = 31;
    model.lines.push(twin);
    model.loads[0].p = PowerSpec::Total(700e3);
    let grid = Grid::new(model).unwrap();
    let table = grid.contingencies(&ContingencyOptions::default()).unwrap();
    assert!(table.converged[0], "both lines carry it");
    let failed: Vec<usize> = (0..table.len()).filter(|&r| !table.converged[r]).collect();
    assert!(!failed.is_empty(), "{table:?}");
    for &r in &failed {
        assert!(table.violated[r] && table.u_min_pu[r].is_nan() && table.nodes_lost[r] == 0);
        assert!(table.violations().any(|v| v == r), "a failed outage is a violation");
    }
    let converged: Vec<usize> = (0..table.len()).filter(|&r| table.converged[r]).collect();
    assert!(converged.iter().all(|&r| table.u_min_pu[r].is_finite()), "the other rows are unaffected");
}

#[test]
fn invalid_contingency_options_are_reported_together() {
    let grid = Grid::from_pgm_json(&read("mv_mesh.input.json")).unwrap();
    let line = grid.model().lines[0].id;
    let options = ContingencyOptions {
        branches: Some(vec![line, line, 999_999]),
        u_min_pu: 1.2,
        max_loading: -1.0,
        ..ContingencyOptions::default()
    };
    let Err(gridflow::Error::Invalid(problems)) = grid.contingencies(&options) else { panic!("refused") };
    let rules: Vec<&str> = problems.iter().map(|p| p.rule).collect();
    assert_eq!(rules.len(), 4, "{rules:?}");
}

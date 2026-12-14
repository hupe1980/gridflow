//! Power Grid Model oracle: every stored grid solved by gridflow agrees with Power Grid
//! Model's answer, and every solution balances (current and power).

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::{Grid, Options, Symmetry, Terminal};
use serde_json::Value;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle")
}

fn cases() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir())
        .unwrap()
        .filter_map(|e| {
            e.ok()?.file_name().into_string().ok()?.strip_suffix(".answer.json").map(str::to_string)
        })
        .collect();
    names.sort();
    names
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

/// Largest deviation of node voltages (pu) and angles (rad) against the answer.
fn compare(name: &str, symmetry: Symmetry) -> Option<(f64, f64, f64)> {
    let grid =
        Grid::from_pgm_json(&std::fs::read_to_string(dir().join(format!("{name}.input.json"))).unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
    let answer: Value =
        serde_json::from_str(&std::fs::read_to_string(dir().join(format!("{name}.answer.json"))).unwrap())
            .unwrap();
    let key = if symmetry == Symmetry::Symmetric { "symmetric" } else { "asymmetric" };
    let answer = answer.get(key)?;
    let sol =
        grid.solve(&Options::default().symmetry(symmetry)).unwrap_or_else(|e| panic!("{name} {key}: {e}"));
    common::check(&grid, &sol);
    let nodes = &answer["node"];
    let (mut du, mut da, mut dp) = (0.0f64, 0.0f64, 0.0f64);
    for (k, id) in nodes["id"].as_array().unwrap().iter().enumerate() {
        let id = id.as_i64().unwrap();
        if nodes["energized"][k].as_i64() == Some(0) {
            assert_eq!(sol.u_pu(id, Terminal::A), Some(0.0), "{name}: node {id} is de-energized");
            continue;
        }
        let phases: Vec<(Terminal, f64, f64)> = if symmetry == Symmetry::Symmetric {
            vec![(Terminal::A, f(&nodes["u_pu"][k]), f(&nodes["u_angle"][k]))]
        } else {
            Terminal::PHASES
                .iter()
                .enumerate()
                .map(|(p, &t)| (t, f(&nodes["u_pu"][k][p]), f(&nodes["u_angle"][k][p])))
                .collect()
        };
        for (t, u, a) in phases {
            let v = sol.voltage(id, t).unwrap();
            let base = sol.nodes().base[sol.nodes().node.iter().position(|&n| n == id).unwrap()];
            du = du.max((v.norm() / base - u).abs());
            let d = (v.arg() - a + std::f64::consts::PI).rem_euclid(2.0 * std::f64::consts::PI)
                - std::f64::consts::PI;
            da = da.max(d.abs());
        }
    }
    // Source powers: relative 1e-5 or 1 W.
    if let Some(src) = answer.get("source") {
        for (k, id) in src["id"].as_array().unwrap().iter().enumerate() {
            let id = id.as_i64().unwrap();
            let row = sol.appliances().id.iter().position(|&x| x == id).unwrap();
            let p_ref = if symmetry == Symmetry::Symmetric {
                f(&src["p"][k])
            } else {
                src["p"][k].as_array().unwrap().iter().map(f).sum()
            };
            let err = (sol.appliances().p[row] - p_ref).abs() / p_ref.abs().max(1e5);
            dp = dp.max(err);
        }
    }
    // Branch flows (lines, links, transformers): relative 1e-5 of the larger of the flow and
    // 1 kW, so near-zero flows compare in watts.
    for component in ["line", "asym_line", "link", "transformer"] {
        let Some(table) = answer.get(component) else { continue };
        for (k, id) in table["id"].as_array().unwrap().iter().enumerate() {
            let id = id.as_i64().unwrap();
            let row = sol.branches().id.iter().position(|&x| x == id).unwrap();
            for (key, ours) in [
                ("p_from", sol.branches().p_from[row]),
                ("q_from", sol.branches().q_from[row]),
                ("p_to", sol.branches().p_to[row]),
                ("q_to", sol.branches().q_to[row]),
            ] {
                let theirs: f64 = if symmetry == Symmetry::Symmetric {
                    f(&table[key][k])
                } else {
                    table[key][k].as_array().unwrap().iter().map(f).sum()
                };
                dp = dp.max((ours - theirs).abs() / theirs.abs().max(1e3));
            }
        }
    }
    // Load, generator and shunt powers: totals in a symmetric solve, per phase connection to
    // earth (the neutral is earthed in this format) in an asymmetric one.
    for component in ["sym_load", "asym_load", "sym_gen", "shunt"] {
        let Some(table) = answer.get(component) else { continue };
        for (k, id) in table["id"].as_array().unwrap().iter().enumerate() {
            let id = id.as_i64().unwrap();
            for key in ["p", "q"] {
                let pairs: Vec<(f64, f64)> = if symmetry == Symmetry::Symmetric {
                    let a = sol.appliances();
                    let row = a.id.iter().position(|&x| x == id).unwrap();
                    vec![(if key == "p" { a.p[row] } else { a.q[row] }, f(&table[key][k]))]
                } else {
                    let c = sol.connections();
                    Terminal::PHASES
                        .iter()
                        .zip(table[key][k].as_array().unwrap())
                        .map(|(&t, theirs)| {
                            let ours: f64 = (0..c.len())
                                .filter(|&r| c.id[r] == id && c.terminal[r] == t)
                                .map(|r| if key == "p" { c.p[r] } else { c.q[r] })
                                .sum();
                            (ours, f(theirs))
                        })
                        .collect()
                };
                for (ours, theirs) in pairs {
                    dp = dp.max((ours - theirs).abs() / theirs.abs().max(1e3));
                }
            }
        }
    }
    Some((du, da, dp))
}

#[test]
fn agrees_with_power_grid_model() {
    let mut failures = Vec::new();
    for name in cases() {
        for symmetry in [Symmetry::Symmetric, Symmetry::Asymmetric] {
            if let Some((du, da, dp)) = compare(&name, symmetry) {
                println!("{name:24} {:10} du {du:.2e} da {da:.2e} dp {dp:.2e}", symmetry.as_str());
                if du > 1e-6 || da > 1e-5 || dp > 1e-5 {
                    failures
                        .push(format!("{name} {}: du {du:.2e} da {da:.2e} dp {dp:.2e}", symmetry.as_str()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// `OpenDSS` four-wire oracle: phase and neutral voltages within 1e-5 pu of
/// `U_n/√3`, line conductor currents within 1e-4 relative or 0.01 A.
#[test]
fn four_wire_agrees_with_opendss() {
    for name in ["four_wire_radial", "four_wire_multi_earthed"] {
        let grid =
            Grid::from_json(&std::fs::read_to_string(dir().join(format!("{name}.gridflow.json"))).unwrap())
                .unwrap();
        let answer: Value =
            serde_json::from_str(&std::fs::read_to_string(dir().join(format!("{name}.dss.json"))).unwrap())
                .unwrap();
        let sol = grid.solve(&Options::default()).unwrap();
        assert_eq!(sol.symmetry(), Symmetry::Asymmetric);
        common::check(&grid, &sol);
        let (mut dv, mut di) = (0.0f64, 0.0f64);
        for (bus, conductors) in answer["nodes"].as_object().unwrap() {
            let Some(k) = bus.strip_prefix('b') else { continue };
            let node = 100 + k.parse::<i64>().unwrap();
            for (t, v) in conductors.as_object().unwrap() {
                let terminal = match t.as_str() {
                    "a" => Terminal::A,
                    "b" => Terminal::B,
                    "c" => Terminal::C,
                    _ => Terminal::N,
                };
                let theirs = gridflow::Complex64::new(f(&v[0]), f(&v[1]));
                let ours = sol.voltage(node, terminal).unwrap();
                dv = dv.max((ours - theirs).norm() / (400.0 / 3f64.sqrt()));
            }
        }
        let c = sol.conductors();
        for (line, currents) in answer["currents"].as_object().unwrap() {
            let id = 1000 + line.strip_prefix('l').unwrap().parse::<i64>().unwrap();
            for (j, cur) in currents.as_array().unwrap().iter().enumerate() {
                let side = if j < 4 { gridflow::Side::From } else { gridflow::Side::To };
                let terminal = Terminal::PHASES.iter().copied().chain([Terminal::N]).nth(j % 4).unwrap();
                let theirs = gridflow::Complex64::new(f(&cur[0]), f(&cur[1]));
                let row = (0..c.len())
                    .find(|&k| c.id[k] == id && c.side[k] == side && c.terminal[k] == terminal)
                    .unwrap();
                di = di.max((c.current[row] - theirs).norm() / theirs.norm().max(100.0));
            }
        }
        println!("{name:24} dv {dv:.2e} di {di:.2e}");
        assert!(dv < 1e-5 && di < 1e-4, "{name}: dv {dv:e} pu, di {di:e}");
    }
}

/// `OpenDSS` controls oracle (`InvControl` VOLTVAR and VOLTWATT on `PVSystem`s): node
/// voltages within 1e-4 pu of `U_n/√3`; each controlled generator's P and Q within 0.5 %
/// of its rating, and every method lands on the same answer.
#[test]
fn controls_agree_with_opendss() {
    check_control_fixture("controls_feeder");
    check_control_fixture("controls_priority");
}

fn check_control_fixture(name: &str) {
    let text = std::fs::read_to_string(dir().join(format!("{name}.gridflow.json"))).unwrap();
    let grid = Grid::from_json(&text).unwrap();
    let answer: Value =
        serde_json::from_str(&std::fs::read_to_string(dir().join(format!("{name}.dss.json"))).unwrap())
            .unwrap();
    let model: Value = serde_json::from_str(&text).unwrap();
    let ratings: Vec<(i64, f64)> = model["generators"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| (g["id"].as_i64().unwrap(), f(&g["sn_va"])))
        .collect();
    for method in [gridflow::Method::FixedPoint, gridflow::Method::Newton] {
        let sol = grid.solve(&Options { method, ..Options::default() }).unwrap();
        common::check(&grid, &sol);
        let mut dv = 0.0f64;
        for (bus, conductors) in answer["nodes"].as_object().unwrap() {
            let Some(k) = bus.strip_prefix('b') else { continue };
            let node = 100 + k.parse::<i64>().unwrap();
            for (t, v) in conductors.as_object().unwrap() {
                let terminal = match t.as_str() {
                    "a" => Terminal::A,
                    "b" => Terminal::B,
                    "c" => Terminal::C,
                    _ => Terminal::N,
                };
                let theirs = gridflow::Complex64::new(f(&v[0]), f(&v[1]));
                let ours = sol.voltage(node, terminal).unwrap();
                dv = dv.max((ours - theirs).norm() / (400.0 / 3f64.sqrt()));
            }
        }
        let a = sol.appliances();
        let mut dpq = 0.0f64;
        for (i, (id, sn)) in ratings.iter().enumerate() {
            let pv = &answer["pv"][format!("pv{i}")];
            let row = (0..a.len()).find(|&k| a.id[k] == *id).unwrap();
            dpq = dpq.max((a.p[row] - f(&pv["p_w"])).abs() / sn).max((a.q[row] - f(&pv["q_var"])).abs() / sn);
        }
        println!("{name:24} {method:?} dv {dv:.2e} dpq {dpq:.2e}");
        assert!(dv < 1e-4 && dpq < 5e-3, "{name} {method:?}: dv {dv:e} pu, dpq {dpq:e} of rating");
    }
}

/// Largest magnitude (pu) and angle (rad, relative to the first node) deviation of an
/// estimate from node voltages stored as `{"id", "u_pu", "u_angle"}` (asym: per phase).
fn deviation(
    sol: &gridflow::Solution,
    ids: &Value,
    u_pu: &Value,
    u_angle: &Value,
    symmetric: bool,
) -> (f64, f64) {
    let at = |v: &Value, k: usize, p: usize| f(if symmetric { &v[k] } else { &v[k][p] });
    let phases: &[Terminal] = if symmetric { &[Terminal::A] } else { &Terminal::PHASES };
    let first = ids[0].as_i64().unwrap();
    let reference = sol.voltage(first, Terminal::A).unwrap().arg() - at(u_angle, 0, 0);
    let (mut du, mut da) = (0.0f64, 0.0f64);
    for (k, id) in ids.as_array().unwrap().iter().enumerate() {
        let id = id.as_i64().unwrap();
        let base = sol.nodes().base[sol.nodes().node.iter().position(|&n| n == id).unwrap()];
        for (p, &t) in phases.iter().enumerate() {
            let ours = sol.voltage(id, t).unwrap();
            du = du.max((ours.norm() / base - at(u_pu, k, p)).abs());
            let d = ours.arg() - at(u_angle, k, p) - reference;
            da = da.max((d - std::f64::consts::TAU * (d / std::f64::consts::TAU).round()).abs());
        }
    }
    (du, da)
}

/// State estimates from Power Grid Model sensors. Symmetric: the same weighted least-squares
/// optimum as Power Grid Model's Newton-Raphson estimate. Asymmetric with exact sensors:
/// Power Grid Model's power flow, reproduced (its own asymmetric estimate is 2e-5 pu off it).
/// Asymmetric with noisy sensors: within the voltage sensors' accuracy (σ 0.2 %) of Power Grid
/// Model's estimate. Angles relative to the source node: gridflow references the source EMF.
#[test]
fn estimates_agree_with_power_grid_model() {
    for (name, symmetry, bound) in [
        ("sym", Symmetry::Symmetric, 1e-8),
        ("asym_exact", Symmetry::Asymmetric, 1e-7),
        ("asym", Symmetry::Asymmetric, 2e-3),
    ] {
        let input = std::fs::read_to_string(dir().join(format!("se_{name}.input.json"))).unwrap();
        let answer: Value = serde_json::from_str(
            &std::fs::read_to_string(dir().join(format!("se_{name}.estimate.json"))).unwrap(),
        )
        .unwrap();
        let grid = Grid::from_pgm_json(&input).unwrap();
        let est = grid.estimate(&Options { symmetry, tolerance: 1e-10, ..Options::default() }).unwrap();
        let symmetric = symmetry == Symmetry::Symmetric;
        let ids = &answer["node"]["id"];
        let reference = if name == "asym_exact" { &answer["truth"] } else { &answer["node"] };
        let (du, da) = deviation(est.solution(), ids, &reference["u_pu"], &reference["u_angle"], symmetric);
        assert!(du < bound && da < 5.0 * bound, "{name}: |Δu| {du:.2e} pu, |Δθ| {da:.2e} rad");
        common::check(&grid, est.solution());
    }
}

/// Mean per-unit voltage of every node (over its phases), by node id.
fn node_u_pu(nodes: &gridflow::NodeTable) -> std::collections::HashMap<i64, f64> {
    let mut sum: std::collections::HashMap<i64, (f64, f64)> = std::collections::HashMap::new();
    for (r, u) in nodes.u_pu().into_iter().enumerate() {
        if nodes.terminal[r] != Terminal::N {
            let e = sum.entry(nodes.node[r]).or_default();
            e.0 += u;
            e.1 += 1.0;
        }
    }
    sum.into_iter().map(|(k, (s, n))| (k, s / n)).collect()
}

/// Power Grid Model's automatic tap changing: gridflow chooses the same positions for every
/// strategy both offer (any in band, lowest, highest), and the voltages at them agree.
#[test]
fn tap_regulation_agrees_with_power_grid_model() {
    use gridflow::Taps;
    for name in ["single", "ldc", "reversed", "asym", "cascade"] {
        let input = std::fs::read_to_string(dir().join(format!("taps_{name}.input.json"))).unwrap();
        let expected: Value = serde_json::from_str(
            &std::fs::read_to_string(dir().join(format!("taps_{name}.expected.json"))).unwrap(),
        )
        .unwrap();
        let grid = Grid::from_pgm_json(&input).unwrap();
        let symmetry =
            if expected["symmetric"].as_bool().unwrap() { Symmetry::Symmetric } else { Symmetry::Asymmetric };
        for (key, taps) in [("band", Taps::Band), ("lowest", Taps::Lowest), ("highest", Taps::Highest)] {
            let answer = &expected[key];
            let sol =
                grid.solve(&Options { symmetry, tolerance: 1e-10, taps, ..Options::default() }).unwrap();
            common::check(&grid, &sol);
            let r = sol.regulators();
            for (id, pos) in
                answer["regulator_id"].as_array().unwrap().iter().zip(answer["tap_pos"].as_array().unwrap())
            {
                let k = r.id.iter().position(|&x| x == id.as_i64().unwrap()).unwrap();
                assert_eq!(i64::from(r.tap[k]), pos.as_i64().unwrap(), "{name} {key}: regulator {id}");
            }
            let ours = node_u_pu(sol.nodes());
            let worst = answer["node_id"]
                .as_array()
                .unwrap()
                .iter()
                .zip(answer["u_pu"].as_array().unwrap())
                .map(|(id, u)| (ours[&id.as_i64().unwrap()] - f(u)).abs())
                .fold(0.0, f64::max);
            let bound = if symmetry == Symmetry::Symmetric { 1e-10 } else { 1e-9 };
            assert!(worst < bound, "{name} {key}: |Δu| {worst:.2e} pu");
        }
    }
}

#[test]
fn tap_regulation_in_a_batch_agrees_with_power_grid_model() {
    let read =
        |suffix: &str| std::fs::read_to_string(dir().join(format!("taps_batch.{suffix}.json"))).unwrap();
    let grid = Grid::from_pgm_json(&read("input")).unwrap();
    let batch = grid.batch_from_pgm_json(&read("update")).unwrap();
    let expected: Value = serde_json::from_str(&read("expected")).unwrap();
    let answer = &expected["band"];
    let sol = grid.solve_batch(batch, &Options { tolerance: 1e-10, ..Options::default() }).unwrap();
    assert_eq!(sol.failed(), 0);
    let nodes = sol.nodes();
    let rows = nodes.rows();
    let u = nodes.u_pu();
    for (k, taps) in answer["tap_pos"].as_array().unwrap().iter().enumerate() {
        let want: Vec<i32> = taps.as_array().unwrap().iter().map(|t| t.as_i64().unwrap() as i32).collect();
        assert_eq!(sol.taps(k).unwrap(), want.as_slice(), "scenario {k}");
        for (id, v) in
            answer["node_id"][k].as_array().unwrap().iter().zip(answer["u_pu"][k].as_array().unwrap())
        {
            let r = nodes.node.iter().position(|&n| n == id.as_i64().unwrap()).unwrap();
            assert!((u[k * rows + r] - f(v)).abs() < 1e-8, "scenario {k} node {id}");
        }
    }
}

/// Power Grid Model's IEC 60909 short circuit: every fault type and phase choice at every
/// node, maximum and minimum, with and without fault impedance, gives the same currents per
/// faulted conductor; the table reports the worst phase choice (its largest phase current
/// for maximum, its smallest for minimum currents).
#[test]
fn short_circuit_agrees_with_power_grid_model() {
    use gridflow::{Fault, FaultCase, FaultKind, ShortCircuitOptions};
    let mut failed = Vec::new();
    for name in ["mv_lv", "yzn5", "lv", "mv_mesh"] {
        let read =
            |suffix: &str| std::fs::read_to_string(dir().join(format!("sc_{name}.{suffix}.json"))).unwrap();
        let grid = Grid::from_pgm_json(&read("input")).unwrap();
        let expected: Value = serde_json::from_str(&read("expected")).unwrap();
        for (key, case) in [("max", FaultCase::Max), ("min", FaultCase::Min)] {
            let Some(faults) = expected.get(key) else { continue };
            // Power Grid Model pairs 1.10 (max) with 0.95 (min) at low voltage.
            let base = ShortCircuitOptions {
                case,
                lv_tolerance_percent: if case == FaultCase::Max { 10 } else { 6 },
                transformer_correction: false,
                ..ShortCircuitOptions::default()
            };
            let table = grid.short_circuit(&base).unwrap();
            // Worst per node and kind over the phase choices of the bolted faults (1 nΩ).
            let mut worst = std::collections::HashMap::<(i64, &str), f64>::new();
            for fault in faults.as_array().unwrap() {
                let node = fault["node"].as_i64().unwrap();
                let kind = fault["kind"].as_str().unwrap();
                let terminals: Vec<Terminal> = fault["terminals"]
                    .as_str()
                    .unwrap()
                    .chars()
                    .map(|c| match c {
                        'a' => Terminal::A,
                        'b' => Terminal::B,
                        _ => Terminal::C,
                    })
                    .collect();
                let options = ShortCircuitOptions {
                    fault_r_ohm: f(&fault["r_f"]),
                    fault_x_ohm: f(&fault["x_f"]),
                    ..base.clone()
                };
                let earth = FaultKind::parse(kind).unwrap().earthed();
                let sol = grid.fault(&Fault::between(node, &terminals, earth), &options).unwrap();
                let want: Vec<f64> = fault["current"].as_array().unwrap().iter().map(f).collect();
                let names = fault["terminals"].as_str().unwrap();
                assert_eq!(sol.currents().len(), want.len());
                for (t, i) in sol.currents() {
                    let w = want[names.find(t.as_str()).unwrap()];
                    if ((i.norm() - w) / w).abs() > 1e-6 {
                        failed.push(format!(
                            "{name} {key} node {node} {kind} {names} r_f {}: {t:?} {:.3} A vs {w:.3} A",
                            options.fault_r_ohm,
                            i.norm()
                        ));
                    }
                }
                if options.fault_r_ohm < 1e-6 {
                    let pick = if case == FaultCase::Max { f64::max } else { f64::min };
                    let ik = want.iter().copied().reduce(pick).unwrap();
                    let e = worst.entry((node, kind)).or_insert(ik);
                    *e = pick(*e, ik);
                }
            }
            for ((node, kind), ik) in worst {
                let row = table.row(node, FaultKind::parse(kind).unwrap()).unwrap();
                if ((table.ik[row] - ik) / ik).abs() > 1e-6 {
                    failed.push(format!(
                        "{name} {key} node {node} {kind}: table {} A vs {ik} A",
                        table.ik[row]
                    ));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} deviations:\n{}", failed.len(), failed.join("\n"));
}

/// Hosting capacity against bisection over Power Grid Model power flows: capacity within
/// 1e-5 relative (the branch-flow agreement above; a loading-limited capacity moves with the
/// current one to one), the same binding limit and, for loading, the same branch.
#[test]
fn hosting_capacity_agrees_with_power_grid_model() {
    use gridflow::{Direction, HostingOptions};
    let read = |suffix: &str| std::fs::read_to_string(dir().join(format!("hc_mv_lv.{suffix}.json"))).unwrap();
    let grid = Grid::from_pgm_json(&read("input")).unwrap();
    let expected: Value = serde_json::from_str(&read("expected")).unwrap();
    let mut failed = Vec::new();
    for study in expected.as_array().unwrap() {
        let direction = if study["direction"] == "load" { Direction::Load } else { Direction::Generation };
        let options = HostingOptions {
            direction,
            cos_phi: f(&study["cos_phi"]),
            tolerance: 1e-7,
            max_power_w: 5e6,
            ..HostingOptions::default()
        };
        let table = grid.hosting_capacity(&options).unwrap();
        for want in study["nodes"].as_array().unwrap() {
            let node = want["node"].as_u64().unwrap() as gridflow::Id;
            let r = table.row(node).unwrap();
            let p = f(&want["p_w"]);
            let element = want["element"].as_u64().map(|e| e as gridflow::Id);
            if ((table.p_w[r] - p) / p).abs() > 1e-5
                || table.limit[r].as_str() != want["limit"]
                || (table.limit[r].as_str() == "loading" && table.element[r] != element)
            {
                failed.push(format!(
                    "{} cos φ {} node {node}: {:.1} W {} {:?} vs {p:.1} W {} {element:?}",
                    study["direction"],
                    study["cos_phi"],
                    table.p_w[r],
                    table.limit[r].as_str(),
                    table.element[r],
                    want["limit"]
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{} deviations:\n{}", failed.len(), failed.join("\n"));
}

/// Operating envelopes against a Power Grid Model bisection: per forecast step (every load
/// scaled) the import and export envelope of every load node, with its binding limit; once
/// with the loading limit and once with the voltage band alone.
#[test]
fn envelopes_agree_with_power_grid_model() {
    use gridflow::{Batch, EnvelopeOptions, Profile};
    let read = |name: &str| std::fs::read_to_string(dir().join(name)).unwrap();
    let grid = Grid::from_pgm_json(&read("hc_mv_lv.input.json")).unwrap();
    let expected: Value = serde_json::from_str(&read("doe_mv_lv.expected.json")).unwrap();
    let studies = expected["studies"].as_array().unwrap();
    let scales: Vec<f64> = studies[0]["steps"].as_array().unwrap().iter().map(|s| f(&s["scale"])).collect();
    let mut batch = Batch::new(scales.len());
    for load in &grid.model().loads {
        let (gridflow::model::PowerSpec::Total(p), gridflow::model::PowerSpec::Total(q)) = (&load.p, &load.q)
        else {
            panic!("a total power")
        };
        batch = batch.load(
            Profile::new(load.id)
                .p_w(scales.iter().map(|k| p * k).collect())
                .q_var(scales.iter().map(|k| q * k).collect()),
        );
    }
    let nodes: Vec<gridflow::Id> = expected["connections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as gridflow::Id)
        .collect();
    let mut failed = Vec::new();
    for study in studies {
        let loading = study["loading"].as_bool().unwrap();
        let options = EnvelopeOptions {
            nodes: Some(nodes.clone()),
            max_loading: if loading { 1.0 } else { 1e6 },
            tolerance: 1e-7,
            max_power_w: 5e6,
            ..Default::default()
        };
        let t = grid.envelopes(Some(&batch), &options).unwrap();
        for (k, step) in study["steps"].as_array().unwrap().iter().enumerate() {
            for (side, p, limit, element) in [
                ("import", t.import_w[k], t.import_limit[k], t.import_element[k]),
                ("export", t.export_w[k], t.export_limit[k], t.export_element[k]),
            ] {
                let want = &step[side];
                let (pw, element_w) = (f(&want["p_w"]), want["element"].as_u64().map(|e| e as gridflow::Id));
                if (p - pw).abs() > 1e-5 * pw.max(1.0)
                    || limit.as_str() != want["limit"]
                    || element != element_w
                {
                    failed.push(format!(
                        "loading {loading} step {k} {side}: {p:.1} W {} {element:?} vs {pw:.1} W {} {element_w:?}",
                        limit.as_str(),
                        want["limit"]
                    ));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} deviations:\n{}", failed.len(), failed.join("\n"));
}

/// Sensitivities against central differences of Power Grid Model power flows: every phase
/// voltage and branch loading per watt and var at every site, symmetric and asymmetric.
#[test]
fn sensitivities_agree_with_power_grid_model_differences() {
    use gridflow::{SensitivityOptions, Terminal};
    for case in ["hc_mv_lv", "mv_lv_unbalanced"] {
        let grid =
            Grid::from_pgm_json(&std::fs::read_to_string(dir().join(format!("{case}.input.json"))).unwrap())
                .unwrap();
        let expected: Value = serde_json::from_str(
            &std::fs::read_to_string(dir().join(format!("sens_{case}.expected.json"))).unwrap(),
        )
        .unwrap();
        let asym = expected["asymmetric"].as_bool().unwrap();
        let id = |v: &Value| v.as_u64().unwrap() as gridflow::Id;
        let sites: Vec<_> = expected["sites"].as_array().unwrap().iter().map(|s| id(&s["node"])).collect();
        let s = grid.sensitivities(&SensitivityOptions { nodes: Some(sites), ..Default::default() }).unwrap();
        let nodes: Vec<_> = expected["node"].as_array().unwrap().iter().map(id).collect();
        let branches: Vec<_> = expected["branch"].as_array().unwrap().iter().map(id).collect();
        let phases: &[Terminal] = if asym { &Terminal::PHASES } else { &[Terminal::A] };
        let mut worst: f64 = 0.0;
        for (c, site) in expected["sites"].as_array().unwrap().iter().enumerate() {
            for (key, rows) in [
                ("du_dp", s.rows()),
                ("du_dq", s.rows()),
                ("dloading_dp", s.branches()),
                ("dloading_dq", s.branches()),
            ] {
                let want: Vec<f64> = site[key].as_array().unwrap().iter().map(f).collect();
                let got = match key {
                    "du_dp" => &s.du_dp,
                    "du_dq" => &s.du_dq,
                    "dloading_dp" => &s.dloading_dp,
                    _ => &s.dloading_dq,
                };
                let column = &got[c * rows..(c + 1) * rows];
                let scale = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                let pairs: Vec<(f64, f64)> = if key.starts_with("du") {
                    nodes
                        .iter()
                        .flat_map(|&n| phases.iter().map(move |&t| (n, t)))
                        .zip(&want)
                        .filter_map(|((n, t), &w)| Some((column[s.row(n, t)?], w)))
                        .collect()
                } else {
                    branches
                        .iter()
                        .zip(&want)
                        .map(|(&b, &w)| (column[s.branch.iter().position(|&x| x == b).unwrap()], w))
                        .collect()
                };
                for (a, w) in pairs {
                    let e = (a - w).abs() / scale;
                    worst = worst.max(e);
                    assert!(e <= 2e-6, "{case} site {} {key}: {a} vs {w}", site["node"]);
                }
            }
        }
        eprintln!("{case}: largest deviation {worst:.1e} of the column scale");
    }
}

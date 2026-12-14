//! State estimation: exact measurements reproduce the power flow, bad data stands out,
//! unobservable grids are refused, and noisy measurements meet the § 14a accuracy.

// Checks against tolerances: the platform's functions are fine here.
#![allow(clippy::disallowed_methods)]

mod common;

use gridflow::model::{Measurement, Model};
use gridflow::units::{a, v, var, w};
use gridflow::{ElementKind, Error, Grid, Options, Quantity, Side, Solution, Symmetry, Terminal};

/// A four-wire LV feeder behind a 10 kV/0.4 kV Dyn5 transformer: five 120 m segments,
/// unbalanced single-phase loads, a three-phase load, a delta load and a PV generator.
fn feeder() -> Model {
    let line = |id: u32, from: u32, to: u32| {
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "i_rated_a": 250, "matrix": {{"conductors": ["a","b","c","n"],
            "r_ohm": [[0.0254,0.006,0.006,0.006],[0.006,0.0254,0.006,0.006],[0.006,0.006,0.0254,0.006],[0.006,0.006,0.006,0.0254]],
            "x_ohm": [[0.0096,0.0036,0.0036,0.0036],[0.0036,0.0096,0.0036,0.0036],[0.0036,0.0036,0.0096,0.0036],[0.0036,0.0036,0.0036,0.0096]]}}}}"#
        )
    };
    let lines: Vec<String> = (0..5).map(|k| line(30 + k, 2 + k, 3 + k)).collect();
    let nodes: Vec<String> = (2..=7)
        .map(|k| {
            let earth = if k == 2 { r#", "earthing": {"n": {}}"# } else { "" };
            format!(r#"{{"id": {k}, "u_rated_v": 400, "terminals": ["a","b","c","n"]{earth}}}"#)
        })
        .collect();
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 10000}}, {}],
        "sources": [{{"id": 10, "node": 1, "u_ref_pu": 1.01}}],
        "transformers": [{{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
        "lines": [{}],
        "loads": [
          {{"id": 40, "node": 4, "phases": ["b"], "p_w": 4000, "q_var": 800}},
          {{"id": 41, "node": 5, "phases": ["a"], "p_w": 3000, "q_var": 300}},
          {{"id": 42, "node": 6, "p_w": [6000, 2000, 4000], "q_var": [1000, 500, 800]}},
          {{"id": 43, "node": 7, "connection": "delta", "p_w": 9000, "q_var": 2000}},
          {{"id": 44, "node": 3, "phases": ["c"], "p_w": 2500, "q_var": 0, "model": "impedance"}}
        ],
        "generators": [{{"id": 50, "node": 7, "phases": ["c"], "p_w": 5000}}]}}"#,
        nodes.join(","),
        lines.join(",")
    );
    serde_json::from_str(&text).unwrap()
}

/// Exact measurements of a solved state: the transformer secondary voltage and every
/// connection's power, numbered from 1000.
fn exact(sol: &Solution, symmetric: bool) -> Vec<Measurement> {
    let mut out = Vec::new();
    let mut id = 1000;
    let mut next = || {
        id += 1;
        id
    };
    if symmetric {
        let u = sol.voltage(2, Terminal::A).unwrap().norm();
        out.push(Measurement::voltage(next(), 2, v(u), v(1.0)));
        let a = sol.appliances();
        for k in 0..a.len() {
            if matches!(a.kind[k], ElementKind::Load | ElementKind::Generator) {
                out.push(Measurement::power(next(), a.id[k], w(a.p[k]), w(10.0)).q(var(a.q[k])));
            }
        }
    } else {
        let vn = sol.voltage(2, Terminal::N).unwrap();
        for t in Terminal::PHASES {
            let u = (sol.voltage(2, t).unwrap() - vn).norm();
            out.push(Measurement::voltage(next(), 2, v(u), v(1.0)).terminal(t));
        }
        let c = sol.connections();
        for k in 0..c.len() {
            if matches!(c.kind[k], ElementKind::Load | ElementKind::Generator) {
                out.push(
                    Measurement::power(next(), c.id[k], w(c.p[k]), w(10.0))
                        .q(var(c.q[k]))
                        .terminal(c.terminal[k]),
                );
            }
        }
    }
    out
}

fn worst_voltage_gap(a: &Solution, b: &Solution) -> f64 {
    let (x, y) = (a.nodes(), b.nodes());
    assert_eq!(x.len(), y.len());
    (0..x.len()).map(|k| (x.voltage[k] - y.voltage[k]).norm() / x.base[k]).fold(0.0, f64::max)
}

fn with(model: &Model, measurements: Vec<Measurement>) -> Grid {
    Grid::new(Model { measurements, ..model.clone() }).unwrap()
}

#[test]
fn exact_measurements_reproduce_the_power_flow() {
    // The feeder, and the feeder with a second, weaker source at its end.
    let mut two = feeder();
    let mut second = two.sources[0].clone();
    (second.id, second.node, second.u_ref_pu, second.sk) = (11, 7, 0.98, gridflow::units::VoltAmperes(2e6));
    two.sources.push(second);
    for (model, symmetry) in [
        (feeder(), Symmetry::Symmetric),
        (feeder(), Symmetry::Asymmetric),
        (two.clone(), Symmetry::Symmetric),
        (two, Symmetry::Asymmetric),
    ] {
        let options = Options { symmetry, tolerance: 1e-10, ..Options::default() };
        let pf = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
        let mut ms = exact(&pf, symmetry == Symmetry::Symmetric);
        if model.sources.len() > 1 {
            // One voltage measurement cannot tell two source voltages apart.
            let err = with(&model, ms.clone()).estimate(&options).unwrap_err();
            assert!(matches!(&err, Error::NotObservable { message } if message.contains("11")), "{err}");
            // The power of the second source settles it.
            let a = pf.appliances();
            let k = (0..a.len()).find(|&k| a.id[k] == 11).unwrap();
            ms.push(Measurement::power(1999, 11, w(a.p[k]), w(10.0)).q(var(a.q[k])));
        }
        let grid = with(&model, ms);
        let est = grid.estimate(&options).unwrap();
        let sol = est.solution();
        common::check(&grid, sol);
        assert_eq!(sol.method(), gridflow::SolveMethod::Wls);
        let gap = worst_voltage_gap(&pf, sol);
        assert!(gap < 1e-7, "{symmetry:?}: voltages differ by {gap} pu");
        let m = est.measurements();
        let worst = (0..m.len()).map(|k| (m.residual[k] / m.sigma[k]).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-4, "{symmetry:?}: residual {worst} σ");
        assert!(est.objective() < 1e-6, "{symmetry:?}: J = {}", est.objective());
        let (bp, bs) = (pf.branches(), sol.branches());
        for k in 0..bp.len() {
            assert!(
                (bp.p_from[k] - bs.p_from[k]).abs() < 1e-3 * bp.p_from[k].abs().max(1.0),
                "branch {}",
                bp.id[k]
            );
        }
    }
}

#[test]
fn branch_and_current_measurements_are_consistent_with_the_tables() {
    let model = feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, tolerance: 1e-10, ..Options::default() };
    let pf = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    let mut ms = exact(&pf, false);
    let b = pf.branches();
    let k = (0..b.len()).find(|&k| b.id[k] == 20).unwrap();
    ms.push(Measurement::power(2001, 20, w(b.p_to[k]), w(50.0)).q(var(b.q_to[k])).side(Side::To));
    let c = pf.conductors();
    let r = (0..c.len())
        .find(|&r| c.id[r] == 31 && c.side[r] == Side::From && c.terminal[r] == Terminal::B)
        .unwrap();
    ms.push(
        Measurement::current(2002, 31, a(c.current[r].norm()), a(0.5)).side(Side::From).terminal(Terminal::B),
    );
    let r = (0..c.len())
        .find(|&r| c.id[r] == 31 && c.side[r] == Side::From && c.terminal[r] == Terminal::N)
        .unwrap();
    ms.push(
        Measurement::current(2003, 31, a(c.current[r].norm()), a(0.5)).side(Side::From).terminal(Terminal::N),
    );
    let est = with(&model, ms).estimate(&options).unwrap();
    let m = est.measurements();
    for k in 0..m.len() {
        assert!(
            (m.residual[k] / m.sigma[k]).abs() < 1e-4,
            "measurement {} {}: {}",
            m.id[k],
            m.quantity[k],
            m.residual[k]
        );
    }
}

#[test]
fn smart_meters_and_pseudo_measurements_estimate_the_feeder() {
    let model = feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let pf = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    // The secondary voltage and the three-phase load metered; the rest from schedules that
    // are 30 % off.
    let mut ms: Vec<Measurement> =
        exact(&pf, false).into_iter().filter(|m| matches!(m, Measurement::Voltage { .. })).collect();
    let c = pf.connections();
    for k in (0..c.len()).filter(|&k| c.id[k] == 42) {
        ms.push(
            Measurement::power(900 + k as i64, 42, w(c.p[k]), w(20.0)).q(var(c.q[k])).terminal(c.terminal[k]),
        );
    }
    let mut wrong = model.clone();
    for l in &mut wrong.loads {
        if l.id != 42 {
            l.p = gridflow::model::PowerSpec::Total(l.p.total() * 1.3);
        }
    }
    let est = with(&wrong, ms).estimate(&options).unwrap();
    let gap = worst_voltage_gap(&pf, est.solution());
    assert!(gap < 0.02, "estimate {gap} pu off");
    assert!(est.degrees_of_freedom() > 0);
}

#[test]
fn a_falsified_measurement_has_the_largest_normalized_residual() {
    let model = feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let pf = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    let mut ms = exact(&pf, false);
    // Redundancy: the transformer flow and a voltage at the feeder end.
    let b = pf.branches();
    let k = (0..b.len()).find(|&k| b.id[k] == 20).unwrap();
    ms.push(Measurement::power(2001, 20, w(b.p_to[k]), w(200.0)).q(var(b.q_to[k])).side(Side::To));
    let vn = pf.voltage(7, Terminal::N).unwrap();
    for (i, t) in Terminal::PHASES.into_iter().enumerate() {
        let u = (pf.voltage(7, t).unwrap() - vn).norm();
        ms.push(Measurement::voltage(2002 + i as i64, 7, v(u), v(1.0)).terminal(t));
    }
    // Falsify load 42's phase-a power (σ = 10 W) by 20 and by 300 standard deviations: the
    // largest normalized residual points to it, and the larger error exceeds 3.
    let bad = ms
        .iter()
        .position(|m| matches!(m, Measurement::Power { element: 42, terminal: Some(Terminal::A), .. }))
        .unwrap();
    let bad_id = ms[bad].id();
    for (error, flagged) in [(200.0, false), (3000.0, true)] {
        let mut ms = ms.clone();
        if let Measurement::Power { p, .. } = &mut ms[bad] {
            p.0 += error;
        }
        let est = with(&model, ms).estimate(&options).unwrap();
        let m = est.measurements();
        let worst = m.worst().unwrap();
        assert_eq!((m.id[worst], m.quantity[worst]), (bad_id, Quantity::P), "{error} W: {m:?}");
        assert!(!flagged || m.normalized[worst].abs() > 3.0, "{error} W: {}", m.normalized[worst]);
    }
}

#[test]
fn without_a_voltage_measurement_the_grid_is_not_observable() {
    let model = feeder();
    let pf = Grid::new(model.clone()).unwrap().solve(&Options::default()).unwrap();
    let ms: Vec<Measurement> =
        exact(&pf, false).into_iter().filter(|m| !matches!(m, Measurement::Voltage { .. })).collect();
    let err = with(&model, ms).estimate(&Options::default()).unwrap_err();
    assert!(matches!(err, Error::NotObservable { .. }), "{err}");
    assert_eq!(err.kind(), "not_observable");
    assert!(err.to_string().contains("measure the voltage"), "{err}");
}

/// Seeded xorshift64* with Box–Muller normals.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// A radial four-wire LV feeder: 400 kVA Dyn5, twenty 30 m NAYY 4×150 segments, two
/// three-phase households per node scheduled at their mean (0.5 kW per phase).
fn household_feeder() -> Model {
    let k = 0.25; // 30 m of the 120 m matrix
    let line = |id: u32, from: u32, to: u32| {
        let (r, rm, x, xm) = (0.0254 * k, 0.006 * k, 0.0096 * k, 0.0036 * k);
        format!(
            r#"{{"id": {id}, "from": {from}, "to": {to}, "i_rated_a": 275, "matrix": {{"conductors": ["a","b","c","n"],
            "r_ohm": [[{r},{rm},{rm},{rm}],[{rm},{r},{rm},{rm}],[{rm},{rm},{r},{rm}],[{rm},{rm},{rm},{r}]],
            "x_ohm": [[{x},{xm},{xm},{xm}],[{xm},{x},{xm},{xm}],[{xm},{xm},{x},{xm}],[{xm},{xm},{xm},{x}]]}}}}"#
        )
    };
    let lines: Vec<String> = (0..20).map(|k| line(100 + k, 2 + k, 3 + k)).collect();
    let nodes: Vec<String> = (2..=22)
        .map(|k| {
            let earth = if k == 2 { r#", "earthing": {"n": {}}"# } else { "" };
            format!(r#"{{"id": {k}, "u_rated_v": 400, "terminals": ["a","b","c","n"]{earth}}}"#)
        })
        .collect();
    let loads: Vec<String> = (0..40)
        .map(|h| {
            format!(
                r#"{{"id": {}, "node": {}, "p_w": [500, 500, 500], "q_var": [165, 165, 165]}}"#,
                200 + h,
                3 + h / 2
            )
        })
        .collect();
    let text = format!(
        r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {}],
        "sources": [{{"id": 90, "node": 1}}],
        "transformers": [{{"id": 91, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
          "uk": 0.06, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}}],
        "lines": [{}], "loads": [{}]}}"#,
        nodes.join(","),
        lines.join(","),
        loads.join(",")
    );
    serde_json::from_str(&text).unwrap()
}

/// The accuracy of the VDE FNN Hinweis "Netzzustandsermittlung" (January 2025, §6, §8): over
/// 1000 time steps of a radial feeder with feeder-head measurements and 15 % smart meters, the
/// 99th percentiles of `f_U = |U_est − U|/U_n` and `f_I = |I_est − I|/I_D` stay within 2 % and
/// 10 %.
#[test]
fn the_estimate_meets_the_fnn_accuracy_with_fifteen_percent_smart_meters() {
    let steps = 1000;
    let model = household_feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // Truth: every household phase draws 0…2 kW, skewed to small values (mean 0.5 kW, nearly
    // four times the German H0 average), cos φ ≈ 0.95.
    let mut batch = gridflow::Batch::new(steps);
    for h in 0..40 {
        let p: Vec<f64> = (0..3 * steps).map(|_| 2000.0 * rng.uniform().powi(3)).collect();
        let q: Vec<f64> = p.iter().map(|p| 0.33 * p).collect();
        batch = batch.load(gridflow::Profile::new(200 + h).p_w(p).q_var(q));
    }
    let truth = Grid::new(model.clone()).unwrap().solve_batch(batch, &options).unwrap();
    assert_eq!(truth.failed(), 0);
    let truths: Vec<Solution> = (0..steps).map(|k| truth.solution(k).unwrap()).collect();

    // Measurements: per phase at the feeder head (U, P, Q, I; 0.2 %), and U, P, Q at every
    // seventh household (6 of 40, 15 %; 0.5 %).
    let metered: Vec<i64> = (0..40).filter(|h| h % 7 == 3).map(|h| 200 + h).collect();
    let mut ms = Vec::new();
    let mut series: Vec<(Vec<f64>, Option<Vec<f64>>)> = Vec::new();
    let mut id = 5000;
    let noisy = |rng: &mut Rng, x: f64, rel: f64| x + rng.normal() * rel * x.abs().max(1.0);
    for t in Terminal::PHASES {
        id += 1;
        ms.push(Measurement::voltage(id, 2, v(230.0), v(0.002 * 230.0)).terminal(t));
        series.push((
            truths
                .iter()
                .map(|s| {
                    noisy(
                        &mut rng,
                        (s.voltage(2, t).unwrap() - s.voltage(2, Terminal::N).unwrap()).norm(),
                        0.002,
                    )
                })
                .collect(),
            None,
        ));
        let row = |s: &Solution| {
            let c = s.conductors();
            (0..c.len()).find(|&r| c.id[r] == 100 && c.side[r] == Side::From && c.terminal[r] == t).unwrap()
        };
        id += 1;
        let (mut p, mut q) = (Vec::new(), Vec::new());
        for s in &truths {
            let c = s.conductors();
            let r = row(s);
            let sp = s.voltage(2, t).unwrap() * c.current[r].conj();
            p.push(noisy(&mut rng, sp.re, 0.002));
            q.push(noisy(&mut rng, sp.im, 0.002));
        }
        ms.push(
            Measurement::power(id, 100, w(10e3), w(0.002 * 30e3)).q(var(3e3)).side(Side::From).terminal(t),
        );
        series.push((p, Some(q)));
        id += 1;
        ms.push(Measurement::current(id, 100, a(50.0), a(0.002 * 150.0)).side(Side::From).terminal(t));
        series.push((
            truths.iter().map(|s| noisy(&mut rng, s.conductors().current[row(s)].norm(), 0.002)).collect(),
            None,
        ));
    }
    for &house in &metered {
        let node = 3 + (house - 200) / 2;
        for t in Terminal::PHASES {
            id += 1;
            ms.push(Measurement::voltage(id, node, v(230.0), v(0.005 * 230.0)).terminal(t));
            series.push((
                truths
                    .iter()
                    .map(|s| {
                        noisy(
                            &mut rng,
                            (s.voltage(node, t).unwrap() - s.voltage(node, Terminal::N).unwrap()).norm(),
                            0.005,
                        )
                    })
                    .collect(),
                None,
            ));
            id += 1;
            ms.push(Measurement::power(id, house, w(500.0), w(10.0)).q(var(165.0)).terminal(t));
            let (mut p, mut q) = (Vec::new(), Vec::new());
            for s in &truths {
                let c = s.connections();
                let r = (0..c.len()).find(|&r| c.id[r] == house && c.terminal[r] == t).unwrap();
                p.push(noisy(&mut rng, c.p[r], 0.005));
                q.push(noisy(&mut rng, c.q[r], 0.005));
            }
            series.push((p, Some(q)));
        }
    }
    let mut batch = gridflow::Batch::new(steps);
    for (m, (value, q)) in ms.iter().zip(series) {
        let mut profile = gridflow::MeasurementProfile::new(m.id(), value);
        if let Some(q) = q {
            profile = profile.q_var(q);
        }
        batch = batch.measurement(profile);
    }
    let grid = with(&model, ms);
    let est = grid.estimate_batch(batch, &options).unwrap();
    assert_eq!(est.failed(), 0, "{:?}", est.error(0));

    // The schedules alone, for comparison.
    let schedule = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    let (mut f_u, mut f_i, mut g_i) = (Vec::new(), Vec::new(), Vec::new());
    for (k, truth) in truths.iter().enumerate() {
        let e = est.solution(k).unwrap();
        let (cs, ct) = (schedule.conductors(), truth.conductors());
        for r in (0..ct.len()).filter(|&r| ct.terminal[r] != Terminal::N && ct.id[r] >= 100) {
            g_i.push((cs.current[r].norm() - ct.current[r].norm()).abs() / 275.0);
        }
        for node in 2..=22 {
            for t in Terminal::PHASES {
                let u = |s: &Solution| {
                    (s.voltage(node, t).unwrap() - s.voltage(node, Terminal::N).unwrap()).norm()
                };
                f_u.push((u(&e) - u(truth)).abs() / 230.0);
            }
        }
        let (ct, ce) = (truth.conductors(), e.conductors());
        for r in (0..ct.len()).filter(|&r| ct.terminal[r] != Terminal::N && ct.id[r] >= 100) {
            f_i.push((ce.current[r].norm() - ct.current[r].norm()).abs() / 275.0);
        }
    }
    let p99 = |mut x: Vec<f64>| {
        x.sort_by(f64::total_cmp);
        x[(0.99 * (x.len() - 1) as f64) as usize]
    };
    let (u99, i99, schedule99) = (p99(f_u), p99(f_i), p99(g_i));
    assert!(
        i99 < 0.5 * schedule99,
        "the estimate ({i99}) is not much better than the schedules ({schedule99})"
    );
    assert!(u99 <= 0.02, "f_U at the 99th percentile: {:.3} %", 100.0 * u99);
    assert!(i99 <= 0.10, "f_I at the 99th percentile: {:.3} %", 100.0 * i99);
    eprintln!(
        "f_U p99 {:.3} %, f_I p99 {:.3} % (schedules {:.3} %)",
        100.0 * u99,
        100.0 * i99,
        100.0 * schedule99
    );
}

#[test]
fn a_batch_estimate_equals_single_estimates_for_any_thread_count() {
    let model = feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let pf = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    let ms = exact(&pf, false);
    let grid = with(&model, ms.clone());
    let scale = [0.9, 1.0, 1.1, 1.2];
    let profiles: Vec<gridflow::MeasurementProfile> = ms
        .iter()
        .map(|m| match *m {
            Measurement::Voltage { id, u, .. } => gridflow::MeasurementProfile::new(id, vec![u.0; 4]),
            Measurement::Power { id, p, q, .. } => {
                gridflow::MeasurementProfile::new(id, scale.iter().map(|s| s * p.0).collect())
                    .q_var(scale.iter().map(|s| s * q.unwrap().0).collect())
            }
            Measurement::Current { id, i, .. } => gridflow::MeasurementProfile::new(id, vec![i.0; 4]),
        })
        .collect();
    let batch = profiles.iter().cloned().fold(gridflow::Batch::new(4), gridflow::Batch::measurement);
    let one = grid.estimate_batch(batch.clone(), &Options { threads: Some(1), ..options }).unwrap();
    let many = grid.estimate_batch(batch, &Options { threads: Some(4), ..options }).unwrap();
    let nodes = one.nodes();
    let projected = many.voltages();
    let loading = many.loadings();
    assert_eq!(loading.id, one.flows().branch_id);
    for (a, b) in loading.loading.iter().zip(&one.flows().loading) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(projected.energized, nodes.energized);
    let expected = nodes.u_neutral_pu();
    assert_eq!(projected.u_neutral_pu.len(), expected.len());
    for (a, b) in projected.u_neutral_pu.iter().zip(expected) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (k, &scale) in scale.iter().enumerate() {
        let single_ms: Vec<Measurement> = ms
            .iter()
            .map(|m| match *m {
                Measurement::Power { id, element, side, terminal, p, q, sigma_p, sigma_q } => {
                    Measurement::Power {
                        id,
                        element,
                        side,
                        terminal,
                        p: w(scale * p.0),
                        q: q.map(|q| var(scale * q.0)),
                        sigma_p,
                        sigma_q,
                    }
                }
                other => other,
            })
            .collect();
        let single = with(&model, single_ms).estimate(&options).unwrap();
        let (a, b) = (one.solution(k).unwrap(), many.solution(k).unwrap());
        assert_eq!(a, b, "scenario {k} depends on the thread count");
        let span = k * nodes.rows()..(k + 1) * nodes.rows();
        assert_eq!(nodes.energized[span], single.solution().nodes().energized);
        assert!(worst_voltage_gap(single.solution(), &a) < 1e-12, "scenario {k}");
        assert!(
            (one.objective(k).unwrap() - single.objective()).abs() <= 1e-9 * single.objective().max(1e-9)
        );
    }
}

/// The example of the state estimation guide.
#[test]
fn docs_estimation_example_runs() -> Result<(), gridflow::Error> {
    let grid = Grid::from_json(include_str!("../examples/measured.json"))?;
    let estimate = grid.estimate(&Options::default())?;
    assert!((estimate.solution().u_pu(3, Terminal::A).unwrap() - 0.9554).abs() < 1e-4);
    let m = estimate.measurements();
    assert_eq!(m.len(), 5);
    assert!(m.normalized.iter().all(|r| r.abs() < 1.0));
    assert_eq!(estimate.degrees_of_freedom(), 4);
    Ok(())
}

#[test]
fn estimate_chunks_preserve_readings_and_failures() {
    use gridflow::{Batch, MeasurementProfile};
    let grid = Grid::from_json(include_str!("../examples/measured.json")).unwrap();
    let options = Options::default();
    let b = Batch::new(5)
        .measurement(MeasurementProfile::new(51, vec![220., 221., 1e15, 219., f64::NAN]))
        .measurement(MeasurementProfile::new(52, vec![94e3; 5]).q_var(vec![20e3, 21e3, 23e3, 19e3, 22e3]));
    let eager = grid.estimate_batch(b.clone(), &options).unwrap();
    assert_eq!(eager.failed(), 1);
    let mut chunks = grid.estimate_batch_chunks(b, &options, 2).unwrap();
    assert_eq!(chunks.len(), 3);
    let expected = eager.voltages();
    let mut seen = 0;
    for (start, part) in chunks.by_ref() {
        assert_eq!(start, seen);
        let v = part.voltages();
        for j in 0..part.len() {
            assert_eq!(part.objective(j), eager.objective(start + j));
            assert_eq!(
                part.error(j).map(ToString::to_string),
                eager.error(start + j).map(ToString::to_string)
            );
        }
        let offset = start * v.rows();
        for (i, u) in v.u_neutral_pu.iter().enumerate() {
            assert_eq!(u.to_bits(), expected.u_neutral_pu[offset + i].to_bits());
        }
        seen += part.len();
    }
    assert_eq!(seen, 5);
    assert_eq!(chunks.len(), 0);
    assert_eq!(grid.estimate_batch_chunks(Batch::new(0), &options, 1).unwrap().len(), 0);
    assert!(grid.estimate_batch_chunks(Batch::new(1), &options, 0).is_err());
}

#[test]
fn estimate_rejects_negative_magnitudes_before_iteration() {
    for id in [51, 53] {
        let grid = Grid::from_json(include_str!("../examples/measured.json")).unwrap();
        let b = gridflow::Batch::new(3).measurement(gridflow::MeasurementProfile::new(id, vec![1., 0., -1.]));
        let o = Options::default();
        assert!(matches!(grid.estimate_batch(b.clone(), &o), Err(gridflow::Error::Invalid(_))));
        assert!(matches!(grid.estimate_batch_chunks(b, &o, 1), Err(gridflow::Error::Invalid(_))));
    }
}

#[test]
fn phase_specific_profiles_survive_selection() {
    use gridflow::{Batch, MeasurementProfile};
    let model = feeder();
    let options = Options { symmetry: Symmetry::Asymmetric, ..Options::default() };
    let truth = Grid::new(model.clone()).unwrap().solve(&options).unwrap();
    let mut sensors = exact(&truth, false);
    for m in &mut sensors[..3] {
        if let Measurement::Voltage { id, .. } = m {
            *id = 1001;
        }
    }
    let grid = with(&model, sensors);
    let b = Batch::new(3)
        .measurement(MeasurementProfile::new(1001, vec![229., 230., 231.]).terminal(Terminal::A))
        .measurement(MeasurementProfile::new(1001, vec![233., 230., 227.]).terminal(Terminal::B));
    let single = b.scenario(2);
    assert_eq!(single.measurements()[1].terminal, Some(Terminal::B));
    assert_eq!(single.measurements()[1].value, [227.]);
    let e = grid.estimate_batch(b.clone(), &options).unwrap();
    assert_eq!(e.failed(), 0);
    for (start, part) in grid.estimate_batch_chunks(b, &options, 2).unwrap() {
        for k in 0..part.len() {
            assert_eq!(part.objective(k), e.objective(start + k));
            assert_eq!(
                part.solution(k).unwrap().nodes().voltage,
                e.solution(start + k).unwrap().nodes().voltage
            );
        }
    }
}

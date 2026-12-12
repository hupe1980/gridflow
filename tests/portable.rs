//! The same bits on every platform: calculations that reach every elementary function the crate
//! uses give stored results, natively and in WebAssembly (`just wasm`). A changed digest after a
//! change of method is expected; update it from the message. A digest that differs between two
//! platforms is a bug.

use gridflow::model::Model;
use gridflow::{Grid, Method, Options, ShortCircuitOptions, Symmetry};

/// FNV-1a over the bits of every value (Fowler, Noll & Vo 1991).
fn digest(values: impl IntoIterator<Item = f64>) -> u64 {
    values
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3))
}

fn check(name: &str, values: &[f64], expected: u64) {
    let found = digest(values.iter().copied());
    assert_eq!(
        found,
        expected,
        "{name}: digest {found:#018x}; first values {:?}",
        &values[..values.len().min(4)]
    );
}

fn pgm(name: &str) -> Grid {
    let text = match name {
        "mv_lv_unbalanced" => include_str!("data/oracle/mv_lv_unbalanced.input.json"),
        "sc_mv_lv" => include_str!("data/oracle/sc_mv_lv.input.json"),
        "se_asym" => include_str!("data/oracle/se_asym.input.json"),
        _ => unreachable!(),
    };
    Grid::from_pgm_json(text).unwrap()
}

/// Taps with angles and ideal phase shifters: sine, cosine, arctangent and arcsine on import,
/// polar transformer ratios in the solve.
#[test]
fn pandapower_phase_shifters() {
    let tables: serde_json::Value =
        serde_json::from_str(include_str!("data/pandapower/phase_shifters.json")).unwrap();
    let mut net = serde_json::json!({"f_hz": 50.0, "format_version": "3.1.0"});
    for (name, table) in tables.as_object().unwrap().iter().filter(|(n, _)| *n != "options") {
        net[name] =
            serde_json::json!({"_class": "DataFrame", "_object": table.to_string(), "orient": "split"});
    }
    let file = serde_json::json!({"_class": "pandapowerNet", "_object": net}).to_string();
    let grid = Grid::from_pandapower_json(&file).unwrap();
    let s = grid.solve(&Options::default()).unwrap();
    check("phase shifters", &[s.nodes().u(), s.nodes().angle()].concat(), 0x9b22_9417_0500_a89c);
}

/// Dyn5 transformers, unbalanced constant-current and constant-impedance loads, by fixed point
/// and by Newton: phasors of three phases, voltage-dependent powers.
#[test]
fn unbalanced_by_both_methods() {
    let grid = pgm("mv_lv_unbalanced");
    let mut values = Vec::new();
    for method in [Method::FixedPoint, Method::Newton] {
        let options = Options { symmetry: Symmetry::Asymmetric, method, ..Options::default() };
        let s = grid.solve(&options).unwrap();
        values.extend(s.nodes().u());
        values.extend(s.nodes().angle());
        values.extend(s.branches().losses());
    }
    check("unbalanced", &values, 0xa1c8_6e50_e7e8_89a6);
}

/// IEC 60909: peak and thermal currents (exponential, logarithm).
#[test]
fn short_circuit_peaks() {
    let options = ShortCircuitOptions { duration_s: 0.5, ..ShortCircuitOptions::default() };
    let t = pgm("sc_mv_lv").short_circuit(&options).unwrap();
    check("short circuit", &[t.ik, t.ip, t.ith, t.rk, t.xk].concat(), 0x0c4f_15a2_8fb2_4464);
}

/// State estimation from magnitudes and powers.
#[test]
fn estimation() {
    let est = pgm("se_asym").estimate(&Options::default()).unwrap();
    check(
        "estimation",
        &[est.solution().nodes().u(), est.solution().nodes().angle()].concat(),
        0xf15b_042e_d4dc_eec3,
    );
}

/// Top-oil and hot-spot temperatures and ageing of normal and upgraded paper over a day
/// (exponentials, powers).
#[test]
fn thermal_ageing() {
    let mut values = Vec::new();
    for upgraded in [false, true] {
        let mut model: Model = serde_json::from_str(
            r#"{"nodes": [{"id": 1, "u_rated_v": 20000}, {"id": 2, "u_rated_v": 400}],
            "sources": [{"id": 10, "node": 1}],
            "transformers": [{"id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
              "uk": 0.04, "pk_w": 4600, "i0": 0.003, "p0_w": 600, "winding_from": "d", "winding_to": "yn",
              "clock": 5, "thermal": {}}],
            "loads": [{"id": 40, "node": 2, "p_w": 520000, "q_var": 90000}]}"#,
        )
        .unwrap();
        if let Some(t) = model.transformers[0].thermal.as_mut() {
            t.upgraded_paper = upgraded;
        }
        let mut sim = Grid::new(model).unwrap().simulation(&Options::default()).unwrap();
        sim.set_ambient(25.0);
        for _ in 0..24 {
            let step = sim.step(3600.0, &gridflow::Batch::new(1)).unwrap();
            let t = &step.temperatures;
            values.extend([t.top_oil_c[0], t.hot_spot_c[0], t.ageing_rate[0], t.loss_of_life_h[0]]);
        }
    }
    check("thermal", &values, 0xac62_1602_d5c0_2f1e);
}

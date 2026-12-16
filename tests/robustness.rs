//! Truncated and mutated inputs never panic: every outcome is a value.

#[cfg(feature = "cim")]
mod common;

use gridflow::{Grid, Options};
use std::path::PathBuf;

/// A small deterministic generator (`SplitMix64`; Steele, Lea & Flood 2014).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn exercise(text: &str) {
    for grid in [Grid::from_json(text), Grid::from_pgm_json(text)].into_iter().flatten() {
        let options = Options { max_iterations: Some(30), ..Options::default() };
        let _ = grid.solve(&options);
        let _ = grid.solve(&options.symmetry(gridflow::Symmetry::Asymmetric));
    }
}

#[test]
fn truncated_and_mutated_inputs_never_panic() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/oracle");
    let mut corpus: Vec<String> = vec![include_str!("../examples/feeder.json").to_string()];
    for name in ["trafo_dyn5.input.json", "asym_lines.input.json", "mv_mesh.input.json"] {
        corpus.push(std::fs::read_to_string(dir.join(name)).unwrap());
    }
    let mut rng = Rng(7);
    let replacements = ["0", "-1", "1e308", "null", "\"inf\"", "[]", "{}", "\"a\"", "true", "2", "\u{1b}"];
    for text in &corpus {
        for _ in 0..60 {
            let cut = rng.below(text.len());
            exercise(text.get(..cut).unwrap_or(""));
        }
        for _ in 0..200 {
            // Replace a number or token near a random position.
            let mut bytes = text.clone();
            let at = rng.below(bytes.len());
            let end = (at + 1 + rng.below(6)).min(bytes.len());
            if bytes.is_char_boundary(at) && bytes.is_char_boundary(end) {
                bytes.replace_range(at..end, replacements[rng.below(replacements.len())]);
                exercise(&bytes);
            }
        }
    }
}

/// A MATPOWER case with every branch kind, truncated and mutated: a grid or an error.
#[test]
fn mutated_matpower_cases_never_panic() {
    let case = "mpc.version = '2';\nmpc.baseMVA = 100;\nmpc.bus = [\n1 3 0 0 0 0 1 1 0 110 1 1.1 0.9;\n\
                2 2 20 5 0 0 1 1 0 110 1 1.1 0.9;\n3 1 60 25 0 12 1 1 0 20 1 1.1 0.9;\n];\n\
                mpc.gen = [1 0 0 Inf -Inf 1.03 100 1 300 0; 2 40 0 50 -50 1.01 100 1 300 0];\n\
                mpc.branch = [1 2 0.02 0.08 0.06 120 120 120 0 0 1 -360 360;\n\
                2 3 0.005 0.12 0.04 80 80 80 0.975 -4.5 1 -360 360];\nmpc.bus_name = {'a'; 'b'; 'c'};\n";
    let mut rng = Rng(11);
    let replacements =
        ["0", "-1", "4", "1e308", "NaN", "Inf", "[", "]", ";", "'", "%", "...", "\u{1b}", "99"];
    let options = Options { max_iterations: Some(30), ..Options::default() };
    for _ in 0..200 {
        let cut = rng.below(case.len());
        if let Ok(grid) = Grid::from_matpower(case.get(..cut).unwrap_or("")) {
            let _ = grid.solve(&options);
        }
    }
    for _ in 0..1000 {
        let mut text = case.to_string();
        let at = rng.below(text.len());
        let end = (at + 1 + rng.below(4)).min(text.len());
        text.replace_range(at..end, replacements[rng.below(replacements.len())]);
        if let Ok(grid) = Grid::from_matpower(&text) {
            let _ = grid.solve(&options);
        }
    }
}

/// A CGMES model with a line, a tapped transformer, a phase shifter and a ZIP load, truncated
/// and mutated: a grid or an error.
#[cfg(feature = "cim")]
#[test]
fn mutated_cgmes_models_never_panic() {
    use common::cgmes::{Doc, End, V};
    let mut d = Doc::default();
    let a = d.node("A", 110.0);
    let b = d.node("B", 110.0);
    let c = d.node("C", 20.0);
    d.slack(&a, 113.0);
    d.line(&a, &b, 2.0, 8.0, 50e-6);
    d.load(&b, 5.0, 2.0, [0.5, 0.2, 0.3]);
    let (_, ends) = d.transformer(&[
        End { node: &b, u: 115.0, s: 25.0, z: (0.8, 20.0), y: (2e-6, -1.5e-5), clock: 0, connection: "D" },
        End { node: &c, u: 21.0, s: 25.0, z: (0.01, 0.2), y: (0.0, 0.0), clock: 5, connection: "Yn" },
    ]);
    d.add(
        "PhaseTapChangerAsymmetrical",
        "shifter",
        &[
            ("PhaseTapChanger.TransformerEnd", V::R(&ends[0])),
            ("TapChanger.neutralStep", V::N(0.0)),
            ("TapChanger.lowStep", V::N(-12.0)),
            ("TapChanger.highStep", V::N(12.0)),
            ("TapChanger.step", V::N(7.0)),
            ("PhaseTapChangerNonLinear.voltageStepIncrement", V::N(1.5)),
            ("PhaseTapChangerAsymmetrical.windingConnectionAngle", V::N(60.0)),
        ],
    );
    let model = d.text();
    let mut rng = Rng(13);
    let replacements = ["0", "-1", "1e308", "NaN", "INF", "<", ">", "\"", "#_", "&amp;", "\u{1b}", "true"];
    let options = Options { max_iterations: Some(30), ..Options::default() };
    for _ in 0..100 {
        let cut = rng.below(model.len());
        if let Ok(grid) = Grid::from_cgmes(&[model.get(..cut).unwrap_or("")]) {
            let _ = grid.solve(&options);
        }
    }
    for _ in 0..600 {
        let mut text = model.clone();
        let mut at = rng.below(text.len());
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        let mut end = (at + 1 + rng.below(4)).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        text.replace_range(at..end, replacements[rng.below(replacements.len())]);
        if let Ok(grid) = Grid::from_cgmes(&[&text]) {
            let _ = grid.solve(&options);
        }
    }
}

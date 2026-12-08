//! Truncated and mutated inputs never panic: every outcome is a value.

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

//! Taps and held-out voltages on a recorded feeder: a week of the SoCal 28-Bus dataset (Xie et
//! al. 2025, arXiv 2504.06588, CC BY 4.0; `tests/data/socal`). Every figure the verification guide
//! gives for it is asserted here. The true taps are unknown: these are estimates.

use gridflow::{Batch, Estimation, Grid, MeasurementProfile, Options, TapSelection, Terminal};
use std::collections::HashMap;
use std::ops::Range;

const FEEDER: &str = include_str!("data/socal/feeder.json");
const WEEK: &str = include_str!("data/socal/week.csv");
/// Service meters and their 480 V buses.
const SERVICES: [(i64, i64); 5] = [(3, 1106), (7, 1118), (9, 1082), (11, 1069), (13, 1097)];
/// The taps come from the first two days, the errors from the other five.
const FIT: Range<usize> = 0..192;
const TEST: Range<usize> = 192..672;

/// The columns of the steps in which every meter was read.
fn week(steps: Range<usize>) -> (HashMap<&'static str, Vec<f64>>, usize) {
    let mut lines = WEEK.lines();
    let names: Vec<&str> = lines.next().unwrap().split(',').skip(1).collect();
    let rows: Vec<Vec<f64>> = lines
        .skip(steps.start)
        .take(steps.len())
        .filter_map(|line| line.split(',').skip(1).map(|x| x.parse().ok()).collect())
        .collect();
    let columns = names.iter().enumerate().map(|(j, &n)| (n, rows.iter().map(|r| r[j]).collect())).collect();
    (columns, rows.len())
}

fn batch(steps: Range<usize>) -> Batch {
    let (columns, n) = week(steps);
    let mut batch = Batch::new(n);
    for (t, pair, phase) in [(Terminal::A, "ab", "a"), (Terminal::B, "bc", "b"), (Terminal::C, "ca", "c")] {
        let column = |name: String| columns[name.as_str()].clone();
        batch = batch.measurement(MeasurementProfile::new(50, column(format!("u1034_{pair}"))).terminal(t));
        for (meter, bus) in SERVICES {
            let u = MeasurementProfile::new(500 + meter, column(format!("u{bus}_{phase}")));
            let mut s = MeasurementProfile::new(400 + meter, column(format!("p{bus}_{phase}")));
            s.q_var = Some(column(format!("q{bus}_{phase}")));
            batch = batch.measurement(u.terminal(t)).measurement(s.terminal(t));
        }
    }
    batch
}

fn taps(grid: &Grid, steps: Range<usize>) -> gridflow::TapTable {
    let settings = Estimation::default().taps(TapSelection::All);
    let result = grid.estimate_batch_with(batch(steps), &settings, &Options::default()).unwrap();
    result.estimated_taps().clone()
}

/// Count, mean absolute, root mean square and largest error over days 3 to 7, each set of
/// meters held out in turn.
fn errors(grid: &Grid, sets: &[Vec<i64>]) -> (usize, [f64; 3]) {
    let (mut n, mut total, mut square, mut most) = (0, 0.0, 0.0, 0.0f64);
    for held in sets {
        let settings = Estimation::default().held_out(held.clone());
        let result = grid.estimate_batch_with(batch(TEST), &settings, &Options::default()).unwrap();
        for k in 0..result.len() {
            let e = result.held_out(k).unwrap();
            n += e.count;
            total += e.count as f64 * e.mean_abs_v;
            square += e.count as f64 * e.rms_v * e.rms_v;
            most = most.max(e.max_abs_v);
        }
    }
    (n, [total / n as f64, (square / n as f64).sqrt(), most])
}

#[test]
fn a_recorded_week_gives_the_published_taps_and_errors() {
    let grid = Grid::from_json(FEEDER).unwrap();
    assert_eq!((week(FIT).1, week(TEST).1), (192, 476), "four steps lack a reading");

    let fit = taps(&grid, FIT);
    let again = taps(&grid, TEST);
    assert_eq!(fit.id, [103, 107, 109, 111, 113]);
    for table in [&fit, &again] {
        assert!(table.observable.iter().all(|&o| o));
        assert_eq!(table.position, [0, -1, 0, -1, -2]);
    }
    for (k, published) in [0.24, -1.06, 0.17, -0.97, -1.88].into_iter().enumerate() {
        assert!((fit.estimated[k] - published).abs() < 0.006, "{}: {}", fit.id[k], fit.estimated[k]);
        assert!((fit.estimated[k] - again.estimated[k]).abs() < 0.01, "the two periods agree");
        assert!(fit.sigma[k] < 0.015);
    }

    let set = grid.at_taps(&fit).unwrap();
    let all = [SERVICES.map(|(m, _)| 500 + m).to_vec()];
    let each = SERVICES.map(|(m, _)| vec![500 + m]);
    for (what, grid, sets, published) in [
        ("given taps, all", &grid, &all[..], [6.24, 7.81, 16.12]),
        ("given taps, one", &grid, &each[..], [6.47, 7.12, 12.38]),
        ("estimated taps, all", &set, &all[..], [0.96, 1.12, 4.18]),
        ("estimated taps, one", &set, &each[..], [0.79, 0.93, 2.03]),
    ] {
        let (n, found) = errors(grid, sets);
        assert_eq!(n, 7140, "{what}");
        for (f, p) in found.into_iter().zip(published) {
            assert!((f - p).abs() < 0.006, "{what}: {found:?}, published {published:?}");
        }
    }
}

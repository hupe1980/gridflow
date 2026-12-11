//! Distances along the grid: the shortest way over closed lines with a known length (Dijkstra
//! 1959, Numer. Math. 1).

use crate::Grid;
use crate::error::Error;
use crate::hosting::site_problems;
use crate::model::Id;
use crate::units::Meters;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// A distance in the queue, ordered by value.
#[derive(PartialEq)]
struct Reach(f64, usize);

impl Eq for Reach {}

impl Ord for Reach {
    fn cmp(&self, other: &Reach) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

impl PartialOrd for Reach {
    fn partial_cmp(&self, other: &Reach) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

pub(crate) fn distances(grid: &Grid, from: Option<Id>) -> Result<Vec<Option<Meters>>, Error> {
    let model = grid.model();
    let problems = site_problems(model, from.as_ref().map(std::slice::from_ref), None);
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    let index: HashMap<Id, usize> = model.nodes.iter().enumerate().map(|(k, n)| (n.id, k)).collect();
    let starts: Vec<Id> = match from {
        Some(id) => vec![id],
        None => model.sources.iter().filter(|s| s.status).map(|s| s.node).collect(),
    };
    let mut ways: Vec<Vec<(usize, f64)>> = vec![Vec::new(); model.nodes.len()];
    let mut connect = |a: Id, b: Id, length: f64| {
        if let (Some(&a), Some(&b)) = (index.get(&a), index.get(&b)) {
            ways[a].push((b, length));
            ways[b].push((a, length));
        }
    };
    for l in model.lines.iter().filter(|l| l.from_status && l.to_status) {
        if let Some(length) = l.length {
            connect(l.from, l.to, length.0);
        }
    }
    for l in model.links.iter().filter(|l| l.from_status && l.to_status) {
        connect(l.from, l.to, 0.0);
    }
    for t in model.transformers.iter().filter(|t| t.from_status && t.to_status) {
        connect(t.from, t.to, 0.0);
    }

    let mut best = vec![f64::INFINITY; ways.len()];
    let mut queue = BinaryHeap::new();
    for &s in starts.iter().filter_map(|id| index.get(id)) {
        best[s] = 0.0;
        queue.push(Reverse(Reach(0.0, s)));
    }
    while let Some(Reverse(Reach(d, a))) = queue.pop() {
        if d > best[a] {
            continue;
        }
        for &(b, length) in &ways[a] {
            let reached = d + length;
            if reached < best[b] {
                best[b] = reached;
                queue.push(Reverse(Reach(reached, b)));
            }
        }
    }
    Ok(best.into_iter().map(|d| d.is_finite().then_some(Meters(d))).collect())
}

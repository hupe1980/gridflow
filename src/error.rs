//! Errors: what went wrong, where, and how to fix it.
//!
//! Loading reports every problem of a grid at once ([`Error::Invalid`]); solving reports every
//! attempt that failed ([`Error::NotConverged`]). Text taken from the input is shown with
//! control characters escaped, so an error message cannot rewrite a terminal.

use crate::model::{ElementKind, Id, Terminal};
use core::fmt;

/// Everything that can go wrong when loading or solving a grid.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The input is not well-formed (JSON syntax, wrong types, unknown fields).
    Parse {
        /// The input format: `gridflow`, `power-grid-model`, `pandapower` or `SimBench`.
        format: &'static str,
        /// What the parser reports.
        message: String,
    },
    /// The input is larger than a configured limit.
    Limit {
        /// What was counted: `bytes`, `elements`, `scenarios` or `sensitivity entries`.
        what: &'static str,
        /// The limit.
        limit: u64,
        /// The size found (or a lower bound of it).
        actual: u64,
    },
    /// The input uses something gridflow does not model.
    Unsupported {
        /// What it is, by name.
        what: String,
    },
    /// The grid has problems; all of them are listed.
    Invalid(Vec<Problem>),
    /// A pandapower or SimBench network has elements or values gridflow cannot represent; all
    /// of them are listed.
    Import {
        /// The input format: `pandapower` or `SimBench`.
        format: &'static str,
        /// Every element and value, by table and index.
        problems: Vec<ImportProblem>,
    },
    /// No method reached the tolerance.
    NotConverged(Box<NotConverged>),
    /// The measurements do not determine the state of the grid.
    NotObservable {
        /// What is missing, and how to fix it.
        message: String,
    },
    /// Tap regulators did not settle within their search bound.
    Regulation {
        /// The regulators still moving.
        regulators: Vec<crate::model::Id>,
        /// What happened.
        message: String,
    },
}

impl Error {
    /// A stable snake-case name of the kind of error.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Error::Parse { .. } => "parse",
            Error::Limit { .. } => "limit",
            Error::Unsupported { .. } => "unsupported",
            Error::Invalid(_) | Error::Import { .. } => "invalid",
            Error::NotConverged(_) => "not_converged",
            Error::NotObservable { .. } => "not_observable",
            Error::Regulation { .. } => "regulation",
        }
    }

    /// The problems of an [`Error::Invalid`]; empty for other kinds.
    #[must_use]
    pub fn problems(&self) -> &[Problem] {
        match self {
            Error::Invalid(problems) => problems,
            _ => &[],
        }
    }

    pub(crate) fn invalid(problem: Problem) -> Error {
        Error::Invalid(vec![problem])
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Parse { format, message } => {
                write!(f, "cannot read {format} input: {}", Escaped(message))
            }
            Error::Limit { what, limit, actual } => {
                let fix = if *what == "sensitivity entries" {
                    "choose fewer nodes or transformers"
                } else {
                    "raise it with Limits"
                };
                write!(f, "input has {actual} {what}, more than the limit of {limit}; {fix}")
            }
            Error::Unsupported { what } => write!(f, "not supported: {}", Escaped(what)),
            Error::Invalid(problems) => {
                let n = problems.len();
                write!(f, "the grid has {n} problem{}:", if n == 1 { "" } else { "s" })?;
                for p in problems {
                    write!(f, "\n  - {p}")?;
                }
                Ok(())
            }
            Error::Import { format, problems } => {
                write!(f, "the {format} network cannot be converted:")?;
                grouped(problems, f)
            }
            Error::NotConverged(nc) => nc.fmt(f),
            Error::NotObservable { message } => write!(f, "the grid is not observable: {message}"),
            Error::Regulation { regulators, message } => {
                let ids: Vec<String> = regulators.iter().map(ToString::to_string).collect();
                write!(f, "regulators {} did not settle: {message}", ids.join(", "))
            }
        }
    }
}

impl std::error::Error for Error {}

/// One problem of a grid: which element, which field, which rule, and how to fix it.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    /// The kind of element.
    pub element: ElementKind,
    /// Its id (`None` for the grid as a whole).
    pub id: Option<Id>,
    /// The field concerned, as named in gridflow JSON (`None` for the element as a whole).
    pub field: Option<&'static str>,
    /// A stable snake-case code of the rule broken, e.g. `duplicate_id`.
    pub rule: &'static str,
    /// What is wrong.
    pub message: String,
    /// How to fix it.
    pub fix: String,
}

impl Problem {
    pub(crate) fn new(
        element: ElementKind,
        id: Option<Id>,
        field: Option<&'static str>,
        rule: &'static str,
        message: impl Into<String>,
        fix: impl Into<String>,
    ) -> Problem {
        Problem { element, id, field, rule, message: message.into(), fix: fix.into() }
    }
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.element)?;
        if let Some(id) = self.id {
            write!(f, " {id}")?;
        }
        if let Some(field) = self.field {
            write!(f, ", {field}")?;
        }
        write!(f, ": {} [{}]; fix: {}", Escaped(&self.message), self.rule, Escaped(&self.fix))
    }
}

/// One element or value of a foreign network that gridflow cannot represent.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportProblem {
    /// The table, as the format names it.
    pub table: &'static str,
    /// The index of the row in pandapower, its number from 0 in SimBench; `None` for the table
    /// as a whole or an index that is no number.
    pub index: Option<i64>,
    /// The column (`None` for the element as a whole).
    pub field: Option<&'static str>,
    /// A stable snake-case code of the rule broken, e.g. `unsupported_element`.
    pub rule: &'static str,
    /// What is wrong.
    pub message: String,
    /// How to fix it.
    pub fix: String,
}

/// The problems with each table and rule named once, by its first row.
fn grouped(problems: &[ImportProblem], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    const SHOWN: usize = 10;
    let mut groups: Vec<(&ImportProblem, usize)> = Vec::new();
    for p in problems {
        match groups.iter_mut().find(|(first, _)| (first.table, first.rule) == (p.table, p.rule)) {
            Some((_, n)) => *n += 1,
            None => groups.push((p, 1)),
        }
    }
    for (p, n) in groups.iter().take(SHOWN) {
        write!(f, "\n  - {}", Escaped(&p.message))?;
        if *n > 1 {
            write!(f, " (and {} more {} rows)", n - 1, p.table)?;
        }
        write!(f, "; fix: {}", Escaped(&p.fix))?;
    }
    match groups.len().saturating_sub(SHOWN) {
        0 => Ok(()),
        more => write!(f, "\n  - {more} more kinds of problems"),
    }
}

/// A numerical method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SolveMethod {
    /// Fixed point on the admittance matrix (implicit Z-bus), with or without acceleration.
    FixedPoint,
    /// Current-injection Newton–Raphson.
    Newton,
    /// Weighted least squares state estimation (Gauss–Newton).
    Wls,
    /// A short circuit by the equivalent voltage source method (linear, no iterations).
    ShortCircuit,
    /// Voltages given by the caller and evaluated, not solved ([`crate::Grid::check`]).
    Given,
}

impl SolveMethod {
    /// `fixed_point`, `newton`, `wls`, `short_circuit` or `given`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SolveMethod::FixedPoint => "fixed_point",
            SolveMethod::Newton => "newton",
            SolveMethod::Wls => "wls",
            SolveMethod::ShortCircuit => "short_circuit",
            SolveMethod::Given => "given",
        }
    }
}

impl fmt::Display for SolveMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why an attempt stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// The iteration limit was reached.
    IterationLimit,
    /// The residual stopped decreasing.
    Stagnation,
    /// The residual grew beyond any physical voltage.
    Divergence,
    /// An iterate became infinite or NaN.
    NonFinite,
    /// A linear system could not be solved (the network matrix is singular).
    Singular,
    /// Newton's damped steps stopped lowering the mismatch (by less than 1 %, four times in a
    /// row): the iterate sits on a plateau of the mismatch at a non-zero value, where the
    /// Jacobian turns singular, the signature of a grid without an operating point (Iwamoto & Tamura 1981, IEEE TPAS
    /// 100(4); Overbye 1994, IEEE TPWRS 9(3), §II).
    Unsolvable,
}

impl StopReason {
    /// A stable snake-case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            StopReason::IterationLimit => "iteration_limit",
            StopReason::Stagnation => "stagnation",
            StopReason::Divergence => "divergence",
            StopReason::NonFinite => "non_finite",
            StopReason::Singular => "singular",
            StopReason::Unsolvable => "unsolvable",
        }
    }
}

/// One failed attempt of a method.
#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    /// The method.
    pub method: SolveMethod,
    /// Why it stopped.
    pub reason: StopReason,
    /// Iterations done.
    pub iterations: u32,
    /// The last residual: largest voltage change in per unit.
    pub residual: f64,
    /// The node and terminal with the largest change, when known.
    pub worst: Option<(Id, Terminal)>,
    /// Generators at that node that hold its voltage or follow it by Q(U) or P(U).
    pub controls: Vec<Id>,
    /// The largest current mismatch at the last iterate (A) and the node and terminal where it
    /// is: what remains of Kirchhoff's current law. Newton attempts only.
    pub mismatch: Option<(f64, Id, Terminal)>,
    /// Generators at a reactive limit at the last iterate: they no longer hold their voltage.
    /// Newton attempts with reactive limits only.
    pub at_limit: Vec<Id>,
}

/// No method reached the tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct NotConverged {
    /// The tolerance asked for (per unit).
    pub tolerance: f64,
    /// Every attempt, in order.
    pub attempts: Vec<Attempt>,
}

impl fmt::Display for NotConverged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.attempts.iter().all(|a| a.method == SolveMethod::Wls) && !self.attempts.is_empty()
        {
            "state estimate"
        } else {
            "power flow"
        };
        write!(f, "{what} did not converge to {:e} pu", self.tolerance)?;
        for a in &self.attempts {
            write!(
                f,
                "\n  - {}: {} after {} iteration{}, residual {:.3e} pu",
                a.method,
                a.reason.as_str().replace("non_finite", "non-finite").replace('_', " "),
                a.iterations,
                if a.iterations == 1 { "" } else { "s" },
                a.residual
            )?;
            if let Some((node, terminal)) = a.worst {
                write!(f, ", largest at node {node} terminal {terminal}")?;
            }
            if let Some((amperes, node, terminal)) = a.mismatch {
                write!(f, ", mismatch {amperes:.3e} A at node {node} terminal {terminal}")?;
            }
            if !a.controls.is_empty() {
                let ids: Vec<String> = a.controls.iter().map(ToString::to_string).collect();
                write!(
                    f,
                    ", where generator{} {} control{} the voltage",
                    if ids.len() == 1 { "" } else { "s" },
                    ids.join(", "),
                    if ids.len() == 1 { "s" } else { "" }
                )?;
            }
            if !a.at_limit.is_empty() {
                const SHOWN: usize = 5;
                let ids: Vec<String> = a.at_limit.iter().take(SHOWN).map(ToString::to_string).collect();
                let more = a.at_limit.len().saturating_sub(SHOWN);
                let more = if more == 0 { String::new() } else { format!(" and {more} more") };
                let many = if a.at_limit.len() == 1 { "" } else { "s" };
                write!(f, "; at a reactive limit: generator{many} {}{more}", ids.join(", "))?;
            }
        }
        let newton_tried = self.attempts.iter().any(|a| a.method == SolveMethod::Newton);
        if let Some(a) = self.attempts.iter().find(|a| a.reason == StopReason::Unsolvable) {
            let near = a.mismatch.map(|(_, node, _)| format!(" near node {node}")).unwrap_or_default();
            let limits = if a.at_limit.is_empty() { "" } else { ", raise the reactive limits named" };
            return write!(
                f,
                "\n  fix: the grid likely cannot carry this load: the mismatch stops falling where the \
                 Jacobian turns singular, so no operating point is near; reduce the load{limits} or \
                 reinforce the grid{near}"
            );
        }
        if self.attempts.iter().any(|a| !a.controls.is_empty()) {
            if newton_tried {
                return write!(
                    f,
                    "\n  fix: check the set points, reactive limits and characteristics of the named \
                     generators and the loads around them; a lighter scenario shows the voltage profile"
                );
            }
            return write!(
                f,
                "\n  fix: flatten the Q(U) or P(U) characteristic of the named generators (a steeper \
                 slope than the grid can follow does not settle), or use the Newton method"
            );
        }
        let diverged = self.attempts.iter().any(|a| a.reason == StopReason::Divergence);
        if diverged && !newton_tried {
            return write!(
                f,
                "\n  fix: use the Newton method (newton or auto); the fixed point diverges where a \
                 part of the grid is held to earth only weakly (behind an unearthed or delta winding, \
                 by line capacitance alone)"
            );
        }
        write!(
            f,
            "\n  fix: check for overloads (loads far above what the grid can carry), \
             very long lines or wrong units; solve a lighter scenario to see the voltage profile"
        )
    }
}

/// Text from the input, shown with control characters and bidirectional formatting characters
/// escaped: the latter reorder what a terminal shows (Boucher & Anderson 2021, *Trojan Source*,
/// arXiv:2111.00169; Unicode Standard Annex #9, §2).
pub(crate) struct Escaped<'a>(pub &'a str);

/// The explicit bidirectional formatting characters of UAX #9, §2, and the marks.
fn bidirectional(c: char) -> bool {
    matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
}

impl fmt::Display for Escaped<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for c in self.0.chars() {
            if c.is_control() || bidirectional(c) {
                write!(f, "{}", c.escape_unicode())?;
            } else {
                fmt::Write::write_char(f, c)?;
            }
        }
        Ok(())
    }
}

/// `text` with control characters escaped.
pub(crate) fn escape(text: &str) -> String {
    Escaped(text).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_characters_are_escaped() {
        let e = Error::Unsupported { what: "component \u{1b}[2Jevil".into() };
        let text = e.to_string();
        assert!(!text.contains('\u{1b}'));
        assert!(text.contains("\\u{1b}"));
    }

    #[test]
    fn bidirectional_overrides_are_escaped() {
        let e = Error::Unsupported { what: "name \u{202e}gnp.exe".into() };
        let text = e.to_string();
        assert!(!text.contains('\u{202e}'));
        assert!(text.contains("\\u{202e}"));
    }
}

//! The native module `gridflow._native`: the crate behind a typed Python layer.
//!
//! Tables cross as little-endian bytes that the Python layer wraps with `numpy.frombuffer`;
//! no unsafe code and no array crate are needed.
#![forbid(unsafe_code)]

use gridflow::{
    Batch, BatchSolution as RsBatch, ElementKind, Error as RsError, Estimate as RsEstimate, Grid as RsGrid,
    MeasurementProfile, Method, Model, Options, Profile, Side, Solution as RsSolution, SourceProfile,
    Symmetry, Taps, Terminal,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

pyo3::create_exception!(gridflow, Error, PyValueError, "A grid that cannot be loaded or solved.");

fn kind_str(k: ElementKind) -> &'static str {
    k.as_str()
}

/// Convert a crate error into `gridflow.Error` with `kind` and `problems`.
fn to_py(py: Python<'_>, e: &RsError) -> PyErr {
    let err = Error::new_err(e.to_string());
    let value = err.value(py);
    let _ = value.setattr("kind", e.kind());
    let problems = PyList::empty(py);
    for p in e.problems() {
        let d = PyDict::new(py);
        let _ = d.set_item("element", kind_str(p.element));
        let _ = d.set_item("id", p.id);
        let _ = d.set_item("field", p.field);
        let _ = d.set_item("rule", p.rule);
        let _ = d.set_item("message", &p.message);
        let _ = d.set_item("fix", &p.fix);
        let _ = problems.append(d);
    }
    let _ = value.setattr("problems", problems);
    err
}

fn options(
    symmetry: &str,
    method: &str,
    tolerance: f64,
    max_iterations: Option<u32>,
    acceleration: bool,
    threads: Option<usize>,
    taps: &str,
) -> PyResult<Options> {
    let symmetry = match symmetry {
        "auto" => Symmetry::Auto,
        "symmetric" => Symmetry::Symmetric,
        "asymmetric" => Symmetry::Asymmetric,
        other => {
            return Err(PyValueError::new_err(format!(
                "symmetry must be auto, symmetric or asymmetric, not {other:?}"
            )));
        }
    };
    let method = match method {
        "auto" => Method::Auto,
        "fixed_point" => Method::FixedPoint,
        "newton" => Method::Newton,
        other => {
            return Err(PyValueError::new_err(format!(
                "method must be auto, fixed_point or newton, not {other:?}"
            )));
        }
    };
    let taps = match taps {
        "band" => Taps::Band,
        "lowest" => Taps::Lowest,
        "highest" => Taps::Highest,
        "hold" => Taps::Hold,
        other => {
            return Err(PyValueError::new_err(format!(
                "taps must be band, lowest, highest or hold, not {other:?}"
            )));
        }
    };
    Ok(Options {
        symmetry,
        method,
        tolerance,
        max_iterations,
        acceleration,
        threads,
        taps,
        ..Options::default()
    })
}

fn f64_bytes<'py>(py: Python<'py>, values: impl Iterator<Item = f64>) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.flat_map(f64::to_le_bytes).collect();
    PyBytes::new(py, &bytes)
}

fn i64_bytes<'py>(py: Python<'py>, values: impl Iterator<Item = i64>) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.flat_map(i64::to_le_bytes).collect();
    PyBytes::new(py, &bytes)
}

fn bool_bytes<'py>(py: Python<'py>, values: impl Iterator<Item = bool>) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = values.map(u8::from).collect();
    PyBytes::new(py, &bytes)
}

fn complex_bytes<'py>(
    py: Python<'py>,
    values: impl Iterator<Item = gridflow::Complex64>,
) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> =
        values.flat_map(|z| z.re.to_le_bytes().into_iter().chain(z.im.to_le_bytes())).collect();
    PyBytes::new(py, &bytes)
}

fn strs<'py>(py: Python<'py>, values: impl Iterator<Item = &'static str>) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, values)
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect()
}

fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap_or([0; 8]))).collect()
}

type Columns<'py> = Vec<(&'static str, &'static str, Bound<'py, PyAny>)>;

fn table<'py>(py: Python<'py>, s: &RsSolution, name: &str) -> PyResult<Columns<'py>> {
    Ok(match name {
        "nodes" => {
            let t = s.nodes();
            vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x| x.as_str()))?.into_any()),
                ("voltage", "c16", complex_bytes(py, t.voltage.iter().copied()).into_any()),
                ("u", "f8", f64_bytes(py, t.u().into_iter()).into_any()),
                ("u_pu", "f8", f64_bytes(py, t.u_pu().into_iter()).into_any()),
                ("angle", "f8", f64_bytes(py, t.angle().into_iter()).into_any()),
                ("base", "f8", f64_bytes(py, t.base.iter().copied()).into_any()),
                ("energized", "bool", bool_bytes(py, t.energized.iter().copied()).into_any()),
            ]
        }
        "branches" => {
            let t = s.branches();
            vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                ("from", "i8", i64_bytes(py, t.from.iter().copied()).into_any()),
                ("to", "i8", i64_bytes(py, t.to.iter().copied()).into_any()),
                ("p_from", "f8", f64_bytes(py, t.p_from.iter().copied()).into_any()),
                ("q_from", "f8", f64_bytes(py, t.q_from.iter().copied()).into_any()),
                ("p_to", "f8", f64_bytes(py, t.p_to.iter().copied()).into_any()),
                ("q_to", "f8", f64_bytes(py, t.q_to.iter().copied()).into_any()),
                ("i_from", "f8", f64_bytes(py, t.i_from.iter().copied()).into_any()),
                ("i_to", "f8", f64_bytes(py, t.i_to.iter().copied()).into_any()),
                ("loading", "f8", f64_bytes(py, t.loading.iter().map(|l| l.unwrap_or(f64::NAN))).into_any()),
                ("energized", "bool", bool_bytes(py, t.energized.iter().copied()).into_any()),
            ]
        }
        "conductors" => {
            let t = s.conductors();
            vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("side", "str", strs(py, t.side.iter().map(|x: &Side| x.as_str()))?.into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x: &Terminal| x.as_str()))?.into_any()),
                ("current", "c16", complex_bytes(py, t.current.iter().copied()).into_any()),
            ]
        }
        "connections" => {
            let t = s.connections();
            vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x| x.as_str()))?.into_any()),
                ("to", "str", strs(py, t.to.iter().map(|x| x.map_or("earth", |t| t.as_str())))?.into_any()),
                ("p", "f8", f64_bytes(py, t.p.iter().copied()).into_any()),
                ("q", "f8", f64_bytes(py, t.q.iter().copied()).into_any()),
            ]
        }
        "appliances" => {
            let t = s.appliances();
            vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("p", "f8", f64_bytes(py, t.p.iter().copied()).into_any()),
                ("q", "f8", f64_bytes(py, t.q.iter().copied()).into_any()),
                ("energized", "bool", bool_bytes(py, t.energized.iter().copied()).into_any()),
                ("curtailed", "f8", f64_bytes(py, t.curtailed.iter().copied()).into_any()),
                ("limited", "bool", bool_bytes(py, t.limited.iter().copied()).into_any()),
            ]
        }
        "regulators" => {
            let t = s.regulators();
            vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("transformer", "i8", i64_bytes(py, t.transformer.iter().copied()).into_any()),
                ("tap", "i8", i64_bytes(py, t.tap.iter().map(|&x| i64::from(x))).into_any()),
                ("u_control", "f8", f64_bytes(py, t.u_control.iter().copied()).into_any()),
                ("state", "str", strs(py, t.state.iter().map(|x| x.as_str()))?.into_any()),
            ]
        }
        other => return Err(PyValueError::new_err(format!("no table {other:?}"))),
    })
}

fn terminal(name: &str) -> PyResult<Terminal> {
    match name {
        "a" => Ok(Terminal::A),
        "b" => Ok(Terminal::B),
        "c" => Ok(Terminal::C),
        "n" => Ok(Terminal::N),
        other => Err(PyValueError::new_err(format!("terminal must be a, b, c or n, not {other:?}"))),
    }
}

/// One component's updates for all scenarios: ids and, per field, `ids × scenarios × width`
/// values (id-major, so each element's profile is one contiguous run).
type Update<'py> = (String, Bound<'py, PyBytes>, Vec<(String, Bound<'py, PyBytes>, usize)>);

/// Dense profiles from id-major arrays; NaN keeps the grid's value.
fn batch(model: &Model, count: usize, updates: &[Update<'_>]) -> PyResult<Batch> {
    let mut batch = Batch::new(count);
    for (component, ids, columns) in updates {
        let known: &[&str] = match component.as_str() {
            "loads" | "generators" => &["status", "p_w", "q_var"],
            "sources" => &["u_ref_pu", "angle_rad"],
            "measurements" => &["value", "q_var"],
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown component {other:?}: use loads, generators, sources or measurements"
                )));
            }
        };
        let ids = i64s(ids.as_bytes());
        let n = ids.len();
        let mut fields: Vec<(&str, &[u8], usize)> = Vec::new();
        for (name, bytes, width) in columns {
            if !known.contains(&name.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "{component} has no field {name:?}: use {}",
                    known.join(", ")
                )));
            }
            let bytes = bytes.as_bytes();
            if *width == 0 || bytes.len() != count * n * width * 8 {
                return Err(PyValueError::new_err(format!(
                    "{component}.{name} has {} values, expected {n} × {count} × {width}",
                    bytes.len() / 8
                )));
            }
            fields.push((name.as_str(), bytes, *width));
        }
        let status: std::collections::HashMap<i64, bool> = match component.as_str() {
            "loads" => model.loads.iter().map(|l| (l.id, l.status)).collect(),
            "generators" => model.generators.iter().map(|l| (l.id, l.status)).collect(),
            _ => std::collections::HashMap::new(),
        };
        for (j, &id) in ids.iter().enumerate() {
            // The profile of id `j`: `count × width` values, scenario-major.
            let column = |field: &str| -> Option<Vec<f64>> {
                let &(_, bytes, width) = fields.iter().find(|(f, _, _)| *f == field)?;
                let run = count * width * 8;
                bytes.get(j * run..(j + 1) * run).map(f64s)
            };
            match component.as_str() {
                "loads" | "generators" => {
                    let grid_status = status.get(&id).copied().unwrap_or(true);
                    let status = match column("status") {
                        None => None,
                        Some(v) => Some(
                            v.iter()
                                .map(|&s| match s {
                                    _ if s.is_nan() => Ok(grid_status),
                                    0.0 => Ok(false),
                                    1.0 => Ok(true),
                                    _ => Err(PyValueError::new_err(format!(
                                        "{component}.status of id {id} is {s}: use 0 (off), 1 (on) or NaN (the grid's)"
                                    ))),
                                })
                                .collect::<PyResult<Vec<bool>>>()?,
                        ),
                    };
                    let profile = Profile { id, status, p_w: column("p_w"), q_var: column("q_var") };
                    batch = if component == "loads" { batch.load(profile) } else { batch.generator(profile) };
                }
                "measurements" => {
                    // One value per scenario, or one per phase of a phase-resolved sensor
                    // (its measurements in model order).
                    let phases: Vec<Option<Terminal>> =
                        model.measurements.iter().filter(|m| m.id() == id).map(|m| m.terminal_of()).collect();
                    let width = fields.iter().map(|f| f.2).max().unwrap_or(1);
                    let Some(value) = column("value") else {
                        return Err(PyValueError::new_err(format!(
                            "measurements.value is missing for id {id}"
                        )));
                    };
                    // An all-NaN q_var (an id without reactive power in a shared array) is no profile.
                    let q = column("q_var").filter(|q| !q.iter().all(|x| x.is_nan()));
                    if width == 1 {
                        let mut profile = MeasurementProfile::new(id, value);
                        profile.q_var = q;
                        batch = batch.measurement(profile);
                    } else if width == phases.len() && phases.iter().all(Option::is_some) {
                        let pick = |v: &[f64], p: usize| {
                            (0..count)
                                .map(|k| v.get(k * width + p).copied().unwrap_or(f64::NAN))
                                .collect::<Vec<f64>>()
                        };
                        for (p, t) in phases.iter().enumerate() {
                            let mut profile = MeasurementProfile::new(id, pick(&value, p));
                            profile.terminal = *t;
                            profile.q_var = q.as_ref().map(|q| pick(q, p));
                            batch = batch.measurement(profile);
                        }
                    } else {
                        return Err(PyValueError::new_err(format!(
                            "measurements of id {id} take one value per scenario, or one per phase of a phase-resolved sensor ({} here)",
                            phases.len()
                        )));
                    }
                }
                _ => {
                    batch = batch.source(SourceProfile {
                        id,
                        u_ref_pu: column("u_ref_pu"),
                        angle_rad: column("angle_rad"),
                    });
                }
            }
        }
    }
    Ok(batch)
}

#[pymodule]
mod _native {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("Error", m.py().get_type::<Error>())
    }

    /// A validated grid.
    #[pyclass(module = "gridflow._native", frozen)]
    struct Grid(RsGrid);

    #[pymethods]
    impl Grid {
        #[staticmethod]
        fn from_json(py: Python<'_>, text: &str) -> PyResult<Grid> {
            RsGrid::from_json(text).map(Grid).map_err(|e| to_py(py, &e))
        }

        #[staticmethod]
        fn from_pgm_json(py: Python<'_>, text: &str) -> PyResult<Grid> {
            RsGrid::from_pgm_json(text).map(Grid).map_err(|e| to_py(py, &e))
        }

        fn to_json(&self) -> String {
            self.0.to_json()
        }

        fn element_count(&self) -> usize {
            self.0.model().element_count()
        }

        #[pyo3(signature = (symmetry, method, tolerance, max_iterations, acceleration, taps))]
        #[allow(clippy::too_many_arguments)]
        fn solve(
            &self,
            py: Python<'_>,
            symmetry: &str,
            method: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            acceleration: bool,
            taps: &str,
        ) -> PyResult<Solution> {
            let o = options(symmetry, method, tolerance, max_iterations, acceleration, None, taps)?;
            let grid = self.0.clone();
            py.detach(move || grid.solve(&o)).map(Solution).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (symmetry, tolerance, max_iterations, pseudo_sigma))]
        fn estimate(
            &self,
            py: Python<'_>,
            symmetry: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            pseudo_sigma: f64,
        ) -> PyResult<Estimate> {
            let o = Options {
                pseudo_sigma,
                ..options(symmetry, "auto", tolerance, max_iterations, true, None, "hold")?
            };
            let grid = self.0.clone();
            py.detach(move || grid.estimate(&o)).map(Estimate).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (count, updates, symmetry, tolerance, max_iterations, pseudo_sigma, threads))]
        #[allow(clippy::too_many_arguments)]
        fn estimate_batch_arrays<'py>(
            &self,
            py: Python<'py>,
            count: usize,
            updates: Vec<Update<'py>>,
            symmetry: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            pseudo_sigma: f64,
            threads: Option<usize>,
        ) -> PyResult<BatchSolution> {
            let o = Options {
                pseudo_sigma,
                ..options(symmetry, "auto", tolerance, max_iterations, true, threads, "hold")?
            };
            let batch = batch(self.0.model(), count, &updates)?;
            let grid = self.0.clone();
            py.detach(move || grid.estimate_batch(batch, &o)).map(BatchSolution).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (text, symmetry, method, tolerance, max_iterations, acceleration, threads, taps))]
        #[allow(clippy::too_many_arguments)]
        fn solve_batch_pgm(
            &self,
            py: Python<'_>,
            text: &str,
            symmetry: &str,
            method: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            acceleration: bool,
            threads: Option<usize>,
            taps: &str,
        ) -> PyResult<BatchSolution> {
            let o = options(symmetry, method, tolerance, max_iterations, acceleration, threads, taps)?;
            let batch = self.0.batch_from_pgm_json(text).map_err(|e| to_py(py, &e))?;
            let grid = self.0.clone();
            py.detach(move || grid.solve_batch(batch, &o)).map(BatchSolution).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (count, updates, symmetry, method, tolerance, max_iterations, acceleration, threads, taps))]
        #[allow(clippy::too_many_arguments)]
        fn solve_batch_arrays<'py>(
            &self,
            py: Python<'py>,
            count: usize,
            updates: Vec<Update<'py>>,
            symmetry: &str,
            method: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            acceleration: bool,
            threads: Option<usize>,
            taps: &str,
        ) -> PyResult<BatchSolution> {
            let o = options(symmetry, method, tolerance, max_iterations, acceleration, threads, taps)?;
            let batch = batch(self.0.model(), count, &updates)?;
            let grid = self.0.clone();
            py.detach(move || grid.solve_batch(batch, &o)).map(BatchSolution).map_err(|e| to_py(py, &e))
        }
    }

    /// An estimated state.
    #[pyclass(module = "gridflow._native", frozen)]
    struct Estimate(RsEstimate);

    #[pymethods]
    impl Estimate {
        fn solution(&self) -> Solution {
            Solution(self.0.solution().clone())
        }
        #[getter]
        fn objective(&self) -> f64 {
            self.0.objective()
        }
        #[getter]
        fn degrees_of_freedom(&self) -> usize {
            self.0.degrees_of_freedom()
        }
        fn measurements<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let t = self.0.measurements();
            let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
            Ok(vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("quantity", "str", strs(py, t.quantity.iter().map(|q| q.as_str()))?.into_any()),
                (
                    "terminal",
                    "str",
                    strs(py, t.terminal.iter().map(|x| x.map_or("", Terminal::as_str)))?.into_any(),
                ),
                ("measured", "f8", col(&t.measured)),
                ("estimated", "f8", col(&t.estimated)),
                ("sigma", "f8", col(&t.sigma)),
                ("residual", "f8", col(&t.residual)),
                ("normalized", "f8", col(&t.normalized)),
            ])
        }
    }

    /// A converged power flow.
    #[pyclass(module = "gridflow._native", frozen)]
    struct Solution(RsSolution);

    #[pymethods]
    impl Solution {
        #[getter]
        fn method(&self) -> &'static str {
            self.0.method().as_str()
        }
        #[getter]
        fn symmetry(&self) -> &'static str {
            self.0.symmetry().as_str()
        }
        #[getter]
        fn iterations(&self) -> u32 {
            self.0.iterations()
        }
        #[getter]
        fn residuals(&self) -> Vec<f64> {
            self.0.residuals().to_vec()
        }
        #[getter]
        fn tolerance(&self) -> f64 {
            self.0.tolerance()
        }
        #[getter]
        fn losses(&self) -> f64 {
            self.0.losses()
        }
        #[getter]
        fn version(&self) -> &'static str {
            self.0.version()
        }
        fn table<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Columns<'py>> {
            table(py, &self.0, name)
        }
        fn voltage(&self, node: i64, terminal: &str) -> PyResult<Option<(f64, f64)>> {
            Ok(self.0.voltage(node, super::terminal(terminal)?).map(|v| (v.re, v.im)))
        }
        fn u_pu(&self, node: i64, terminal: &str) -> PyResult<Option<f64>> {
            Ok(self.0.u_pu(node, super::terminal(terminal)?))
        }
    }

    /// The results of a batch.
    #[pyclass(module = "gridflow._native", frozen)]
    struct BatchSolution(RsBatch);

    #[pymethods]
    impl BatchSolution {
        fn __len__(&self) -> usize {
            self.0.len()
        }
        #[getter]
        fn symmetry(&self) -> &'static str {
            self.0.symmetry().as_str()
        }
        fn ok<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            bool_bytes(py, (0..self.0.len()).map(|k| self.0.ok(k)))
        }
        fn iterations<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            i64_bytes(py, (0..self.0.len()).map(|k| self.0.iterations(k).map_or(-1, |(_, i)| i64::from(i))))
        }
        fn objective<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
            f64_bytes(py, (0..self.0.len()).map(|k| self.0.objective(k).unwrap_or(f64::NAN)))
        }
        fn error(&self, py: Python<'_>, k: usize) -> Option<PyErr> {
            self.0.error(k).map(|e| to_py(py, e))
        }
        fn solution(&self, py: Python<'_>, k: usize) -> PyResult<Solution> {
            self.0.solution(k).map(Solution).map_err(|e| to_py(py, &e))
        }
        fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let t = py.detach(|| self.0.nodes());
            Ok(vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x| x.as_str()))?.into_any()),
                ("base", "f8", f64_bytes(py, t.base.iter().copied()).into_any()),
                ("voltage", "c16", complex_bytes(py, t.voltage.iter().copied()).into_any()),
            ])
        }
        fn regulators<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let b = &self.0;
            let ids: Vec<i64> = b.grid().model().regulators.iter().map(|r| r.id).collect();
            let rows = ids.len();
            let mut tap = Vec::with_capacity(b.len() * rows);
            let mut u = Vec::with_capacity(b.len() * rows);
            for k in 0..b.len() {
                let t = b.regulators(k).filter(|t| t.len() == rows);
                for r in 0..rows {
                    tap.push(t.and_then(|t| t.tap.get(r)).map_or(f64::NAN, |&x| f64::from(x)));
                    u.push(t.and_then(|t| t.u_control.get(r)).copied().unwrap_or(f64::NAN));
                }
            }
            Ok(vec![
                ("id", "i8", i64_bytes(py, ids.iter().copied()).into_any()),
                ("tap", "f8", f64_bytes(py, tap.into_iter()).into_any()),
                ("u_control", "f8", f64_bytes(py, u.into_iter()).into_any()),
            ])
        }
        fn flows<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            // Computed once, on the batch's threads, without the GIL.
            let f = py.detach(|| self.0.flows());
            let kinds = |k: &[gridflow::ElementKind]| strs(py, k.iter().map(|k| k.as_str()));
            let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
            Ok(vec![
                ("branch_id", "i8", i64_bytes(py, f.branch_id.iter().copied()).into_any()),
                ("branch_kind", "str", kinds(&f.branch_kind)?.into_any()),
                ("p_from", "f8", col(&f.p_from)),
                ("q_from", "f8", col(&f.q_from)),
                ("p_to", "f8", col(&f.p_to)),
                ("q_to", "f8", col(&f.q_to)),
                ("i_from", "f8", col(&f.i_from)),
                ("i_to", "f8", col(&f.i_to)),
                ("loading", "f8", col(&f.loading)),
                ("appliance_id", "i8", i64_bytes(py, f.appliance_id.iter().copied()).into_any()),
                ("appliance_kind", "str", kinds(&f.appliance_kind)?.into_any()),
                ("p", "f8", col(&f.p)),
                ("q", "f8", col(&f.q)),
                ("curtailed", "f8", col(&f.curtailed)),
                ("limited", "bool", bool_bytes(py, f.limited.iter().copied()).into_any()),
                ("losses", "f8", col(&f.losses)),
            ])
        }
    }
}

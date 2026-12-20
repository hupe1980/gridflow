//! The native module `gridflow._native`: the crate behind a typed Python layer.
//!
//! Tables cross as little-endian bytes that the Python layer wraps with `numpy.frombuffer`;
//! no unsafe code and no array crate are needed.
#![forbid(unsafe_code)]

use gridflow::pandapower::{self, Controller, Network, Purpose, Table, WindingSide};
use gridflow::simbench;
use gridflow::{
    Batch, BatchSolution as RsBatch, BranchProfile, ContingencyOptions, Cooling, Direction, ElementKind,
    EnvelopeOptions, Error as RsError, Estimate as RsEstimate, Estimation, Fault, FaultCase, FaultKind,
    FaultSolution as RsFaultSolution, Grid as RsGrid, HeldOutErrors, HostingOptions, Limits, LineProfile,
    MeasurementProfile, Method, Model, Options, Profile, Sensitivities as RsSensitivities,
    SensitivityOptions, ShortCircuitOptions, Side, Simulation as RsSimulation, SitePhase,
    Solution as RsSolution, SourceProfile, Step as RsStep, Symmetry, TapSelection, Taps, Terminal, Thermal,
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
    if let RsError::Import { problems: found, .. } = e {
        for p in found {
            let d = PyDict::new(py);
            let _ = d.set_item("element", p.table);
            let _ = d.set_item("id", p.index);
            let _ = d.set_item("field", p.field);
            let _ = d.set_item("rule", p.rule);
            let _ = d.set_item("message", &p.message);
            let _ = d.set_item("fix", &p.fix);
            let _ = problems.append(d);
        }
    }
    let _ = value.setattr("problems", problems);
    err
}

/// Estimation settings: `taps` `None` for every qualifying transformer, empty for none.
fn estimation(taps: Option<Vec<i64>>, held_out: Vec<i64>) -> Estimation {
    let taps = match taps {
        None => TapSelection::All,
        Some(ids) if ids.is_empty() => TapSelection::None,
        Some(ids) => TapSelection::Only(ids),
    };
    Estimation { taps, held_out }
}

/// The columns of a tap table.
fn tap_columns<'py>(py: Python<'py>, t: &gridflow::TapTable) -> Columns<'py> {
    let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
    let int = |v: &Vec<i32>| i64_bytes(py, v.iter().map(|&x| i64::from(x))).into_any();
    let flag = |v: &Vec<bool>| bool_bytes(py, v.iter().copied()).into_any();
    vec![
        ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
        ("given", "i8", int(&t.given)),
        ("estimated", "f8", col(&t.estimated)),
        ("sigma", "f8", col(&t.sigma)),
        ("observable", "bool", flag(&t.observable)),
        ("at_limit", "bool", flag(&t.at_limit)),
        ("position", "i8", int(&t.position)),
    ]
}

fn held_out_dict(py: Python<'_>, e: HeldOutErrors) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("count", e.count)?;
    d.set_item("mean_abs_v", e.mean_abs_v)?;
    d.set_item("rms_v", e.rms_v)?;
    d.set_item("max_abs_v", e.max_abs_v)?;
    Ok(d)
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

/// Write a dense column straight into the immutable Python buffer. A year
/// of complex voltages can otherwise need a second, equally large staging buffer.
fn column_bytes<'py, T>(
    py: Python<'py>,
    values: &[T],
    width: usize,
    write: impl Fn(&T, &mut [u8]),
) -> PyResult<Bound<'py, PyAny>> {
    let len = values.len().checked_mul(width).ok_or_else(|| PyValueError::new_err("column too large"))?;
    PyBytes::new_with(py, len, |out| {
        for (value, dst) in values.iter().zip(out.chunks_exact_mut(width)) {
            write(value, dst);
        }
        Ok(())
    })
    .map(Bound::into_any)
}

fn strs<'py>(py: Python<'py>, values: impl Iterator<Item = &'static str>) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, values)
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes.as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect()
}

fn i64s(bytes: &[u8]) -> Vec<i64> {
    bytes.as_chunks::<8>().0.iter().map(|&c| i64::from_le_bytes(c)).collect()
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
                ("u_neutral_pu", "f8", f64_bytes(py, t.u_neutral_pu().into_iter()).into_any()),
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
                ("loading", "f8", f64_bytes(py, t.loading.iter().map(|l| l.unwrap_or(f64::NAN))).into_any()),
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
        "islands" => {
            let t = s.islands();
            let counts = |v: &Vec<u32>| i64_bytes(py, v.iter().map(|&x| i64::from(x))).into_any();
            vec![
                ("island", "i8", i64_bytes(py, t.island.iter().copied()).into_any()),
                ("nodes", "i8", counts(&t.nodes)),
                ("sources", "i8", counts(&t.sources)),
                ("unchecked", "i8", counts(&t.unchecked)),
                ("mismatch", "f8", f64_bytes(py, t.mismatch.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                (
                    "terminal",
                    "str",
                    strs(py, t.terminal.iter().map(|x| x.map_or("", |t| t.as_str())))?.into_any(),
                ),
                ("relative", "f8", f64_bytes(py, t.relative.iter().copied()).into_any()),
            ]
        }
        other => return Err(PyValueError::new_err(format!("no table {other:?}"))),
    })
}

/// A table of a simulation's step.
fn step_table<'py>(py: Python<'py>, s: &RsStep, name: &str) -> PyResult<Columns<'py>> {
    let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
    let ids = |v: &Vec<i64>| i64_bytes(py, v.iter().copied()).into_any();
    Ok(match name {
        "movements" => {
            let m = &s.movements;
            vec![
                ("time_s", "f8", f64_bytes(py, m.iter().map(|m| m.time_s)).into_any()),
                ("regulator", "i8", i64_bytes(py, m.iter().map(|m| m.regulator)).into_any()),
                ("from", "i8", i64_bytes(py, m.iter().map(|m| i64::from(m.from))).into_any()),
                ("to", "i8", i64_bytes(py, m.iter().map(|m| i64::from(m.to))).into_any()),
            ]
        }
        "batteries" => {
            let b = &s.batteries;
            vec![
                ("id", "i8", ids(&b.id)),
                ("requested_w", "f8", col(&b.requested_w)),
                ("power_w", "f8", col(&b.power_w)),
                ("soc", "f8", col(&b.soc)),
                ("energy_wh", "f8", col(&b.energy_wh)),
            ]
        }
        "temperatures" => {
            let t = &s.temperatures;
            vec![
                ("id", "i8", ids(&t.id)),
                ("loading", "f8", col(&t.loading)),
                ("top_oil_c", "f8", col(&t.top_oil_c)),
                ("hot_spot_c", "f8", col(&t.hot_spot_c)),
                ("hot_spot_max_c", "f8", col(&t.hot_spot_max_c)),
                ("ageing_rate", "f8", col(&t.ageing_rate)),
                ("loss_of_life_h", "f8", col(&t.loss_of_life_h)),
            ]
        }
        other => return Err(PyValueError::new_err(format!("no table {other:?}"))),
    })
}

/// Short-circuit options from the Python keyword arguments.
#[allow(clippy::too_many_arguments)]
fn short_circuit_options(
    case: &str,
    kinds: Option<Vec<String>>,
    nodes: Option<Vec<i64>>,
    voltage_factor: Option<f64>,
    lv_tolerance_percent: u8,
    transformer_correction: bool,
    temperature_c: f64,
    duration_s: f64,
    fault_r_ohm: f64,
    fault_x_ohm: f64,
    threads: Option<usize>,
) -> PyResult<ShortCircuitOptions> {
    let case = match case {
        "max" => FaultCase::Max,
        "min" => FaultCase::Min,
        other => return Err(PyValueError::new_err(format!("case must be max or min, not {other:?}"))),
    };
    let kinds = match kinds {
        None => FaultKind::ALL.to_vec(),
        Some(names) => names.iter().map(|k| fault_kind(k)).collect::<PyResult<_>>()?,
    };
    Ok(ShortCircuitOptions {
        case,
        kinds,
        nodes,
        voltage_factor,
        lv_tolerance_percent,
        transformer_correction,
        temperature_c,
        duration_s,
        fault_r_ohm,
        fault_x_ohm,
        threads,
    })
}

fn fault_kind(name: &str) -> PyResult<FaultKind> {
    FaultKind::parse(name).ok_or_else(|| {
        PyValueError::new_err(format!(
            "kind must be three_phase, two_phase, two_phase_earth, phase_earth or phase_neutral, not {name:?}"
        ))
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

fn side(name: &str) -> PyResult<Side> {
    match name {
        "from" => Ok(Side::From),
        "to" => Ok(Side::To),
        other => Err(PyValueError::new_err(format!("side must be from or to, not {other:?}"))),
    }
}

/// A pandapower table: name, index, columns of numbers and columns of text.
type TableArg<'py> =
    (String, Bound<'py, PyBytes>, Vec<(String, Bound<'py, PyBytes>)>, Vec<(String, Vec<Option<String>>)>);

/// A pandapower controller in service: index, class, whether it moves taps, table and indices
/// of its transformers, side and voltage band.
type ControllerArg = (i64, String, bool, String, Option<Vec<i64>>, String, f64, f64);

fn network(f_hz: f64, tables: Vec<TableArg<'_>>, controllers: Vec<ControllerArg>) -> Network {
    let mut net = Network::new(f_hz);
    for (name, index, numbers, texts) in tables {
        let mut table = Table::new(f64s(index.as_bytes()));
        for (column, values) in numbers {
            table = table.numbers(&column, f64s(values.as_bytes()));
        }
        for (column, values) in texts {
            table = table.texts(&column, values);
        }
        net = net.table(&name, table);
    }
    for (index, class, moves_taps, element, element_index, side, vm_lower_pu, vm_upper_pu) in controllers {
        net = net.controller(Controller {
            index,
            in_service: true,
            class,
            moves_taps,
            element,
            element_index,
            side,
            vm_lower_pu,
            vm_upper_pu,
        });
    }
    net
}

/// One component's updates for all scenarios: ids and, per field, `ids × scenarios × width`
/// values (id-major, so each element's profile is one contiguous run).
type Update<'py> = (String, Bound<'py, PyBytes>, Vec<(String, Bound<'py, PyBytes>, usize)>);

/// Dense profiles from id-major arrays; NaN keeps the grid's value.
fn batch(model: &Model, count: usize, updates: &[Update<'_>]) -> PyResult<Batch> {
    let mut batch = Batch::new(count);
    for (component, ids, columns) in updates {
        let known: &[&str] = match component.as_str() {
            "loads" => &["status", "p_w", "q_var"],
            "generators" => &["status", "p_w", "q_var", "u_pu", "sn_va", "q_max_var"],
            "sources" => &["u_ref_pu", "angle_rad"],
            "measurements" => &["value", "q_var"],
            "branches" => &["status", "from_status", "to_status"],
            "lines" => &["r1_ohm", "x1_ohm", "c1_f", "r0_ohm", "x0_ohm", "c0_f", "i_rated_a"],
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown component {other:?}: use loads, generators, sources, branches, lines or measurements"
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
            if matches!(name.as_str(), "sn_va" | "q_max_var" | "u_pu") && *width != 1 {
                return Err(PyValueError::new_err(format!(
                    "{component}.{name} requires one value per scenario and id"
                )));
            }
            let bytes = bytes.as_bytes();
            if *width == 0
                || count.checked_mul(n).and_then(|v| v.checked_mul(*width)).and_then(|v| v.checked_mul(8))
                    != Some(bytes.len())
            {
                return Err(PyValueError::new_err(format!(
                    "{component}.{name} has {} values, expected {n} × {count} × {width}",
                    bytes.len() / 8
                )));
            }
            fields.push((name.as_str(), bytes, *width));
        }
        // A shared stride must never mix readings from different scenarios.
        let width = fields.first().map_or(1, |f| f.2);
        let mut sensors = std::collections::HashMap::<i64, Vec<Option<Terminal>>>::new();
        if component == "measurements" {
            if fields.iter().any(|f| f.2 != width) {
                return Err(PyValueError::new_err(
                    "measurements.value and measurements.q_var must have the same phase count",
                ));
            }
            if width > 1 {
                for sensor in &model.measurements {
                    sensors.entry(sensor.id()).or_default().push(sensor.terminal_of());
                }
            }
        }
        let status: std::collections::HashMap<i64, bool> = match component.as_str() {
            "loads" => model.loads.iter().map(|l| (l.id, l.status)).collect(),
            "generators" => model.generators.iter().map(|l| (l.id, l.status)).collect(),
            _ => std::collections::HashMap::new(),
        };
        // 0 open or off, 1 closed or on, NaN the grid's.
        let statuses = |v: &[f64], grid: bool, field: &str, id: i64| -> PyResult<Vec<bool>> {
            v.iter()
                .map(|&s| match s {
                    _ if s.is_nan() => Ok(grid),
                    0.0 => Ok(false),
                    1.0 => Ok(true),
                    _ => Err(PyValueError::new_err(format!(
                        "{component}.{field} of id {id} is {s}: use 0, 1 or NaN (the grid's)"
                    ))),
                })
                .collect()
        };
        let branch_status = |id: i64| -> (bool, bool) {
            let lines = model.lines.iter().map(|l| (l.id, l.from_status, l.to_status));
            let links = model.links.iter().map(|l| (l.id, l.from_status, l.to_status));
            let transformers = model.transformers.iter().map(|t| (t.id, t.from_status, t.to_status));
            lines.chain(links).chain(transformers).find(|b| b.0 == id).map_or((true, true), |b| (b.1, b.2))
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
                    let status =
                        column("status").map(|v| statuses(&v, grid_status, "status", id)).transpose()?;
                    // An all-NaN column allows mixing controls in a single array.
                    let optional = |name| column(name).filter(|v| v.iter().any(|x| !x.is_nan()));
                    let profile = Profile {
                        id,
                        status,
                        p_w: column("p_w"),
                        q_var: column("q_var"),
                        u_pu: optional("u_pu"),
                        sn_va: optional("sn_va"),
                        q_max_var: optional("q_max_var"),
                    };
                    batch = if component == "loads" { batch.load(profile) } else { batch.generator(profile) };
                }
                "branches" => {
                    let (gf, gt) = branch_status(id);
                    let both = column("status");
                    let side = |field: &str, grid: bool| -> PyResult<Option<Vec<bool>>> {
                        match (column(field), &both) {
                            (Some(v), _) => statuses(&v, grid, field, id).map(Some),
                            (None, Some(v)) => statuses(v, grid, "status", id).map(Some),
                            (None, None) => Ok(None),
                        }
                    };
                    let mut profile = BranchProfile::new(id);
                    profile.from_status = side("from_status", gf)?;
                    profile.to_status = side("to_status", gt)?;
                    batch = batch.branch(profile);
                }
                "lines" => {
                    batch = batch.line(LineProfile {
                        id,
                        r1_ohm: column("r1_ohm"),
                        x1_ohm: column("x1_ohm"),
                        c1_f: column("c1_f"),
                        r0_ohm: column("r0_ohm"),
                        x0_ohm: column("x0_ohm"),
                        c0_f: column("c0_f"),
                        i_rated_a: column("i_rated_a"),
                    });
                }
                "measurements" => {
                    // One value per scenario, or one per phase of a phase-resolved sensor
                    // (its measurements in model order).
                    let phases = sensors.get(&id).map_or(&[][..], Vec::as_slice);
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
                            v.iter().skip(p).step_by(width).copied().collect::<Vec<f64>>()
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

fn simbench_network(py: Python<'_>, tables: &[(String, String)]) -> PyResult<simbench::Network> {
    let tables = tables.iter().map(|(name, text)| (name.as_str(), text.as_str()));
    simbench::Network::from_csv(tables, &Limits::default()).map_err(|e| to_py(py, &e))
}

#[pymodule]
mod _native {
    use super::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        m.add("Error", m.py().get_type::<Error>())
    }

    /// Return the original JSON for a built-in model.
    #[pyfunction]
    fn example_json(name: &str) -> PyResult<&'static str> {
        match name {
            "feeder" => Ok(gridflow::examples::FEEDER),
            "measured" => Ok(gridflow::examples::MEASURED),
            "substation" => Ok(gridflow::examples::SUBSTATION),
            _ => Err(PyValueError::new_err("unknown example: choose feeder, measured or substation")),
        }
    }

    /// The pandapower tables with ids and the id of their first element.
    #[pyfunction]
    fn pandapower_offsets() -> Vec<(&'static str, i64)> {
        pandapower::offsets().collect()
    }

    /// The pandapower tables the conversion reads besides the controllers.
    #[pyfunction]
    fn pandapower_tables() -> Vec<&'static str> {
        pandapower::tables().to_vec()
    }

    /// How the conversion reads a column of a pandapower table: `number`, `text` or not.
    #[pyfunction]
    fn pandapower_column(column: &str) -> Option<&'static str> {
        use pandapower::ColumnKind;
        pandapower::column_kind(column).map(|kind| match kind {
            ColumnKind::Number => "number",
            ColumnKind::Text => "text",
        })
    }

    /// The SimBench tables a grid is read from.
    #[pyfunction]
    fn simbench_tables() -> Vec<&'static str> {
        simbench::tables().collect()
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

        #[staticmethod]
        fn from_pandapower_json(
            py: Python<'_>,
            text: &str,
            enforce_q_lims: bool,
            tap_control: bool,
        ) -> PyResult<Grid> {
            let options = pandapower::Options { enforce_q_lims, tap_control, ..Default::default() };
            RsGrid::from_pandapower_json_with(text, &options, &Limits::default())
                .map(Grid)
                .map_err(|e| to_py(py, &e))
        }

        #[staticmethod]
        fn from_matpower(py: Python<'_>, text: &str, enforce_q_lims: bool) -> PyResult<Grid> {
            let options = pandapower::Options { enforce_q_lims, ..Default::default() };
            RsGrid::from_matpower_with(text, &options, &Limits::default())
                .map(Grid)
                .map_err(|e| to_py(py, &e))
        }

        #[staticmethod]
        fn from_cgmes(py: Python<'_>, documents: Vec<String>, enforce_q_lims: bool) -> PyResult<Grid> {
            let options = pandapower::Options { enforce_q_lims, ..Default::default() };
            let documents: Vec<&str> = documents.iter().map(String::as_str).collect();
            RsGrid::from_cgmes_with(&documents, &options, &Limits::default())
                .map(Grid)
                .map_err(|e| to_py(py, &e))
        }

        #[staticmethod]
        fn from_simbench(
            py: Python<'_>,
            tables: Vec<(String, String)>,
            enforce_q_lims: bool,
        ) -> PyResult<Grid> {
            let options = pandapower::Options { enforce_q_lims, ..Default::default() };
            simbench_network(py, &tables)?
                .to_model(&options)
                .and_then(|imported| RsGrid::from_import(imported, &Limits::default()))
                .map(Grid)
                .map_err(|e| to_py(py, &e))
        }

        /// A pandapower network from its tables. `power_flow` (constant power, side of the iron
        /// losses) or `short_circuit` (case, voltage tolerance) for pandapower's own calculation.
        #[staticmethod]
        #[allow(clippy::too_many_arguments)]
        fn from_pandapower(
            py: Python<'_>,
            f_hz: f64,
            tables: Vec<TableArg<'_>>,
            controllers: Vec<ControllerArg>,
            enforce_q_lims: bool,
            tap_control: bool,
            power_flow: Option<(bool, String)>,
            short_circuit: Option<(String, u8)>,
        ) -> PyResult<Grid> {
            let purpose = match (power_flow, short_circuit) {
                (Some((constant_power, losses)), _) => Purpose::PowerFlow {
                    constant_power,
                    losses: match losses.as_str() {
                        "hv" => WindingSide::Hv,
                        "mv" => WindingSide::Mv,
                        "lv" => WindingSide::Lv,
                        other => {
                            return Err(PyValueError::new_err(format!(
                                "trafo3w_losses must be hv, mv or lv, not {other:?}"
                            )));
                        }
                    },
                },
                (None, Some((case, lv_tolerance_percent))) => Purpose::ShortCircuit {
                    case: if case == "min" { FaultCase::Min } else { FaultCase::Max },
                    lv_tolerance_percent,
                },
                (None, None) => Purpose::Grid,
            };
            let options = pandapower::Options { enforce_q_lims, tap_control, purpose };
            let net = network(f_hz, tables, controllers);
            net.to_model(&options)
                .and_then(|imported| RsGrid::from_import(imported, &Limits::default()))
                .map(Grid)
                .map_err(|e| to_py(py, &e))
        }

        /// What the import filled in: table, index, field, rule, value, message.
        #[allow(clippy::type_complexity)]
        fn assumptions(
            &self,
        ) -> Vec<(&'static str, Option<i64>, Option<&'static str>, &'static str, String, String)> {
            self.0
                .assumptions()
                .iter()
                .map(|a| (a.table, a.index, a.field, a.rule, a.value.clone(), a.message.clone()))
                .collect()
        }

        fn names(&self) -> Vec<(&'static str, i64, String, i64)> {
            self.0.names().iter().map(|n| (n.table, n.index, n.name.clone(), n.id)).collect()
        }

        fn to_json(&self) -> String {
            self.0.to_json()
        }

        /// The grid with its low-voltage part four-wire: earthing impedances as (R, X) in ohms.
        fn four_wire(
            &self,
            py: Python<'_>,
            customer: Option<(f64, f64)>,
            substation: (f64, f64),
            earth_resistivity_ohm_m: f64,
            neutral_ratio: Vec<(i64, f64)>,
        ) -> PyResult<Grid> {
            let z = |(r, x): (f64, f64)| {
                gridflow::model::Impedance::new(gridflow::units::Ohms(r), gridflow::units::Ohms(x))
            };
            let options = gridflow::FourWire {
                customer: customer.map(z),
                substation: z(substation),
                earth_resistivity_ohm_m,
                neutral_ratio: neutral_ratio.into_iter().collect(),
            };
            self.0.four_wire(&options).map(Grid).map_err(|e| to_py(py, &e))
        }

        fn at_taps(&self, py: Python<'_>, ids: Vec<i64>, positions: Vec<i32>) -> PyResult<Grid> {
            let taps = gridflow::TapTable { id: ids, position: positions, ..gridflow::TapTable::default() };
            self.0.at_taps(&taps).map(Grid).map_err(|e| to_py(py, &e))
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

        /// Evaluate voltages computed elsewhere: node ids, terminal names and complex voltages
        /// (V) as little-endian bytes.
        fn check(
            &self,
            py: Python<'_>,
            nodes: &[u8],
            terminals: Vec<String>,
            voltages: &[u8],
            symmetry: &str,
        ) -> PyResult<Solution> {
            let o = options(symmetry, "auto", 1e-8, None, true, None, "band")?;
            let ids = i64s(nodes);
            let parts = f64s(voltages);
            let values: Vec<gridflow::Complex64> = parts
                .iter()
                .step_by(2)
                .zip(parts.iter().skip(1).step_by(2))
                .map(|(&re, &im)| gridflow::Complex64::new(re, im))
                .collect();
            if ids.len() != terminals.len() || ids.len() != values.len() {
                return Err(PyValueError::new_err(format!(
                    "node, terminal and voltage need one entry per row: {}, {} and {}",
                    ids.len(),
                    terminals.len(),
                    values.len()
                )));
            }
            let terminals = terminals.iter().map(|t| terminal(t)).collect::<PyResult<Vec<_>>>()?;
            let rows: Vec<_> =
                ids.into_iter().zip(terminals).zip(values).map(|((n, t), v)| (n, t, v)).collect();
            let grid = self.0.clone();
            py.detach(move || grid.check(rows, o.symmetry)).map(Solution).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (symmetry, method, tolerance, max_iterations, acceleration, taps))]
        #[allow(clippy::too_many_arguments)]
        fn simulation(
            &self,
            py: Python<'_>,
            symmetry: &str,
            method: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            acceleration: bool,
            taps: &str,
        ) -> PyResult<Simulation> {
            let o = options(symmetry, method, tolerance, max_iterations, acceleration, None, taps)?;
            self.0.simulation(&o).map(Simulation).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (symmetry, tolerance, max_iterations, pseudo_sigma, taps, held_out))]
        #[allow(clippy::too_many_arguments)]
        fn estimate(
            &self,
            py: Python<'_>,
            symmetry: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            pseudo_sigma: f64,
            taps: Option<Vec<i64>>,
            held_out: Vec<i64>,
        ) -> PyResult<Estimate> {
            let o = Options {
                pseudo_sigma,
                ..options(symmetry, "auto", tolerance, max_iterations, true, None, "hold")?
            };
            let settings = estimation(taps, held_out);
            let grid = self.0.clone();
            py.detach(move || grid.estimate_with(&settings, &o)).map(Estimate).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (symmetry, pseudo_sigma, taps, held_out))]
        fn observability<'py>(
            &self,
            py: Python<'py>,
            symmetry: &str,
            pseudo_sigma: f64,
            taps: Option<Vec<i64>>,
            held_out: Vec<i64>,
        ) -> PyResult<Bound<'py, PyDict>> {
            let o = Options { pseudo_sigma, ..options(symmetry, "auto", 1e-8, None, true, None, "hold")? };
            let settings = estimation(taps, held_out);
            let grid = self.0.clone();
            let obs = py.detach(move || grid.observability(&settings, &o)).map_err(|e| to_py(py, &e))?;
            let d = PyDict::new(py);
            d.set_item("sources", obs.sources)?;
            d.set_item("taps", obs.taps)?;
            Ok(d)
        }

        #[pyo3(signature = (count, updates, symmetry, tolerance, max_iterations, pseudo_sigma, threads, taps, held_out))]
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
            taps: Option<Vec<i64>>,
            held_out: Vec<i64>,
        ) -> PyResult<BatchSolution> {
            let o = Options {
                pseudo_sigma,
                ..options(symmetry, "auto", tolerance, max_iterations, true, threads, "hold")?
            };
            let batch = batch(self.0.model(), count, &updates)?;
            let grid = self.0.clone();
            let settings = estimation(taps, held_out);
            py.detach(move || grid.estimate_batch_with(batch, &settings, &o))
                .map(BatchSolution)
                .map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (count, updates, symmetry, tolerance, max_iterations, pseudo_sigma, threads, chunk_size, held_out))]
        #[allow(clippy::too_many_arguments)]
        fn estimate_batch_chunks<'py>(
            &self,
            py: Python<'py>,
            count: usize,
            updates: Vec<Update<'py>>,
            symmetry: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            pseudo_sigma: f64,
            threads: Option<usize>,
            chunk_size: usize,
            held_out: Vec<i64>,
        ) -> PyResult<BatchChunks> {
            let o = Options {
                pseudo_sigma,
                ..options(symmetry, "auto", tolerance, max_iterations, true, threads, "hold")?
            };
            let batch = batch(self.0.model(), count, &updates)?;
            let grid = self.0.clone();
            let settings = estimation(Some(Vec::new()), held_out);
            py.detach(move || grid.estimate_batch_chunks_with(batch, &settings, &o, chunk_size))
                .map(BatchChunks)
                .map_err(|e| to_py(py, &e))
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

        #[pyo3(signature = (text, count, updates, chunk_size, symmetry, method, tolerance, max_iterations, acceleration, threads, taps))]
        #[allow(clippy::too_many_arguments)]
        fn solve_batch_chunks<'py>(
            &self,
            py: Python<'py>,
            text: Option<&str>,
            count: usize,
            updates: Vec<Update<'py>>,
            chunk_size: usize,
            symmetry: &str,
            method: &str,
            tolerance: f64,
            max_iterations: Option<u32>,
            acceleration: bool,
            threads: Option<usize>,
            taps: &str,
        ) -> PyResult<BatchChunks> {
            let o = options(symmetry, method, tolerance, max_iterations, acceleration, threads, taps)?;
            let batch = match text {
                Some(json) => self.0.batch_from_pgm_json(json).map_err(|e| to_py(py, &e))?,
                None => batch(self.0.model(), count, &updates)?,
            };
            let grid = self.0.clone();
            py.detach(move || grid.solve_batch_chunks(batch, &o, chunk_size))
                .map(BatchChunks)
                .map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (case, kinds, nodes, voltage_factor, lv_tolerance_percent, transformer_correction, temperature_c, duration_s, fault_r_ohm, fault_x_ohm, threads))]
        #[allow(clippy::too_many_arguments)]
        fn short_circuit<'py>(
            &self,
            py: Python<'py>,
            case: &str,
            kinds: Option<Vec<String>>,
            nodes: Option<Vec<i64>>,
            voltage_factor: Option<f64>,
            lv_tolerance_percent: u8,
            transformer_correction: bool,
            temperature_c: f64,
            duration_s: f64,
            fault_r_ohm: f64,
            fault_x_ohm: f64,
            threads: Option<usize>,
        ) -> PyResult<Columns<'py>> {
            let o = short_circuit_options(
                case,
                kinds,
                nodes,
                voltage_factor,
                lv_tolerance_percent,
                transformer_correction,
                temperature_c,
                duration_s,
                fault_r_ohm,
                fault_x_ohm,
                threads,
            )?;
            let grid = self.0.clone();
            let t = py.detach(move || grid.short_circuit(&o)).map_err(|e| to_py(py, &e))?;
            let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
            let sets: Vec<String> = t.terminals.iter().map(ToString::to_string).collect();
            Ok(vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                ("terminals", "str", PyList::new(py, sets)?.into_any()),
                ("ik", "f8", col(&t.ik)),
                ("ip", "f8", col(&t.ip)),
                ("ith", "f8", col(&t.ith)),
                ("rk", "f8", col(&t.rk)),
                ("xk", "f8", col(&t.xk)),
            ])
        }

        #[pyo3(signature = (direction, phase, cos_phi, u_min_pu, u_max_pu, max_change_pu, max_loading, nodes, tolerance, max_power_w, together, taps, threads))]
        #[allow(clippy::too_many_arguments)]
        fn hosting_capacity<'py>(
            &self,
            py: Python<'py>,
            direction: &str,
            phase: Option<&str>,
            cos_phi: f64,
            u_min_pu: f64,
            u_max_pu: f64,
            max_change_pu: Option<f64>,
            max_loading: f64,
            nodes: Option<Vec<i64>>,
            tolerance: f64,
            max_power_w: f64,
            together: bool,
            taps: &str,
            threads: Option<usize>,
        ) -> PyResult<Columns<'py>> {
            let direction = match direction {
                "generation" => Direction::Generation,
                "load" => Direction::Load,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "direction must be generation or load, not {other:?}"
                    )));
                }
            };
            let o = HostingOptions {
                direction,
                phase: phase.map(terminal).transpose()?,
                cos_phi,
                u_min_pu,
                u_max_pu,
                max_change_pu,
                max_loading,
                nodes,
                tolerance,
                max_power_w,
                together,
                solve: options("auto", "auto", 1e-8, None, true, threads, taps)?,
            };
            let grid = self.0.clone();
            let t = py.detach(move || grid.hosting_capacity(&o)).map_err(|e| to_py(py, &e))?;
            Ok(vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("p_w", "f8", f64_bytes(py, t.p_w.iter().copied()).into_any()),
                ("limit", "str", strs(py, t.limit.iter().map(|l| l.as_str()))?.into_any()),
                ("element", "i8", i64_bytes(py, t.element.iter().map(|e| e.unwrap_or(-1))).into_any()),
                (
                    "terminal",
                    "str",
                    strs(py, t.terminal.iter().map(|x| x.map_or("", Terminal::as_str)))?.into_any(),
                ),
            ])
        }

        #[pyo3(signature = (node))]
        fn distances<'py>(&self, py: Python<'py>, node: Option<i64>) -> PyResult<Columns<'py>> {
            let d = self.0.distances(node).map_err(|e| to_py(py, &e))?;
            let nodes = self.0.model().nodes.iter().map(|n| n.id);
            Ok(vec![
                ("node", "i8", i64_bytes(py, nodes).into_any()),
                ("distance_m", "f8", f64_bytes(py, d.iter().map(|d| d.map_or(f64::NAN, |d| d.0))).into_any()),
            ])
        }

        #[pyo3(signature = (branches, u_min_pu, u_max_pu, max_loading, symmetry, taps, threads))]
        #[allow(clippy::too_many_arguments)]
        fn contingencies<'py>(
            &self,
            py: Python<'py>,
            branches: Option<Vec<i64>>,
            u_min_pu: f64,
            u_max_pu: f64,
            max_loading: f64,
            symmetry: &str,
            taps: &str,
            threads: Option<usize>,
        ) -> PyResult<Columns<'py>> {
            let o = ContingencyOptions {
                branches,
                u_min_pu,
                u_max_pu,
                max_loading,
                solve: options(symmetry, "auto", 1e-8, None, true, threads, taps)?,
            };
            let grid = self.0.clone();
            let t = py.detach(move || grid.contingencies(&o)).map_err(|e| to_py(py, &e))?;
            let id = |v: &Vec<Option<i64>>| i64_bytes(py, v.iter().map(|x| x.unwrap_or(-1))).into_any();
            let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
            let flags = |v: &Vec<bool>| bool_bytes(py, v.iter().copied()).into_any();
            Ok(vec![
                ("outage", "i8", id(&t.outage)),
                (
                    "kind",
                    "str",
                    strs(py, t.kind.iter().map(|k| k.map_or("", ElementKind::as_str)))?.into_any(),
                ),
                ("converged", "bool", flags(&t.converged)),
                ("u_min_pu", "f8", col(&t.u_min_pu)),
                ("u_min_node", "i8", id(&t.u_min_node)),
                ("u_max_pu", "f8", col(&t.u_max_pu)),
                ("u_max_node", "i8", id(&t.u_max_node)),
                ("loading_max", "f8", col(&t.loading_max)),
                ("loading_branch", "i8", id(&t.loading_branch)),
                (
                    "nodes_lost",
                    "i8",
                    i64_bytes(py, t.nodes_lost.iter().map(|&n| i64::try_from(n).unwrap_or(i64::MAX)))
                        .into_any(),
                ),
                ("load_lost_w", "f8", col(&t.load_lost_w)),
                ("violated", "bool", flags(&t.violated)),
            ])
        }

        #[pyo3(signature = (pgm, count, updates, nodes, cos_phi, u_min_pu, u_max_pu, max_loading, tolerance, max_power_w, symmetry, taps, threads))]
        #[allow(clippy::too_many_arguments)]
        fn envelopes<'py>(
            &self,
            py: Python<'py>,
            pgm: Option<&str>,
            count: usize,
            updates: Option<Vec<Update<'py>>>,
            nodes: Option<Vec<i64>>,
            cos_phi: f64,
            u_min_pu: f64,
            u_max_pu: f64,
            max_loading: f64,
            tolerance: f64,
            max_power_w: f64,
            symmetry: &str,
            taps: &str,
            threads: Option<usize>,
        ) -> PyResult<Columns<'py>> {
            let o = EnvelopeOptions {
                nodes,
                cos_phi,
                u_min_pu,
                u_max_pu,
                max_loading,
                tolerance,
                max_power_w,
                solve: options(symmetry, "auto", 1e-8, None, true, threads, taps)?,
            };
            let forecast = match (pgm, updates) {
                (Some(text), _) => Some(self.0.batch_from_pgm_json(text).map_err(|e| to_py(py, &e))?),
                (None, Some(updates)) => Some(batch(self.0.model(), count, &updates)?),
                (None, None) => None,
            };
            let grid = self.0.clone();
            let t = py.detach(move || grid.envelopes(forecast.as_ref(), &o)).map_err(|e| to_py(py, &e))?;
            let id = |v: &Vec<Option<i64>>| i64_bytes(py, v.iter().map(|x| x.unwrap_or(-1))).into_any();
            let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
            let limit =
                |v: &Vec<gridflow::Limit>| strs(py, v.iter().map(|l| l.as_str())).map(|x| x.into_any());
            let phase = |v: &Vec<Option<Terminal>>| {
                strs(py, v.iter().map(|x| x.map_or("", Terminal::as_str))).map(|x| x.into_any())
            };
            let scenarios = (0..t.len()).map(|k| i64::try_from(k).unwrap_or(i64::MAX));
            Ok(vec![
                ("scenario", "i8", i64_bytes(py, scenarios).into_any()),
                ("import_w", "f8", col(&t.import_w)),
                ("import_limit", "str", limit(&t.import_limit)?),
                ("import_element", "i8", id(&t.import_element)),
                ("import_terminal", "str", phase(&t.import_terminal)?),
                ("export_w", "f8", col(&t.export_w)),
                ("export_limit", "str", limit(&t.export_limit)?),
                ("export_element", "i8", id(&t.export_element)),
                ("export_terminal", "str", phase(&t.export_terminal)?),
            ])
        }

        #[pyo3(signature = (nodes, phase, transformers, symmetry, taps, threads))]
        #[allow(clippy::too_many_arguments)]
        fn sensitivities(
            &self,
            py: Python<'_>,
            nodes: Option<Vec<i64>>,
            phase: Option<&str>,
            transformers: Option<Vec<i64>>,
            symmetry: &str,
            taps: &str,
            threads: Option<usize>,
        ) -> PyResult<Sensitivities> {
            let o = SensitivityOptions {
                nodes,
                phase: match phase {
                    None => SitePhase::Spread,
                    Some("each") => SitePhase::Each,
                    Some(one) => SitePhase::One(terminal(one)?),
                },
                transformers,
                solve: options(symmetry, "auto", 1e-8, None, true, threads, taps)?,
            };
            let grid = self.0.clone();
            py.detach(move || grid.sensitivities(&o)).map(Sensitivities).map_err(|e| to_py(py, &e))
        }

        #[pyo3(signature = (node, kind, terminals, case, voltage_factor, lv_tolerance_percent, transformer_correction, temperature_c, duration_s, fault_r_ohm, fault_x_ohm))]
        #[allow(clippy::too_many_arguments)]
        fn fault(
            &self,
            py: Python<'_>,
            node: i64,
            kind: &str,
            terminals: Option<&str>,
            case: &str,
            voltage_factor: Option<f64>,
            lv_tolerance_percent: u8,
            transformer_correction: bool,
            temperature_c: f64,
            duration_s: f64,
            fault_r_ohm: f64,
            fault_x_ohm: f64,
        ) -> PyResult<FaultSolution> {
            let kind = fault_kind(kind)?;
            let fault = match terminals {
                None => Fault::new(node, kind),
                Some(names) => {
                    let set =
                        names.chars().map(|c| terminal(&c.to_string())).collect::<PyResult<Vec<_>>>()?;
                    Fault::between(node, &set, kind.earthed())
                }
            };
            let o = short_circuit_options(
                case,
                None,
                None,
                voltage_factor,
                lv_tolerance_percent,
                transformer_correction,
                temperature_c,
                duration_s,
                fault_r_ohm,
                fault_x_ohm,
                None,
            )?;
            let grid = self.0.clone();
            py.detach(move || grid.fault(&fault, &o)).map(FaultSolution).map_err(|e| to_py(py, &e))
        }
    }

    /// A grid that is stepped through time.
    #[pyclass(module = "gridflow._native")]
    struct Simulation(RsSimulation);

    #[pymethods]
    impl Simulation {
        fn step<'py>(
            &mut self,
            py: Python<'py>,
            seconds: f64,
            updates: Vec<Update<'py>>,
            ambient_c: Option<f64>,
        ) -> PyResult<Step> {
            let batch = batch(self.0.grid().model(), 1, &updates)?;
            // The temperature belongs to the step: a step that fails leaves it as it was.
            let mut next = self.0.clone();
            if let Some(celsius) = ambient_c {
                next.set_ambient(celsius);
            }
            let (next, step) = py.detach(move || {
                let step = next.step(seconds, &batch);
                (next, step)
            });
            let step = step.map_err(|e| to_py(py, &e))?;
            self.0 = next;
            Ok(Step(step))
        }

        fn copy(&self) -> Simulation {
            Simulation(self.0.clone())
        }

        #[getter]
        fn time_s(&self) -> f64 {
            self.0.time_s()
        }

        fn soc(&self, generator: i64) -> Option<f64> {
            self.0.soc(generator)
        }
    }

    /// The result of a step.
    #[pyclass(module = "gridflow._native", frozen)]
    struct Step(RsStep);

    #[pymethods]
    impl Step {
        #[getter]
        fn time_s(&self) -> f64 {
            self.0.time_s
        }

        fn solution(&self) -> Solution {
            Solution(self.0.solution.clone())
        }

        fn table<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Columns<'py>> {
            step_table(py, &self.0, name)
        }
    }

    /// Transformer temperatures without a grid.
    #[pyfunction]
    #[pyo3(signature = (loading, ambient_c, seconds, cooling, loss_ratio, top_oil_rise_k, hot_spot_rise_k, oil_minutes, winding_minutes, oil_exponent, winding_exponent, k11, k21, k22, upgraded_paper))]
    #[allow(clippy::too_many_arguments)]
    fn transformer_temperature<'py>(
        py: Python<'py>,
        loading: &[u8],
        ambient_c: &[u8],
        seconds: f64,
        cooling: &str,
        loss_ratio: Option<f64>,
        top_oil_rise_k: Option<f64>,
        hot_spot_rise_k: Option<f64>,
        oil_minutes: Option<f64>,
        winding_minutes: Option<f64>,
        oil_exponent: Option<f64>,
        winding_exponent: Option<f64>,
        k11: Option<f64>,
        k21: Option<f64>,
        k22: Option<f64>,
        upgraded_paper: bool,
    ) -> PyResult<Columns<'py>> {
        let all = [Cooling::Distribution, Cooling::Onan, Cooling::Onaf, Cooling::Of, Cooling::Od];
        let Some(cooling) = all.into_iter().find(|c| c.as_str() == cooling) else {
            return Err(PyValueError::new_err(format!(
                "cooling must be distribution, onan, onaf, of or od, not {cooling:?}"
            )));
        };
        let t = Thermal {
            cooling,
            loss_ratio,
            top_oil_rise_k,
            hot_spot_rise_k,
            oil_minutes,
            winding_minutes,
            oil_exponent,
            winding_exponent,
            k11,
            k21,
            k22,
            upgraded_paper,
        };
        let t = t.temperatures(&f64s(loading), &f64s(ambient_c), seconds).map_err(|e| to_py(py, &e))?;
        let col = |v: &Vec<f64>| f64_bytes(py, v.iter().copied()).into_any();
        Ok(vec![
            ("top_oil_c", "f8", col(&t.top_oil_c)),
            ("hot_spot_c", "f8", col(&t.hot_spot_c)),
            ("hot_spot_max_c", "f8", col(&t.hot_spot_max_c)),
            ("ageing_rate", "f8", col(&t.ageing_rate)),
            ("loss_of_life_h", "f8", col(&t.loss_of_life_h)),
        ])
    }

    /// One fault solved.
    #[pyclass(module = "gridflow._native", frozen)]
    struct FaultSolution(RsFaultSolution);

    #[pymethods]
    impl FaultSolution {
        fn solution(&self) -> Solution {
            Solution(self.0.solution().clone())
        }
        fn currents(&self) -> Vec<(&'static str, f64, f64)> {
            self.0.currents().iter().map(|(t, i)| (t.as_str(), i.re, i.im)).collect()
        }
        #[getter]
        fn ik(&self) -> f64 {
            self.0.ik()
        }
        #[getter]
        fn ip(&self) -> f64 {
            self.0.ip()
        }
        #[getter]
        fn ith(&self) -> f64 {
            self.0.ith()
        }
        #[getter]
        fn zk(&self) -> (f64, f64) {
            let z = self.0.zk();
            (z.re, z.im)
        }
    }

    /// Sensitivities at an operating point.
    #[pyclass(module = "gridflow._native", frozen)]
    struct Sensitivities(RsSensitivities);

    #[pymethods]
    impl Sensitivities {
        fn solution(&self) -> Solution {
            Solution(self.0.solution.clone())
        }
        fn sites<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let s = &self.0;
            let phase = s.site_phase.iter().map(|p| p.map_or("", Terminal::as_str));
            Ok(vec![
                ("node", "i8", i64_bytes(py, s.site.iter().copied()).into_any()),
                ("phase", "str", strs(py, phase)?.into_any()),
            ])
        }
        fn taps<'py>(&self, py: Python<'py>) -> Columns<'py> {
            let s = &self.0;
            vec![
                ("transformer", "i8", i64_bytes(py, s.transformer.iter().copied()).into_any()),
                ("position", "i8", i64_bytes(py, s.position.iter().map(|&p| p.into())).into_any()),
            ]
        }
        fn voltages<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let s = &self.0;
            Ok(vec![
                ("node", "i8", i64_bytes(py, s.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, s.terminal.iter().map(|x| x.as_str()))?.into_any()),
                ("u", "f8", f64_bytes(py, s.u.iter().copied()).into_any()),
            ])
        }
        fn branches<'py>(&self, py: Python<'py>) -> Columns<'py> {
            let s = &self.0;
            vec![
                ("id", "i8", i64_bytes(py, s.branch.iter().copied()).into_any()),
                ("loading", "f8", f64_bytes(py, s.loading.iter().copied()).into_any()),
            ]
        }
        /// A matrix, column by column (one column per site or tap).
        fn matrix<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyBytes>> {
            let s = &self.0;
            let m = match name {
                "du_dp" => &s.du_dp,
                "du_dq" => &s.du_dq,
                "du_dtap" => &s.du_dtap,
                "dloading_dp" => &s.dloading_dp,
                "dloading_dq" => &s.dloading_dq,
                "dloading_dtap" => &s.dloading_dtap,
                other => return Err(PyValueError::new_err(format!("no matrix {other:?}"))),
            };
            Ok(f64_bytes(py, m.iter().copied()))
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
        fn taps<'py>(&self, py: Python<'py>) -> Columns<'py> {
            tap_columns(py, self.0.taps())
        }
        fn held_out<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            held_out_dict(py, self.0.held_out())
        }
        fn bad_data<'py>(&self, py: Python<'py>, confidence: f64) -> PyResult<Bound<'py, PyDict>> {
            let b = self.0.bad_data(confidence);
            let d = PyDict::new(py);
            d.set_item("objective", b.objective)?;
            d.set_item("degrees_of_freedom", b.degrees_of_freedom)?;
            d.set_item("threshold", b.threshold)?;
            d.set_item("detected", b.detected)?;
            d.set_item("worst", b.worst.map(|w| w.0))?;
            d.set_item("normalized", b.worst.map_or(f64::NAN, |w| w.1))?;
            Ok(d)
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
                ("held_out", "bool", bool_bytes(py, t.held_out.iter().copied()).into_any()),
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
        fn u_neutral_pu(&self, node: i64, terminal: &str) -> PyResult<Option<f64>> {
            Ok(self.0.u_neutral_pu(node, super::terminal(terminal)?))
        }
        fn current(&self, branch: i64, side: &str, terminal: &str) -> PyResult<Option<(f64, f64)>> {
            let i = self.0.current(branch, super::side(side)?, super::terminal(terminal)?);
            Ok(i.map(|i| (i.re, i.im)))
        }
        fn loading(&self, branch: i64, side: &str, terminal: &str) -> PyResult<Option<f64>> {
            Ok(self.0.loading(branch, super::side(side)?, super::terminal(terminal)?))
        }
    }

    #[pyclass(module = "gridflow._native")]
    struct BatchChunks(gridflow::BatchChunks);

    #[pymethods]
    impl BatchChunks {
        fn pull(&mut self, py: Python<'_>) -> Option<(usize, BatchSolution)> {
            py.detach(|| self.0.next()).map(|(start, part)| (start, BatchSolution(part)))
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
        fn held_out<'py>(&self, py: Python<'py>) -> Columns<'py> {
            let rows: Vec<_> = (0..self.0.len()).map(|k| self.0.held_out(k).unwrap_or_default()).collect();
            vec![
                ("count", "i8", i64_bytes(py, rows.iter().map(|e| e.count as i64)).into_any()),
                ("mean_abs_v", "f8", f64_bytes(py, rows.iter().map(|e| e.mean_abs_v)).into_any()),
                ("rms_v", "f8", f64_bytes(py, rows.iter().map(|e| e.rms_v)).into_any()),
                ("max_abs_v", "f8", f64_bytes(py, rows.iter().map(|e| e.max_abs_v)).into_any()),
            ]
        }
        fn error(&self, py: Python<'_>, k: usize) -> Option<PyErr> {
            self.0.error(k).map(|e| to_py(py, e))
        }
        fn solution(&self, py: Python<'_>, k: usize) -> PyResult<Solution> {
            self.0.solution(k).map(Solution).map_err(|e| to_py(py, &e))
        }
        fn estimated_taps<'py>(&self, py: Python<'py>) -> Columns<'py> {
            tap_columns(py, self.0.estimated_taps())
        }
        fn estimate(&self, py: Python<'_>, k: usize) -> PyResult<Estimate> {
            py.detach(|| self.0.estimate(k)).map(Estimate).map_err(|e| to_py(py, &e))
        }
        fn voltages<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let t = py.detach(|| self.0.voltages());
            Ok(vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x| x.as_str()))?.into_any()),
                (
                    "u_neutral_pu",
                    "f8",
                    column_bytes(py, &t.u_neutral_pu, 8, |v, b| b.copy_from_slice(&v.to_le_bytes()))?,
                ),
                ("energized", "bool", column_bytes(py, &t.energized, 1, |v, b| b.fill(u8::from(*v)))?),
            ])
        }

        fn nodes<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let (t, u, u_neutral) = py.detach(|| {
                let t = self.0.nodes();
                let (u, u_neutral) = (t.u_pu(), t.u_neutral_pu());
                (t, u, u_neutral)
            });
            Ok(vec![
                ("node", "i8", i64_bytes(py, t.node.iter().copied()).into_any()),
                ("terminal", "str", strs(py, t.terminal.iter().map(|x| x.as_str()))?.into_any()),
                ("base", "f8", f64_bytes(py, t.base.iter().copied()).into_any()),
                (
                    "voltage",
                    "c16",
                    column_bytes(py, &t.voltage, 16, |v, bytes| {
                        let (re, im) = bytes.split_at_mut(8);
                        re.copy_from_slice(&v.re.to_le_bytes());
                        im.copy_from_slice(&v.im.to_le_bytes());
                    })?,
                ),
                ("u_pu", "f8", column_bytes(py, &u, 8, |v, b| b.copy_from_slice(&v.to_le_bytes()))?),
                (
                    "u_neutral_pu",
                    "f8",
                    column_bytes(py, &u_neutral, 8, |v, b| b.copy_from_slice(&v.to_le_bytes()))?,
                ),
                ("energized", "bool", column_bytes(py, &t.energized, 1, |v, b| b.fill(u8::from(*v)))?),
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
        fn loadings<'py>(&self, py: Python<'py>) -> PyResult<Columns<'py>> {
            let t = py.detach(|| self.0.loadings());
            Ok(vec![
                ("id", "i8", i64_bytes(py, t.id.iter().copied()).into_any()),
                ("kind", "str", strs(py, t.kind.iter().map(|k| k.as_str()))?.into_any()),
                (
                    "loading",
                    "f8",
                    column_bytes(py, &t.loading, 8, |v, b| b.copy_from_slice(&v.to_le_bytes()))?,
                ),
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

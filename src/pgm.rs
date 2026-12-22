//! The Power Grid Model input and batch update format (JSON, version 1.0), read into a
//! [`Model`]. Semantics follow Power Grid Model's documentation of its components; the reader
//! shares no code with it.
//!
//! Power Grid Model nodes are three-wire with an earthed neutral, so an `asym_line` with a
//! neutral conductor is Kron-reduced to its phases here, as Power Grid Model does.
#![deny(clippy::indexing_slicing)]

use crate::Limits;
use crate::dense::Dense;
use crate::error::{Error, escape};
use crate::model::{
    Connection, Control, Impedance, Line, Link, Load, LoadModel, MatrixParameters, Measurement, Model, Node,
    PowerSpec, Regulator, SequenceParameters, Shunt, Side, Source, Tap, Terminal, Transformer, Winding,
};
use crate::network::IdMap;
use crate::solve::batch::{Batch, BranchProfile, Profile, SourceProfile};
use crate::units::{Amperes, Farads, Ohms, Siemens, Vars, VoltAmperes, Volts, Watts};
use num_complex::Complex64 as C;
use serde_json::{Map, Value};

const FORMAT: &str = "power-grid-model";

fn parse_error(message: impl Into<String>) -> Error {
    Error::Parse { format: FORMAT, message: message.into() }
}

/// Components that take part in neither a power flow nor an estimate: read and ignored.
const IGNORED: &[&str] = &["fault"];

/// One row: an object, or a list in the order of the component's attributes.
struct Row<'a> {
    component: &'a str,
    index: usize,
    values: Vec<(&'a str, &'a Value)>,
}

impl<'a> Row<'a> {
    fn new(
        component: &'a str,
        index: usize,
        row: &'a Value,
        attributes: Option<&'a [Value]>,
    ) -> Result<Row<'a>, Error> {
        let values = match row {
            Value::Object(map) => map.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            Value::Array(list) => {
                let Some(names) = attributes else {
                    return Err(parse_error(format!(
                        "{}: row {index} is a list but no attributes are given",
                        escape(component)
                    )));
                };
                if names.len() != list.len() {
                    return Err(parse_error(format!(
                        "{}: row {index} has {} values for {} attributes",
                        escape(component),
                        list.len(),
                        names.len()
                    )));
                }
                names.iter().zip(list).map(|(n, v)| (n.as_str().unwrap_or(""), v)).collect()
            }
            _ => {
                return Err(parse_error(format!(
                    "{}: row {index} is neither an object nor a list",
                    escape(component)
                )));
            }
        };
        Ok(Row { component, index, values })
    }

    fn check_known(&self, known: &[&str]) -> Result<(), Error> {
        for (name, value) in &self.values {
            if !known.contains(name) && !value.is_null() {
                return Err(Error::Unsupported { what: format!("attribute {}.{}", self.component, name) });
            }
        }
        Ok(())
    }

    fn raw(&self, name: &str) -> Option<&'a Value> {
        self.values.iter().find(|(n, _)| *n == name).map(|(_, v)| *v).filter(|v| !v.is_null())
    }

    fn where_(&self, name: &str) -> String {
        format!("{}[{}].{}", escape(self.component), self.index, name)
    }

    fn opt_f64(&self, name: &str) -> Result<Option<f64>, Error> {
        match self.raw(name) {
            None => Ok(None),
            Some(Value::Number(n)) => Ok(n.as_f64()),
            Some(Value::String(s)) => match s.as_str() {
                "inf" | "+inf" => Ok(Some(f64::INFINITY)),
                "-inf" => Ok(Some(f64::NEG_INFINITY)),
                "nan" | "NaN" => Ok(None),
                _ => Err(parse_error(format!("{} is not a number", self.where_(name)))),
            },
            Some(_) => Err(parse_error(format!("{} is not a number", self.where_(name)))),
        }
    }

    fn f64(&self, name: &str) -> Result<f64, Error> {
        self.opt_f64(name)?.ok_or_else(|| parse_error(format!("{} is missing", self.where_(name))))
    }

    fn opt_int(&self, name: &str) -> Result<Option<i64>, Error> {
        match self.raw(name) {
            None => Ok(None),
            Some(Value::Number(n)) => {
                if let Some(i) = n.as_i64() {
                    return Ok(Some(i));
                }
                match n.as_f64() {
                    Some(f) if f.fract() == 0.0 && f.abs() < 9e15 => Ok(Some(f as i64)),
                    _ => Err(parse_error(format!("{} is not an integer", self.where_(name)))),
                }
            }
            Some(_) => Err(parse_error(format!("{} is not an integer", self.where_(name)))),
        }
    }

    fn int(&self, name: &str) -> Result<i64, Error> {
        self.opt_int(name)?.ok_or_else(|| parse_error(format!("{} is missing", self.where_(name))))
    }

    fn status(&self, name: &str) -> Result<bool, Error> {
        match self.opt_int(name)?.unwrap_or(1) {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(parse_error(format!("{} is {v}: use 0 (off) or 1 (on)", self.where_(name)))),
        }
    }

    fn small(&self, name: &str) -> Result<i32, Error> {
        let v = self.int(name)?;
        i32::try_from(v).map_err(|_| parse_error(format!("{} is out of range", self.where_(name))))
    }

    fn opt_triple(&self, name: &str) -> Result<Option<Vec<f64>>, Error> {
        match self.raw(name) {
            None => Ok(None),
            Some(Value::Array(list)) if list.len() == 3 => {
                let mut out = Vec::with_capacity(3);
                for v in list {
                    match v {
                        Value::Number(n) => out.push(n.as_f64().unwrap_or(f64::NAN)),
                        Value::Null => return Ok(None),
                        _ => {
                            return Err(parse_error(format!(
                                "{} is not a list of three numbers",
                                self.where_(name)
                            )));
                        }
                    }
                }
                Ok(Some(out))
            }
            Some(_) => Err(parse_error(format!("{} is not a list of three numbers", self.where_(name)))),
        }
    }
}

fn dataset(text: &str, limits: &Limits, kind: &str) -> Result<Value, Error> {
    limits.check_bytes(text)?;
    let doc: Value = serde_json::from_str(text).map_err(|e| parse_error(e.to_string()))?;
    let Value::Object(top) = &doc else { return Err(parse_error("the document is not a JSON object")) };
    match top.get("version").and_then(Value::as_str) {
        Some("1.0") => {}
        Some(v) => return Err(Error::Unsupported { what: format!("format version {}", escape(v)) }),
        None => return Err(parse_error("version is missing")),
    }
    match top.get("type").and_then(Value::as_str) {
        Some(t) if t == kind => {}
        Some(t) => return Err(parse_error(format!("dataset type is {}, expected {kind}", escape(t)))),
        None => return Err(parse_error("type is missing")),
    }
    Ok(doc)
}

fn rows<'a>(
    data: &'a Map<String, Value>,
    attributes: Option<&'a Map<String, Value>>,
    limits: &Limits,
) -> Result<Vec<(&'a str, Vec<Row<'a>>)>, Error> {
    let count: usize = data.values().map(|v| v.as_array().map_or(0, Vec::len)).sum();
    Limits::check("elements", limits.elements, count)?;
    let mut out = Vec::new();
    for (component, list) in data {
        let Value::Array(list) = list else {
            return Err(parse_error(format!("{} is not a list", escape(component))));
        };
        let names = attributes.and_then(|a| a.get(component)).and_then(Value::as_array).map(Vec::as_slice);
        let parsed = list
            .iter()
            .enumerate()
            .map(|(i, r)| Row::new(component, i, r, names))
            .collect::<Result<Vec<_>, _>>()?;
        out.push((component.as_str(), parsed));
    }
    Ok(out)
}

fn winding(row: &Row<'_>, name: &str) -> Result<Winding, Error> {
    match row.int(name)? {
        0 => Ok(Winding::Y),
        1 => Ok(Winding::Yn),
        2 => Ok(Winding::D),
        3 => Ok(Winding::Z),
        4 => Ok(Winding::Zn),
        v => Err(parse_error(format!("{} = {v} is not a winding type", row.where_(name)))),
    }
}

fn load_model(row: &Row<'_>) -> Result<LoadModel, Error> {
    match row.opt_int("type")?.unwrap_or(0) {
        0 => Ok(LoadModel::Power),
        1 => Ok(LoadModel::Impedance),
        2 => Ok(LoadModel::Current),
        v => Err(parse_error(format!("{} = {v} is not a load type", row.where_("type")))),
    }
}

/// Read a Power Grid Model input dataset.
pub(crate) fn input(text: &str, limits: &Limits) -> Result<(Model, Vec<VoltageRegulator>), Error> {
    let doc = dataset(text, limits, "input")?;
    if doc.get("is_batch").and_then(Value::as_bool) == Some(true) {
        return Err(Error::Unsupported {
            what: "a batch input dataset; give one input and a batch update".into(),
        });
    }
    let Some(Value::Object(data)) = doc.get("data") else {
        return Err(parse_error("data is missing or not an object"));
    };
    let attributes = doc.get("attributes").and_then(Value::as_object);
    let mut model = Model::default();
    let mut asym_loads = Vec::new();
    let mut asym_gens = Vec::new();
    let mut held: Vec<(i64, Control)> = Vec::new();
    let mut regulators = Vec::new();
    for (component, rows) in rows(data, attributes, limits)? {
        for row in &rows {
            match component {
                "node" => {
                    row.check_known(&["id", "u_rated"])?;
                    model.nodes.push(Node::new(row.int("id")?, Volts(row.f64("u_rated")?)));
                }
                "line" => {
                    row.check_known(&[
                        "id",
                        "from_node",
                        "to_node",
                        "from_status",
                        "to_status",
                        "r1",
                        "x1",
                        "c1",
                        "tan1",
                        "r0",
                        "x0",
                        "c0",
                        "tan0",
                        "i_n",
                    ])?;
                    let parameters = SequenceParameters {
                        r1: Ohms(row.f64("r1")?),
                        x1: Ohms(row.f64("x1")?),
                        c1: Farads(row.opt_f64("c1")?.unwrap_or(0.0)),
                        tan1: row.opt_f64("tan1")?.unwrap_or(0.0),
                        r0: row.opt_f64("r0")?.map(Ohms),
                        x0: row.opt_f64("x0")?.map(Ohms),
                        c0: Farads(row.opt_f64("c0")?.unwrap_or(0.0)),
                        tan0: row.opt_f64("tan0")?.unwrap_or(0.0),
                        neutral: None,
                    };
                    let mut line = Line::with_sequence(
                        row.int("id")?,
                        row.int("from_node")?,
                        row.int("to_node")?,
                        parameters,
                    );
                    line.from_status = row.status("from_status")?;
                    line.to_status = row.status("to_status")?;
                    line.i_rated = row.opt_f64("i_n")?.filter(|v| v.is_finite()).map(Amperes);
                    model.lines.push(line);
                }
                "asym_line" => model.lines.push(asym_line(row)?),
                "link" => {
                    row.check_known(&["id", "from_node", "to_node", "from_status", "to_status"])?;
                    let mut link = Link::new(row.int("id")?, row.int("from_node")?, row.int("to_node")?);
                    link.from_status = row.status("from_status")?;
                    link.to_status = row.status("to_status")?;
                    model.links.push(link);
                }
                "transformer" => model.transformers.push(transformer(row)?),
                "source" => {
                    row.check_known(&[
                        "id",
                        "node",
                        "status",
                        "u_ref",
                        "u_ref_angle",
                        "sk",
                        "rx_ratio",
                        "z01_ratio",
                    ])?;
                    let mut s = Source::new(row.int("id")?, row.int("node")?);
                    s.status = row.status("status")?;
                    s.u_ref_pu = row.f64("u_ref")?;
                    s.angle_rad = row.opt_f64("u_ref_angle")?.unwrap_or(0.0);
                    // Power Grid Model documents an infinite sk as 1e50.
                    s.sk = VoltAmperes(
                        row.opt_f64("sk")?.map_or(1e10, |v| if v.is_infinite() { 1e50 } else { v }),
                    );
                    s.rx_ratio = row.opt_f64("rx_ratio")?.unwrap_or(0.1);
                    s.z01_ratio = row.opt_f64("z01_ratio")?.unwrap_or(1.0);
                    model.sources.push(s);
                }
                "sym_load" | "sym_gen" => {
                    row.check_known(&["id", "node", "status", "type", "p_specified", "q_specified"])?;
                    let load = Load {
                        id: row.int("id")?,
                        node: row.int("node")?,
                        status: row.status("status")?,
                        connection: Connection::Wye,
                        phases: None,
                        p: PowerSpec::Total(row.f64("p_specified")?),
                        q: PowerSpec::Total(row.f64("q_specified")?),
                        model: load_model(row)?,
                        sn: None,
                        control: None,
                        short_circuit: None,
                        storage: None,
                    };
                    if component == "sym_load" { model.loads.push(load) } else { model.generators.push(load) }
                }
                "asym_load" | "asym_gen" => {
                    row.check_known(&["id", "node", "status", "type", "p_specified", "q_specified"])?;
                    let triple = |name| {
                        row.opt_triple(name)?
                            .ok_or_else(|| parse_error(format!("{} is missing", row.where_(name))))
                    };
                    let load = Load {
                        id: row.int("id")?,
                        node: row.int("node")?,
                        status: row.status("status")?,
                        connection: Connection::Wye,
                        phases: None,
                        p: PowerSpec::PerPhase(triple("p_specified")?),
                        q: PowerSpec::PerPhase(triple("q_specified")?),
                        model: load_model(row)?,
                        sn: None,
                        control: None,
                        short_circuit: None,
                        storage: None,
                    };
                    if component == "asym_load" { asym_loads.push(load) } else { asym_gens.push(load) }
                }
                "shunt" => {
                    row.check_known(&["id", "node", "status", "g1", "b1", "g0", "b0"])?;
                    model.shunts.push(Shunt {
                        id: row.int("id")?,
                        node: row.int("node")?,
                        status: row.status("status")?,
                        g1: Siemens(row.f64("g1")?),
                        b1: Siemens(row.f64("b1")?),
                        g0: row.opt_f64("g0")?.map(Siemens),
                        b0: row.opt_f64("b0")?.map(Siemens),
                    });
                }
                "voltage_regulator" => {
                    row.check_known(&["id", "regulated_object", "status", "u_ref", "q_min", "q_max"])?;
                    let generator = row.int("regulated_object")?;
                    let status = row.status("status")?;
                    regulators.push(VoltageRegulator { id: row.int("id")?, generator, status });
                    if status {
                        let limit = |name| row.opt_f64(name).map(|q| q.filter(|q| q.is_finite()));
                        held.push((
                            generator,
                            Control::Voltage {
                                u_pu: row.f64("u_ref")?,
                                node: None,
                                slope_v_per_var: None,
                                q_min_var: limit("q_min")?,
                                q_max_var: limit("q_max")?,
                            },
                        ));
                    }
                }
                c if c.ends_with("_sensor") => sensor(row, &mut model.measurements)?,
                "transformer_tap_regulator" => {
                    row.check_known(&[
                        "id",
                        "regulated_object",
                        "status",
                        "control_side",
                        "u_set",
                        "u_band",
                        "line_drop_compensation_r",
                        "line_drop_compensation_x",
                    ])?;
                    let side = match row.int("control_side")? {
                        0 => Side::From,
                        1 => Side::To,
                        _ => {
                            return Err(Error::Unsupported {
                                what: format!(
                                    "{}: three-winding transformer sides",
                                    row.where_("control_side")
                                ),
                            });
                        }
                    };
                    model.regulators.push(Regulator {
                        id: row.int("id")?,
                        transformer: row.int("regulated_object")?,
                        status: row.status("status")?,
                        side,
                        u_set: Volts(row.f64("u_set")?),
                        u_band: Volts(row.f64("u_band")?),
                        r: Ohms(
                            row.opt_f64("line_drop_compensation_r")?.filter(|x| !x.is_nan()).unwrap_or(0.0),
                        ),
                        x: Ohms(
                            row.opt_f64("line_drop_compensation_x")?.filter(|x| !x.is_nan()).unwrap_or(0.0),
                        ),
                        delay_s: crate::model::default_delay(),
                        step_delay_s: crate::model::default_step_delay(),
                    });
                }
                c if IGNORED.contains(&c) => {}
                other => return Err(Error::Unsupported { what: format!("component {other}") }),
            }
        }
    }
    model.loads.extend(asym_loads);
    model.generators.extend(asym_gens);
    hold(&mut model, held)?;
    Ok((model, regulators))
}

/// A `voltage_regulator` of the input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VoltageRegulator {
    id: i64,
    generator: i64,
    status: bool,
}

/// Give the regulated generators their voltage control, which sets the reactive power.
fn hold(model: &mut Model, held: Vec<(i64, Control)>) -> Result<(), Error> {
    let at: IdMap<i64, usize> = model.generators.iter().enumerate().map(|(i, g)| (g.id, i)).collect();
    for (id, control) in held {
        let Some(generator) = at.get(&id).and_then(|&i| model.generators.get_mut(i)) else {
            return Err(Error::Unsupported {
                what: format!("voltage_regulator of {id}, which is not a generator"),
            });
        };
        if generator.control.replace(control).is_some() {
            return Err(parse_error(format!("generator {id} has two voltage regulators")));
        }
        generator.q = PowerSpec::default();
    }
    Ok(())
}

/// A voltage, power or current sensor as measurements: a `sym_` sensor as one balanced or
/// total measurement, an `asym_` sensor as one measurement per phase sharing its id. Power
/// Grid Model gives a symmetric voltage line to line; gridflow measures phase to earth
/// (its nodes have no neutral), so `u/√3` and `σ/√3`.
fn sensor(row: &Row<'_>, out: &mut Vec<Measurement>) -> Result<(), Error> {
    let component = row.component;
    let asym = component.starts_with("asym_");
    let id = row.int("id")?;
    let object = row.int("measured_object")?;
    // Per phase values of an asym sensor, the single value of a sym one.
    let values = |name: &str| -> Result<Vec<Option<f64>>, Error> {
        if asym {
            Ok(row
                .opt_triple(name)?
                .map_or(vec![None; 3], |v| v.into_iter().map(|x| (!x.is_nan()).then_some(x)).collect()))
        } else {
            Ok(vec![row.opt_f64(name)?.filter(|x| !x.is_nan())])
        }
    };
    let phases: Vec<Option<Terminal>> =
        if asym { Terminal::PHASES.iter().map(|&t| Some(t)).collect() } else { vec![None] };
    let required =
        |v: Option<f64>, name: &str| v.ok_or_else(|| parse_error(format!("{} is missing", row.where_(name))));
    let side = |row: &Row<'_>, allowed: &[i64]| -> Result<Option<Side>, Error> {
        let t = row.int("measured_terminal_type")?;
        if !allowed.contains(&t) {
            let what = match t {
                6..=8 => "three-winding transformer sides",
                9 => "node injections",
                _ => {
                    return Err(parse_error(format!(
                        "{} = {t} is not a terminal type gridflow measures here",
                        row.where_("measured_terminal_type")
                    )));
                }
            };
            return Err(Error::Unsupported {
                what: format!("{}: sensors on {what}", row.where_("measured_terminal_type")),
            });
        }
        Ok(match t {
            0 => Some(Side::From),
            1 => Some(Side::To),
            _ => None,
        })
    };
    match component {
        "sym_voltage_sensor" | "asym_voltage_sensor" => {
            row.check_known(&["id", "measured_object", "u_sigma", "u_measured", "u_angle_measured"])?;
            let scale = if asym { 1.0 } else { 1.0 / 3f64.sqrt() };
            let sigma = row.f64("u_sigma")? * scale;
            for ((t, u), angle) in
                phases.into_iter().zip(values("u_measured")?).zip(values("u_angle_measured")?)
            {
                out.push(Measurement::Voltage {
                    id,
                    node: object,
                    terminal: t,
                    connection: Connection::Wye,
                    u: Volts(required(u, "u_measured")? * scale),
                    sigma: Volts(sigma),
                    angle_rad: angle,
                });
            }
        }
        "sym_power_sensor" | "asym_power_sensor" => {
            row.check_known(&[
                "id",
                "measured_object",
                "measured_terminal_type",
                "power_sigma",
                "p_measured",
                "q_measured",
                "p_sigma",
                "q_sigma",
            ])?;
            let side = side(row, &[0, 1, 2, 3, 4, 5])?;
            let power_sigma = row.opt_f64("power_sigma")?.filter(|x| !x.is_nan());
            let (ps, qs) = (values("p_sigma")?, values("q_sigma")?);
            for (k, ((t, p), q)) in
                phases.into_iter().zip(values("p_measured")?).zip(values("q_measured")?).enumerate()
            {
                // p_sigma and q_sigma together replace power_sigma, the standard deviation of
                // the apparent power: σ_S² = σ_P² + σ_Q², split evenly.
                let (sp, sq) = if let (Some(a), Some(b)) =
                    (ps.get(k).copied().flatten(), qs.get(k).copied().flatten())
                {
                    (a, b)
                } else {
                    let s = required(power_sigma, "power_sigma")? / 2f64.sqrt();
                    (s, s)
                };
                out.push(Measurement::Power {
                    id,
                    element: object,
                    side,
                    terminal: t,
                    p: Watts(required(p, "p_measured")?),
                    q: q.map(Vars),
                    sigma_p: Watts(sp),
                    sigma_q: Some(Vars(sq)),
                });
            }
        }
        "sym_current_sensor" | "asym_current_sensor" => {
            row.check_known(&[
                "id",
                "measured_object",
                "measured_terminal_type",
                "angle_measurement_type",
                "i_sigma",
                "i_measured",
                "i_angle_sigma",
                "i_angle_measured",
            ])?;
            if row.opt_f64("i_angle_sigma")?.is_some_and(f64::is_finite) {
                return Err(Error::Unsupported {
                    what: format!(
                        "{}: current angle measurements; set it to inf to use the magnitude",
                        row.where_("i_angle_sigma")
                    ),
                });
            }
            let side = side(row, &[0, 1])?;
            let sigma = row.f64("i_sigma")?;
            for (t, i) in phases.into_iter().zip(values("i_measured")?) {
                out.push(Measurement::Current {
                    id,
                    element: object,
                    side,
                    terminal: t,
                    i: Amperes(required(i, "i_measured")?),
                    sigma: Amperes(sigma),
                });
            }
        }
        other => return Err(Error::Unsupported { what: format!("component {other}") }),
    }
    Ok(())
}

fn transformer(row: &Row<'_>) -> Result<Transformer, Error> {
    row.check_known(&[
        "id",
        "from_node",
        "to_node",
        "from_status",
        "to_status",
        "u1",
        "u2",
        "sn",
        "uk",
        "pk",
        "i0",
        "p0",
        "winding_from",
        "winding_to",
        "clock",
        "tap_side",
        "tap_pos",
        "tap_min",
        "tap_max",
        "tap_nom",
        "tap_size",
        "r_grounding_from",
        "x_grounding_from",
        "r_grounding_to",
        "x_grounding_to",
        "i0_zero_sequence",
        "p0_zero_sequence",
        "uk_min",
        "uk_max",
        "pk_min",
        "pk_max",
    ])?;
    for name in ["uk_min", "uk_max", "pk_min", "pk_max"] {
        if row.opt_f64(name)?.is_some_and(f64::is_finite) {
            return Err(Error::Unsupported {
                what: format!("{}: tap-dependent short-circuit values", row.where_(name)),
            });
        }
    }
    let (i0, p0) = (row.f64("i0")?, row.f64("p0")?);
    for (name, base) in [("i0_zero_sequence", i0), ("p0_zero_sequence", p0)] {
        if row
            .opt_f64(name)?
            .is_some_and(|v| v.is_finite() && (v - base).abs() > 1e-12 * base.abs().max(1e-300))
        {
            return Err(Error::Unsupported {
                what: format!(
                    "{}: a zero-sequence magnetising branch different from the positive sequence",
                    row.where_(name)
                ),
            });
        }
    }
    let clock = row.int("clock")?;
    let tap = match row.opt_f64("tap_size")? {
        Some(size) => Some(Tap {
            side: if row.opt_int("tap_side")?.unwrap_or(0) == 0 { Side::From } else { Side::To },
            pos: row.small("tap_pos")?,
            min: row.small("tap_min")?,
            max: row.small("tap_max")?,
            nom: row.opt_int("tap_nom")?.map_or(Ok(0), |v| {
                i32::try_from(v)
                    .map_err(|_| parse_error(format!("{} is out of range", row.where_("tap_nom"))))
            })?,
            size: Volts(size),
            angle_deg: 0.0,
        }),
        None => None,
    };
    let earthing = |r: &str, x: &str| -> Result<Impedance, Error> {
        Ok(Impedance { r: Ohms(row.opt_f64(r)?.unwrap_or(0.0)), x: Ohms(row.opt_f64(x)?.unwrap_or(0.0)) })
    };
    Ok(Transformer {
        id: row.int("id")?,
        from: row.int("from_node")?,
        to: row.int("to_node")?,
        from_status: row.status("from_status")?,
        to_status: row.status("to_status")?,
        u1: Volts(row.f64("u1")?),
        u2: Volts(row.f64("u2")?),
        sn: VoltAmperes(row.f64("sn")?),
        uk: row.f64("uk")?,
        pk: Watts(row.f64("pk")?),
        i0,
        p0: Watts(p0),
        winding_from: winding(row, "winding_from")?,
        winding_to: winding(row, "winding_to")?,
        clock: i8::try_from(clock)
            .map_err(|_| parse_error(format!("{} is out of range", row.where_("clock"))))?,
        shift_deg: 0.0,
        tap,
        earthing_from: earthing("r_grounding_from", "x_grounding_from")?,
        earthing_to: earthing("r_grounding_to", "x_grounding_to")?,
        thermal: None,
    })
}

/// An `asym_line`: phase matrices, the neutral (if given) Kron-reduced.
fn asym_line(row: &Row<'_>) -> Result<Line, Error> {
    const CONDUCTORS: [char; 4] = ['a', 'b', 'c', 'n'];
    let mut known = vec!["id", "from_node", "to_node", "from_status", "to_status", "c0", "c1", "i_n"];
    let names: Vec<String> = ["r", "x", "c"]
        .iter()
        .flat_map(|p| {
            CONDUCTORS
                .iter()
                .enumerate()
                .flat_map(move |(i, a)| CONDUCTORS.iter().take(i + 1).map(move |b| format!("{p}_{a}{b}")))
        })
        .collect();
    known.extend(names.iter().map(String::as_str));
    row.check_known(&known)?;
    let has_n = row.opt_f64("r_nn")?.is_some();
    let n = if has_n { 4 } else { 3 };
    let get = |p: &str, i: usize, j: usize| -> Result<f64, Error> {
        let (i, j) = if i >= j { (i, j) } else { (j, i) };
        let (Some(a), Some(b)) = (CONDUCTORS.get(i), CONDUCTORS.get(j)) else { return Ok(0.0) };
        row.f64(&format!("{p}_{a}{b}"))
    };
    let mut z = Dense::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            z.set(i, j, C::new(get("r", i, j)?, get("x", i, j)?));
        }
    }
    let z = if has_n { z.schur(&[0, 1, 2], &[3]) } else { z };
    let c_f = if row.opt_f64("c_aa")?.is_some() {
        let mut c = vec![vec![0.0; 3]; 3];
        for (i, r) in c.iter_mut().enumerate() {
            for (j, v) in r.iter_mut().enumerate() {
                *v = get("c", i, j)?;
            }
        }
        Some(c)
    } else if let (Some(c0), Some(c1)) = (row.opt_f64("c0")?, row.opt_f64("c1")?) {
        let (s, m) = ((2.0 * c1 + c0) / 3.0, (c0 - c1) / 3.0);
        Some((0..3).map(|i| (0..3).map(|j| if i == j { s } else { m }).collect()).collect())
    } else {
        None
    };
    let matrix = MatrixParameters {
        conductors: Terminal::PHASES.to_vec(),
        r_ohm: (0..3).map(|i| (0..3).map(|j| z.get(i, j).re).collect()).collect(),
        x_ohm: (0..3).map(|i| (0..3).map(|j| z.get(i, j).im).collect()).collect(),
        c_f,
    };
    let mut line = Line::with_matrix(row.int("id")?, row.int("from_node")?, row.int("to_node")?, matrix);
    line.from_status = row.status("from_status")?;
    line.to_status = row.status("to_status")?;
    line.i_rated = row.opt_f64("i_n")?.filter(|v| v.is_finite()).map(Amperes);
    Ok(line)
}

/// Per scenario a status, `None` to keep the grid's.
type Statuses = Vec<Option<bool>>;

/// Read a Power Grid Model batch update dataset for `model`. Rows without an id refer to the
/// component at the same position in the input.
pub(crate) fn update(
    text: &str,
    model: &Model,
    regulators: &[VoltageRegulator],
    limits: &Limits,
) -> Result<Batch, Error> {
    let doc = dataset(text, limits, "update")?;
    let attributes = doc.get("attributes").and_then(Value::as_object);
    let scenarios: Vec<&Map<String, Value>> = match doc.get("data") {
        Some(Value::Array(list)) => {
            Limits::check("scenarios", limits.scenarios, list.len())?;
            list.iter()
                .map(|v| v.as_object().ok_or_else(|| parse_error("a scenario is not an object")))
                .collect::<Result<_, _>>()?
        }
        Some(Value::Object(one)) => vec![one],
        _ => return Err(parse_error("data is missing")),
    };
    let sym_loads: Vec<i64> =
        model.loads.iter().filter(|l| matches!(l.p, PowerSpec::Total(_))).map(|l| l.id).collect();
    let asym_loads: Vec<i64> =
        model.loads.iter().filter(|l| matches!(l.p, PowerSpec::PerPhase(_))).map(|l| l.id).collect();
    let sym_gens: Vec<i64> =
        model.generators.iter().filter(|l| matches!(l.p, PowerSpec::Total(_))).map(|l| l.id).collect();
    let asym_gens: Vec<i64> =
        model.generators.iter().filter(|l| matches!(l.p, PowerSpec::PerPhase(_))).map(|l| l.id).collect();
    let sources: Vec<i64> = model.sources.iter().map(|s| s.id).collect();
    let lines: Vec<i64> = model.lines.iter().filter(|l| l.sequence.is_some()).map(|l| l.id).collect();
    let asym_lines: Vec<i64> = model.lines.iter().filter(|l| l.matrix.is_some()).map(|l| l.id).collect();
    let links: Vec<i64> = model.links.iter().map(|l| l.id).collect();
    let transformers: Vec<i64> = model.transformers.iter().map(|t| t.id).collect();
    let count = scenarios.len();
    // Per switched branch: from and to status per scenario, `None` keeps the grid's.
    let mut branch_statuses: Vec<(i64, Statuses, Statuses)> = Vec::new();
    let mut branch_at: IdMap<i64, usize> = IdMap::default();
    // Dense columns per element, in order of first appearance; NaN keeps the grid's value.
    let mut appliances: Vec<(bool, Accumulator)> = Vec::new();
    let mut load_at: IdMap<i64, usize> = IdMap::default();
    let mut generator_at: IdMap<i64, usize> = IdMap::default();
    let mut source_profiles: Vec<SourceProfile> = Vec::new();
    let mut source_at: IdMap<i64, usize> = IdMap::default();
    for (k, data) in scenarios.into_iter().enumerate() {
        for (component, rows) in rows(data, attributes, limits)? {
            for row in &rows {
                let id = |order: &[i64]| -> Result<i64, Error> {
                    match row.opt_int("id")? {
                        Some(id) => Ok(id),
                        None => order.get(row.index).copied().ok_or_else(|| {
                            parse_error(format!("{} has no id and no matching input row", row.where_("id")))
                        }),
                    }
                };
                match component {
                    "sym_load" | "sym_gen" | "asym_load" | "asym_gen" => {
                        row.check_known(&["id", "status", "p_specified", "q_specified"])?;
                        let order = match component {
                            "sym_load" => &sym_loads,
                            "asym_load" => &asym_loads,
                            "sym_gen" => &sym_gens,
                            _ => &asym_gens,
                        };
                        let generator = component.ends_with("gen");
                        let width = if component.starts_with("sym") { 1 } else { 3 };
                        let id = id(order)?;
                        let at = *if generator { &mut generator_at } else { &mut load_at }
                            .entry(id)
                            .or_insert_with(|| {
                                appliances.push((generator, Accumulator::new(id)));
                                appliances.len() - 1
                            });
                        let Some((_, acc)) = appliances.get_mut(at) else { continue };
                        if let Some(status) = row.opt_int("status")?.filter(|&s| s != -128) {
                            acc.status.resize(count, None);
                            if let Some(x) = acc.status.get_mut(k) {
                                *x = Some(status != 0);
                            }
                        }
                        // Power Grid Model ignores the reactive power of a regulated generator.
                        let regulated = generator && regulators.iter().any(|r| r.status && r.generator == id);
                        for (name, column) in [("p_specified", &mut acc.p), ("q_specified", &mut acc.q)] {
                            if regulated && name == "q_specified" {
                                continue;
                            }
                            let values: Option<Vec<f64>> = if width == 1 {
                                row.opt_f64(name)?.map(|v| vec![v])
                            } else {
                                row.opt_triple(name)?
                            };
                            if let Some(values) = values {
                                column.resize(count * width, f64::NAN);
                                for (dst, v) in column.iter_mut().skip(k * width).take(width).zip(values) {
                                    *dst = v;
                                }
                            }
                        }
                    }
                    "voltage_regulator" => {
                        row.check_known(&["id", "status", "u_ref", "q_min", "q_max"])?;
                        let order: Vec<i64> = regulators.iter().map(|r| r.id).collect();
                        let id = id(&order)?;
                        let Some(regulator) = regulators.iter().find(|r| r.id == id) else {
                            return Err(parse_error(format!("there is no voltage_regulator {id}")));
                        };
                        let switched =
                            row.opt_int("status")?.is_some_and(|s| s != -128 && (s != 0) != regulator.status);
                        let limit = |name| row.opt_f64(name).map(|q| q.is_some_and(|q| !q.is_nan()));
                        if switched || limit("q_min")? || limit("q_max")? {
                            return Err(Error::Unsupported {
                                what: format!(
                                    "{}: the status or limits of a voltage regulator in a batch",
                                    row.where_("id")
                                ),
                            });
                        }
                        let Some(u) = row.opt_f64("u_ref")?.filter(|_| regulator.status) else { continue };
                        let id = regulator.generator;
                        let at = *generator_at.entry(id).or_insert_with(|| {
                            appliances.push((true, Accumulator::new(id)));
                            appliances.len() - 1
                        });
                        let Some((_, acc)) = appliances.get_mut(at) else { continue };
                        acc.u.resize(count, f64::NAN);
                        if let Some(x) = acc.u.get_mut(k) {
                            *x = u;
                        }
                    }
                    "source" => {
                        row.check_known(&["id", "status", "u_ref", "u_ref_angle"])?;
                        if row.opt_int("status")?.is_some_and(|s| s != -128) {
                            return Err(Error::Unsupported {
                                what: format!("{}: switching sources in a batch", row.where_("status")),
                            });
                        }
                        let id = id(&sources)?;
                        let at = *source_at.entry(id).or_insert_with(|| {
                            source_profiles.push(SourceProfile::new(id));
                            source_profiles.len() - 1
                        });
                        let Some(profile) = source_profiles.get_mut(at) else { continue };
                        for (name, column) in
                            [("u_ref", &mut profile.u_ref_pu), ("u_ref_angle", &mut profile.angle_rad)]
                        {
                            if let Some(v) = row.opt_f64(name)? {
                                let column = column.get_or_insert_with(|| vec![f64::NAN; count]);
                                if let Some(x) = column.get_mut(k) {
                                    *x = v;
                                }
                            }
                        }
                    }
                    "line" | "asym_line" | "link" | "transformer" => {
                        row.check_known(&["id", "from_status", "to_status"])?;
                        let id = id(match component {
                            "line" => &lines,
                            "asym_line" => &asym_lines,
                            "link" => &links,
                            _ => &transformers,
                        })?;
                        let at = *branch_at.entry(id).or_insert_with(|| {
                            branch_statuses.push((id, vec![None; count], vec![None; count]));
                            branch_statuses.len() - 1
                        });
                        let Some((_, from, to)) = branch_statuses.get_mut(at) else { continue };
                        for (name, column) in [("from_status", from), ("to_status", to)] {
                            if let (Some(status), Some(x)) =
                                (row.opt_int(name)?.filter(|&s| s != -128), column.get_mut(k))
                            {
                                *x = Some(status != 0);
                            }
                        }
                    }
                    other => return Err(Error::Unsupported { what: format!("batch updates of {other}") }),
                }
            }
        }
    }
    let mut batch = Batch::new(count);
    for (generator, acc) in appliances {
        let list = if generator { &model.generators } else { &model.loads };
        let grid_status = list.iter().find(|l| l.id == acc.id).is_none_or(|l| l.status);
        let mut profile = Profile::new(acc.id);
        if !acc.status.is_empty() {
            profile.status = Some(acc.status.iter().map(|s| s.unwrap_or(grid_status)).collect());
        }
        if !acc.p.is_empty() {
            profile.p_w = Some(acc.p);
        }
        if !acc.q.is_empty() {
            profile.q_var = Some(acc.q);
        }
        if !acc.u.is_empty() {
            profile.u_pu = Some(acc.u);
        }
        batch = if generator { batch.generator(profile) } else { batch.load(profile) };
    }
    for profile in source_profiles {
        batch = batch.source(profile);
    }
    let index = crate::solve::batch::branch_index(model);
    for (id, from, to) in branch_statuses {
        // An unknown id is reported by the batch's validation.
        let (gf, gt) = index.get(&id).and_then(|b| b.status(model)).unwrap_or((true, true));
        let mut profile = BranchProfile::new(id);
        if from.iter().any(Option::is_some) {
            profile = profile.from_status(from.iter().map(|s| s.unwrap_or(gf)).collect());
        }
        if to.iter().any(Option::is_some) {
            profile = profile.to_status(to.iter().map(|s| s.unwrap_or(gt)).collect());
        }
        batch = batch.branch(profile);
    }
    Ok(batch)
}

/// The columns of one load or generator while reading an update; empty until a scenario sets
/// the field.
struct Accumulator {
    id: i64,
    status: Vec<Option<bool>>,
    p: Vec<f64>,
    q: Vec<f64>,
    /// Set points of the generator's voltage regulator.
    u: Vec<f64>,
}

impl Accumulator {
    fn new(id: i64) -> Accumulator {
        Accumulator { id, status: Vec::new(), p: Vec::new(), q: Vec::new(), u: Vec::new() }
    }
}

//! pandapower's JSON: an object with the network under `_object`, every table in it a text
//! that holds the columns, the index and the rows (pandas' orientation `split`), and objects
//! such as controllers with their attributes as text again.

use super::{ColumnKind, Controller, FORMAT, Network, READ, Table, column_kind, number};
use crate::Limits;
use crate::error::Error;
use core::fmt;
use serde::Deserialize;
use serde::de::{DeserializeOwned, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use std::borrow::Cow;

fn parse_error(message: impl Into<String>) -> Error {
    Error::Parse { format: FORMAT, message: message.into() }
}

const EXPECTED: &str = "expected the JSON text of a network; write one with pandapower.to_json(net, path), \
                        without an encryption key";

/// JSON as Python writes it: `NaN`, `Infinity` and `-Infinity`, which JSON does not have, are
/// read as `null`.
fn parse<T: DeserializeOwned>(text: &str) -> serde_json::Result<T> {
    serde_json::from_str(text).or_else(|e| match without_nan(text) {
        Cow::Owned(text) => serde_json::from_str(&text),
        Cow::Borrowed(_) => Err(e),
    })
}

fn without_nan(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let (mut from, mut quoted, mut escaped) = (0, false, false);
    for (at, byte) in text.bytes().enumerate() {
        if quoted {
            quoted = escaped || byte != b'"';
            escaped = !escaped && byte == b'\\';
        } else if byte == b'"' {
            quoted = true;
        } else if matches!(byte, b'N' | b'I' | b'-') && at >= from {
            let rest = &text[at..];
            if let Some(word) = ["NaN", "Infinity", "-Infinity"].iter().find(|w| rest.starts_with(**w)) {
                out.push_str(&text[from..at]);
                out.push_str("null");
                from = at + word.len();
            }
        }
    }
    if from == 0 {
        return Cow::Borrowed(text);
    }
    out.push_str(&text[from..]);
    Cow::Owned(out)
}

/// A value of a table.
enum Cell {
    Blank,
    Number(f64),
    Text(String),
    Object(Map<String, Value>),
}

impl<'de> Deserialize<'de> for Cell {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Cell, D::Error> {
        struct CellVisitor;
        impl<'de> Visitor<'de> for CellVisitor {
            type Value = Cell;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a value of a table")
            }
            fn visit_unit<E>(self) -> Result<Cell, E> {
                Ok(Cell::Blank)
            }
            fn visit_bool<E>(self, v: bool) -> Result<Cell, E> {
                Ok(Cell::Number(f64::from(u8::from(v))))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Cell, E> {
                Ok(Cell::Number(v as f64))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Cell, E> {
                Ok(Cell::Number(v as f64))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Cell, E> {
                Ok(Cell::Number(v))
            }
            fn visit_str<E>(self, v: &str) -> Result<Cell, E> {
                Ok(Cell::Text(v.to_owned()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Cell, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Cell::Blank)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Cell, A::Error> {
                let mut out = Map::new();
                while let Some((key, value)) = map.next_entry()? {
                    out.insert(key, value);
                }
                Ok(Cell::Object(out))
            }
        }
        deserializer.deserialize_any(CellVisitor)
    }
}

/// A table as pandas writes it.
#[derive(Deserialize)]
struct Frame {
    columns: Vec<Value>,
    index: Vec<Value>,
    data: Vec<Vec<Cell>>,
}

fn index_of(value: &Value) -> f64 {
    value.as_f64().or_else(|| value.as_str()?.trim().parse().ok()).unwrap_or(f64::NAN)
}

/// The frame of a table; `None` for an entry that is none.
fn frame(name: &str, entry: &Value) -> Result<Option<Frame>, Error> {
    let Some(entry) = entry.as_object() else { return Ok(None) };
    if entry.get("_class").and_then(Value::as_str) != Some("DataFrame") {
        return Ok(None);
    }
    let Some(text) = entry.get("_object").and_then(Value::as_str) else {
        return Err(parse_error(format!("table {name} is not stored as text; {EXPECTED}")));
    };
    let frame: Frame = parse(text).map_err(|e| parse_error(format!("table {name}: {e}; {EXPECTED}")))?;
    if frame.index.len() != frame.data.len() {
        return Err(parse_error(format!(
            "table {name} has {} rows for {} indices",
            frame.data.len(),
            frame.index.len()
        )));
    }
    if let Some(k) = frame.data.iter().position(|row| row.len() != frame.columns.len()) {
        return Err(parse_error(format!("table {name}: row {k} has not one value per column")));
    }
    Ok(Some(frame))
}

/// The columns of a frame the conversion reads.
fn table(frame: Frame) -> Table {
    let index: Vec<f64> = frame.index.iter().map(index_of).collect();
    let kinds: Vec<Option<ColumnKind>> =
        frame.columns.iter().map(|c| c.as_str().and_then(column_kind)).collect();
    let mut numbers: Vec<Vec<f64>> = kinds.iter().map(|_| Vec::new()).collect();
    let mut texts: Vec<Vec<Option<String>>> = kinds.iter().map(|_| Vec::new()).collect();
    let mut odd: Vec<Vec<(usize, String)>> = kinds.iter().map(|_| Vec::new()).collect();
    for (k, row) in frame.data.into_iter().enumerate() {
        let columns = kinds.iter().zip(&mut odd).zip(numbers.iter_mut().zip(&mut texts));
        for (cell, ((kind, odd), (numbers, texts))) in row.into_iter().zip(columns) {
            match kind {
                None => {}
                Some(ColumnKind::Text) => texts.push(match cell {
                    Cell::Text(text) => Some(text),
                    Cell::Number(x) => Some(x.to_string()),
                    Cell::Blank | Cell::Object(_) => None,
                }),
                Some(ColumnKind::Number) => numbers.push(match cell {
                    Cell::Number(x) => x,
                    Cell::Blank | Cell::Object(_) => f64::NAN,
                    Cell::Text(text) => number(&text).unwrap_or_else(|| {
                        odd.push((k, text));
                        f64::NAN
                    }),
                }),
            }
        }
    }
    let mut out = Table::new(index);
    for (((column, kind), odd), (numbers, texts)) in
        frame.columns.iter().zip(&kinds).zip(odd).zip(numbers.into_iter().zip(texts))
    {
        let column = column.as_str().unwrap_or_default();
        out = match kind {
            None => out,
            Some(ColumnKind::Number) => out.numbers(column, numbers).with_odd(column, odd),
            Some(ColumnKind::Text) => out.texts(column, texts),
        };
    }
    out
}

/// A stored value: numpy's scalars and arrays are wrapped in an object.
fn plain(value: &Value) -> &Value {
    match value.get("_object") {
        Some(inner) => plain(inner),
        None => value,
    }
}

/// A controller from its stored object; `None` for one without a class.
fn controller(
    index: f64,
    in_service: bool,
    object: &Map<String, Value>,
) -> Result<Option<Controller>, Error> {
    let text = |key: &str| object.get(key).and_then(Value::as_str);
    let Some(class) = text("_class") else { return Ok(None) };
    let on_transformers = text("_module").is_some_and(|m| m.contains(".controller.trafo"));
    let attributes: Map<String, Value> = match object.get("_object") {
        Some(Value::String(text)) => match parse(text) {
            Ok(attributes) => attributes,
            Err(e) if on_transformers || class == "DiscreteTapControl" => {
                return Err(parse_error(format!("controller {index}: {e}; {EXPECTED}")));
            }
            Err(_) => Map::new(),
        },
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    };
    let given = |key: &str| attributes.get(key).map(plain).filter(|v| !v.is_null());
    let name = |keys: [&str; 2]| keys.iter().find_map(|k| given(k)?.as_str()).map(str::to_owned);
    let float = |key: &str| match given(key) {
        Some(Value::String(text)) => number(text).unwrap_or(f64::NAN),
        Some(value) => value.as_f64().unwrap_or(f64::NAN),
        None => f64::NAN,
    };
    // pandapower 2 names the table and the index differently.
    let element_index = given("element_index").or_else(|| given("tid")).map(|value| {
        let list = value.as_array().map_or(core::slice::from_ref(value), Vec::as_slice);
        list.iter().map(plain).filter_map(Value::as_f64).map(|i| i as i64).collect()
    });
    Ok(Some(Controller {
        index: if index.is_finite() { index as i64 } else { -1 },
        in_service,
        class: class.to_owned(),
        moves_taps: on_transformers || attributes.contains_key("tap_side_coeff"),
        element: name(["element", "trafotable"]).unwrap_or_else(|| "trafo".to_owned()),
        element_index,
        side: name(["side", "side"]).unwrap_or_default(),
        vm_lower_pu: float("vm_lower_pu"),
        vm_upper_pu: float("vm_upper_pu"),
    }))
}

fn controllers(frame: &Frame) -> Result<Vec<Controller>, Error> {
    let column = |name: &str| frame.columns.iter().position(|c| c.as_str() == Some(name));
    let Some(object) = column("object") else { return Ok(Vec::new()) };
    let service = column("in_service");
    let rows = frame.data.iter().zip(&frame.index);
    rows.filter_map(|(row, index)| {
        let on = service
            .and_then(|k| row.get(k))
            .is_none_or(|cell| matches!(cell, Cell::Number(x) if *x != 0.0 && !x.is_nan()));
        match row.get(object) {
            Some(Cell::Object(map)) => controller(index_of(index), on, map).transpose(),
            _ => None,
        }
    })
    .collect()
}

pub(super) fn network(text: &str, limits: &Limits) -> Result<Network, Error> {
    limits.check_bytes(text)?;
    if !text.trim_start().starts_with('{') {
        return Err(parse_error(format!("this is not a JSON object: {EXPECTED}")));
    }
    let outer: Value = parse(text).map_err(|e| parse_error(format!("{e}; {EXPECTED}")))?;
    let tables = outer
        .get("_object")
        .and_then(Value::as_object)
        .filter(|_| outer.get("_class").and_then(Value::as_str) == Some("pandapowerNet"))
        .ok_or_else(|| parse_error(format!("there is no pandapowerNet in this text: {EXPECTED}")))?;
    let frequency = tables.get("f_hz").map(plain).and_then(Value::as_f64);
    let mut net = Network::new(frequency.unwrap_or(50.0));
    for &name in READ {
        if let Some(found) = tables.get(name) {
            if let Some(frame) = frame(name, found)? {
                net = net.table(name, table(frame));
            }
        }
    }
    if let Some(found) = tables.get("controller") {
        net.controllers =
            frame("controller", found)?.as_ref().map(controllers).transpose()?.unwrap_or_default();
    }
    Ok(net)
}

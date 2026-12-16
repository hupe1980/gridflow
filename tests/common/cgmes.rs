//! Hand-written CGMES 3.0 documents: one RDF document with every profile's attributes.

use std::fmt::Write as _;

/// A value of an attribute.
#[derive(Clone, Copy)]
pub enum V<'a> {
    N(f64),
    B(bool),
    /// A reference to another object by its id.
    R(&'a str),
    /// An enumeration value, `Kind.value`.
    E(&'a str),
}

/// A CGMES 3.0 document under construction.
#[derive(Default)]
pub struct Doc {
    body: String,
    next: u32,
}

impl Doc {
    /// Add an object of `class` named `name`; returns its mRID.
    pub fn add(&mut self, class: &str, name: &str, fields: &[(&str, V<'_>)]) -> String {
        self.next += 1;
        let id = format!("00000000-0000-4000-8000-{:012}", self.next);
        let _ = write!(
            self.body,
            "<cim:{class} rdf:ID=\"_{id}\">\n<cim:IdentifiedObject.mRID>{id}</cim:IdentifiedObject.mRID>\n\
             <cim:IdentifiedObject.name>{name}</cim:IdentifiedObject.name>\n"
        );
        for (attribute, value) in fields {
            let _ = match value {
                V::N(x) => writeln!(self.body, "<cim:{attribute}>{x}</cim:{attribute}>"),
                V::B(b) => writeln!(self.body, "<cim:{attribute}>{b}</cim:{attribute}>"),
                V::R(r) => writeln!(self.body, "<cim:{attribute} rdf:resource=\"#_{r}\"/>"),
                V::E(e) => {
                    writeln!(self.body, "<cim:{attribute} rdf:resource=\"http://iec.ch/TC57/CIM100#{e}\"/>")
                }
            };
        }
        let _ = writeln!(self.body, "</cim:{class}>");
        id
    }

    /// A topological node at `kv`.
    pub fn node(&mut self, name: &str, kv: f64) -> String {
        let base = self.add("BaseVoltage", &format!("{kv} kV"), &[("BaseVoltage.nominalVoltage", V::N(kv))]);
        self.add("TopologicalNode", name, &[("TopologicalNode.BaseVoltage", V::R(&base))])
    }

    /// A terminal of `equipment` at `node`, number `sequence`.
    pub fn terminal(&mut self, equipment: &str, node: &str, sequence: u32) -> String {
        self.add(
            "Terminal",
            &format!("T{sequence}"),
            &[
                ("Terminal.ConductingEquipment", V::R(equipment)),
                ("Terminal.TopologicalNode", V::R(node)),
                ("ACDCTerminal.sequenceNumber", V::N(f64::from(sequence))),
                ("ACDCTerminal.connected", V::B(true)),
            ],
        )
    }

    /// An external network holding `kv` at `node`, the slack of its island.
    pub fn slack(&mut self, node: &str, kv: f64) -> String {
        let grid = self.add(
            "ExternalNetworkInjection",
            "grid",
            &[
                ("ExternalNetworkInjection.p", V::N(0.0)),
                ("ExternalNetworkInjection.q", V::N(0.0)),
                ("ExternalNetworkInjection.referencePriority", V::N(1.0)),
                ("RegulatingCondEq.controlEnabled", V::B(true)),
            ],
        );
        let t = self.terminal(&grid, node, 1);
        let control = self.add(
            "RegulatingControl",
            "grid control",
            &[
                ("RegulatingControl.Terminal", V::R(&t)),
                ("RegulatingControl.mode", V::E("RegulatingControlModeKind.voltage")),
                ("RegulatingControl.targetValue", V::N(kv)),
                ("RegulatingControl.targetValueUnitMultiplier", V::E("UnitMultiplier.k")),
                ("RegulatingControl.enabled", V::B(true)),
            ],
        );
        self.body = self.body.replacen(
            "<cim:RegulatingCondEq.controlEnabled>true</cim:RegulatingCondEq.controlEnabled>\n",
            &format!(
                "<cim:RegulatingCondEq.controlEnabled>true</cim:RegulatingCondEq.controlEnabled>\n\
                 <cim:RegulatingCondEq.RegulatingControl rdf:resource=\"#_{control}\"/>\n"
            ),
            1,
        );
        grid
    }

    /// A load of `p` MW and `q` Mvar at `node`, its response given as shares of constant
    /// power, current and impedance.
    pub fn load(&mut self, node: &str, p: f64, q: f64, shares: [f64; 3]) -> String {
        let response = self.add(
            "LoadResponseCharacteristic",
            "response",
            &[
                ("LoadResponseCharacteristic.exponentModel", V::B(false)),
                ("LoadResponseCharacteristic.pConstantPower", V::N(shares[0])),
                ("LoadResponseCharacteristic.qConstantPower", V::N(shares[0])),
                ("LoadResponseCharacteristic.pConstantCurrent", V::N(shares[1])),
                ("LoadResponseCharacteristic.qConstantCurrent", V::N(shares[1])),
                ("LoadResponseCharacteristic.pConstantImpedance", V::N(shares[2])),
                ("LoadResponseCharacteristic.qConstantImpedance", V::N(shares[2])),
            ],
        );
        let load = self.add(
            "EnergyConsumer",
            "load",
            &[
                ("EnergyConsumer.p", V::N(p)),
                ("EnergyConsumer.q", V::N(q)),
                ("EnergyConsumer.LoadResponse", V::R(&response)),
            ],
        );
        self.terminal(&load, node, 1);
        load
    }

    /// A line with series impedance `r + jx` ohm and charging `b` S between two nodes.
    pub fn line(&mut self, a: &str, b: &str, r: f64, x: f64, bch: f64) -> String {
        let line = self.add(
            "ACLineSegment",
            "line",
            &[
                ("ACLineSegment.r", V::N(r)),
                ("ACLineSegment.x", V::N(x)),
                ("ACLineSegment.bch", V::N(bch)),
                ("ACLineSegment.gch", V::N(0.0)),
            ],
        );
        self.terminal(&line, a, 1);
        self.terminal(&line, b, 2);
        line
    }

    /// The document.
    pub fn text(&self) -> String {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<rdf:RDF \
             xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" \
             xmlns:cim=\"http://iec.ch/TC57/CIM100#\">\n{}</rdf:RDF>\n",
            self.body
        )
    }
}

/// A transformer end: rated voltage kV, rated power MVA, `r + jx` ohm and `g + jb` S at the
/// rated voltage, clock number and connection.
pub struct End<'a> {
    pub node: &'a str,
    pub u: f64,
    pub s: f64,
    pub z: (f64, f64),
    pub y: (f64, f64),
    pub clock: i32,
    pub connection: &'a str,
}

impl Doc {
    /// A transformer with its ends; returns the transformer and the end ids.
    pub fn transformer(&mut self, ends: &[End<'_>]) -> (String, Vec<String>) {
        let pt = self.add("PowerTransformer", "transformer", &[]);
        let mut ids = Vec::new();
        for (k, e) in ends.iter().enumerate() {
            let number = u32::try_from(k + 1).unwrap_or(1);
            let t = self.terminal(&pt, e.node, number);
            let kind = format!("WindingConnection.{}", e.connection);
            ids.push(self.add(
                "PowerTransformerEnd",
                &format!("end {number}"),
                &[
                    ("PowerTransformerEnd.PowerTransformer", V::R(&pt)),
                    ("TransformerEnd.Terminal", V::R(&t)),
                    ("TransformerEnd.endNumber", V::N(f64::from(number))),
                    ("PowerTransformerEnd.ratedU", V::N(e.u)),
                    ("PowerTransformerEnd.ratedS", V::N(e.s)),
                    ("PowerTransformerEnd.r", V::N(e.z.0)),
                    ("PowerTransformerEnd.x", V::N(e.z.1)),
                    ("PowerTransformerEnd.g", V::N(e.y.0)),
                    ("PowerTransformerEnd.b", V::N(e.y.1)),
                    ("PowerTransformerEnd.phaseAngleClock", V::N(f64::from(e.clock))),
                    ("PowerTransformerEnd.connectionKind", V::E(&kind)),
                ],
            ));
        }
        (pt, ids)
    }
}

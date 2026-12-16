"""The ENTSO-E CGMES conformity models read by gridflow against their published results.

The test configurations of the CGMES Conformity Assessment Scheme 3.0.3 are not stored here
(their licence does not allow it): give the folder ``v3.0`` of the extracted release 3.0.3 in
``CGMES_CONFORMITY`` and the folder of the 2.4.15 release 2.0 in ``CGMES_CONFORMITY_2``; without
them the check is skipped. Each model's state variables (SV) are
its reference: node voltages in kV and degrees. gridflow reads the equipment, topology and
steady-state hypothesis, ignores the state variables, solves, and must agree in every node
both supply within 1e-3 pu and 0.1 degree, or refuse the model by name.

Two differences of the published results are known and reported, not counted:

- they ignore the phase displacement of a transformer's clock number (MiniGrid's Dy5 puts its
  low side 150 degrees behind in gridflow, by IEC 60076-1, and in no published angle), so
  angles are compared modulo 30 degrees;
- they ignore ``Equipment.inService`` (SmallGrid's out-of-service line still carries power in
  the results), so nodes gridflow leaves unsupplied but the results energize are counted
  apart.
"""

from __future__ import annotations

import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import gridflow

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
MODELS = [
    "PowerFlow/PowerFlow",
    "PST/PST_PhaseTapChangerLinear_Type1",
    "PST/PST_PhaseTapChangerLinear_Type2",
    "PST/PST_PhaseTapChangerTable_Type3",
    "MiniGrid/MiniGrid-Merged",
    "SmallGrid/SmallGrid-Merged",
    "MicroGrid/MicroGid-BaseCase/MicroGrid-BaseCase-Merged",
    "Svedala/Svedala-Merged",
    "RealGrid/RealGrid-Merged",
    "FullGrid/FullGrid-Merged",
]
# The CGMES 2.4.15 conformity models (release 2.0), zip archives with their boundary sets,
# relative to ``CGMES_CONFORMITY_2``.
MODELS_2 = {
    "PST linear 1": ["PST_PTChLin_PTE1_PSEI.zip"],
    "PST linear 2": ["PST_PTChLin_PTE2_PSEI.zip"],
    "PST table": ["PST_PTChTab_PTE2_PSEI.zip"],
    "MiniGrid": [
        "MiniGrid/BusBranch/CGMES_v2.4.15_MiniGridTestConfiguration_BaseCase_v3.zip",
        "MiniGrid/BusBranch/CGMES_v2.4.15_MiniGridTestConfiguration_Boundary_v3.zip",
    ],
    "SmallGrid": [
        "SmallGrid/BusBranch/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip",
        "SmallGrid/BusBranch/CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip",
    ],
    "MicroGrid": [
        "MicroGrid/BaseCase_BC/CGMES_v2.4.15_MicroGridTestConfiguration_BC_Assembled_v2.zip",
        "MicroGrid/BaseCase_BC/CGMES_v2.4.15_MicroGridTestConfiguration_BD_v2.zip",
    ],
    "RealGrid": ["RealGrid/CGMES_v2.4.15_RealGridTestConfiguration_v2.zip"],
    "TransformerLineTest": ["TransformerLineTest.zip"],
}
# Models whose published results disagree with their own steady-state hypothesis: compared,
# reported, not required to agree. RealGrid: a machine at -1.41 MW in the hypothesis carries
# +3.85 MW in the results. SmallGrid: a line out of service carries power in the results. PST
# linear 1 of 2.4.15: the results move its phase shifter by its active-power control to step 2,
# gridflow holds the hypothesis's step 4 (an assumption it lists). Svedala: the results hold
# FT41_SVC at exactly its target although its RegulatingControl is disabled. MicroGrid of
# 2.4.15: the results move two taps by their control (SvTapStep: BE-TR2_1 to 16, BE-TR2_3 to
# 18; the hypothesis has 10 and 14) and run NL-G2 and NL-G3 below their minQ of 0; with the
# published steps and without limits gridflow agrees within 2.1e-4 pu.
INCONSISTENT = {
    "2.4.15 MicroGrid",
    "Svedala/Svedala-Merged",
    "RealGrid/RealGrid-Merged",
    "SmallGrid/SmallGrid-Merged",
    "2.4.15 PST linear 1",
}


def objects(documents: list[str]) -> dict[str, dict[str, str]]:
    """Every object of the model's documents by id: its class and attributes."""
    out: dict[str, dict[str, str]] = {}
    for text in documents:
        for element in ET.fromstring(text):
            mrid = (element.get(RDF + "ID") or element.get(RDF + "about") or "").lstrip("#_")
            entry = out.setdefault(mrid, {"class": element.tag.split("}")[1]})
            for child in element:
                name = child.tag.split("}")[1].split(".", 1)[-1]
                entry[name] = child.text or child.get(RDF + "resource", "").lstrip("#_")
    return out


def compare(paths: list[str], limits: bool = True) -> tuple[str, float, float, int, int]:
    """Refused (with the reason) or the largest magnitude and angle differences, the nodes
    compared and the nodes only the results energize, for a model in folders or zip archives
    (with its boundary set)."""
    documents = [d for p in paths for d in gridflow._cgmes_documents(p)]
    started = time.perf_counter()
    try:
        # The published results keep reactive limits; so does the comparison.
        grid = gridflow.Grid.from_cgmes(documents, enforce_q_lims=limits)
    except gridflow.Error as e:
        return (
            "refused: " + str(e).splitlines()[1].strip().removeprefix("- "),
            0.0,
            0.0,
            0,
            0,
        )
    loaded = time.perf_counter() - started
    solution = grid.solve()
    at_limit = int(sum(solution.appliances["limited"]))
    data = objects(documents)
    sv = {
        o["TopologicalNode"]: (float(o["v"]), float(o["angle"]))
        for o in data.values()
        if o["class"] == "SvVoltage"
    }
    nodes = solution.nodes
    by_id = {int(n): k for k, n in enumerate(nodes["node"])}
    du = da = 0.0
    compared = unsupplied = 0
    for table, _, name, i in grid._named():
        if table not in ("ConnectivityNode", "TopologicalNode"):
            continue
        node = data.get(name, {})
        tn = node.get("TopologicalNode", name) if table == "ConnectivityNode" else name
        reference = sv.get(tn)
        k = by_id.get(i)
        if reference is None or k is None or reference[0] == 0.0:
            continue
        if not nodes["energized"][k]:
            unsupplied += 1
            continue
        base = float(nodes["base"][k]) * math.sqrt(3.0) / 1e3
        u = float(nodes["u_pu"][k])
        du = max(du, abs(u - reference[0] / base))
        angle = (math.degrees(float(nodes["angle"][k])) - reference[1] + 15.0) % 30.0 - 15.0
        da = max(da, abs(angle))
        compared += 1
    status = f"loaded in {loaded:.2f} s, {at_limit} units at a reactive limit"
    return status, du, da, compared, unsupplied


def main() -> int:
    root = os.environ.get("CGMES_CONFORMITY")
    root_2 = os.environ.get("CGMES_CONFORMITY_2")
    if not root and not root_2:
        print(
            "cgmes_check: skipped, set CGMES_CONFORMITY to the 3.0 conformity models' v3.0 "
            "folder and CGMES_CONFORMITY_2 to the 2.4.15 models' folder"
        )
        return 0
    models = {m: [os.path.join(root, m)] for m in MODELS} if root else {}
    if root_2:
        models |= {
            f"2.4.15 {m}": [os.path.join(root_2, p) for p in ps] for m, ps in MODELS_2.items()
        }
    failed = []
    for model, paths in models.items():
        if not all(os.path.exists(p) for p in paths):
            failed.append(f"{model}: missing")
            continue
        status, du, da, compared, unsupplied = compare(paths)
        if status.startswith("refused"):
            print(f"{model}: {status}")
            continue
        print(
            f"{model}: {status}; {compared} nodes, |dU| {du:.1e} pu, angle {da:.3f} deg, "
            f"{unsupplied} energized only in the results"
        )
        if not (du <= 1e-3 and da <= 0.1) and model not in INCONSISTENT:
            failed.append(model)
    if failed:
        print("disagree: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

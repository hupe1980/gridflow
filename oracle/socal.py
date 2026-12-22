"""Taps and held-out voltages on a recorded feeder: the SoCal 28-Bus dataset.

Run: uv run --project oracle python oracle/socal.py [DIR]
Writes tests/data/socal/feeder.json and week.csv from the dataset's public sample and prints the
taps and errors that tests/socal.rs asserts. DIR keeps the downloads (350 MB) for the next run.

Data: Xie, Werner, Chen, Le, Ortega & Low, "A Digital Twin of an Electrical Distribution Grid:
SoCal 28-Bus Dataset", arXiv 2504.06588, CC BY 4.0. One week of phasors, every 10 s.

The feeder is the side behind transformer tr_117: a 2.4 kV bus and five service transformers with
a meter each. The switch states of that week leave nothing else on it. From the dataset:
nameplates, conductors, lengths, vector group (its winding connectivity is Dyn1; the measured
phase angles agree). Assumed, because the dataset does not give it: X/R = 12.5 of the
transformers, no no-load losses, cables touching, tap ranges of two steps of 2.5 % each way.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent.parent / "tests/data/socal"
COMMIT = "25c7ce35a3c7e344e86fd26daa69bc09716eaa07"
REPOSITORY = f"https://raw.githubusercontent.com/caltech-netlab/digital-twin-dataset/{COMMIT}"
SAMPLE = (
    "https://caltech.app.box.com/index.php?rm=box_download_shared_file"
    "&shared_name=5baxy2ogbalqohpidh1lyxgnnxmv5tuc&file_id=f_"
)
NETWORK = ("sample_dataset/topology/network_files/circuit3/2023-08-01T00h00m00.000000s.json", 250_901)
CABLES = ("utils/cable_info.csv", 5_660)
# Phasor file of a meter's channel: id and size on the sample's download page.
PHASORS = {
    "3-L1": (1733842734692, 10119669),
    "3-L2": (1733859515205, 10108080),
    "3-L3": (1733857600235, 10101105),
    "3-S1": (1733848285735, 10122217),
    "3-S2": (1733852636855, 10110606),
    "3-S3": (1733863158175, 10109509),
    "7-L1": (1733866914945, 10114446),
    "7-L2": (1733867984915, 10089722),
    "7-L3": (1733857984064, 10090430),
    "7-S1": (1733867154264, 10066091),
    "7-S2": (1733826368881, 10102220),
    "7-S3": (1733859559072, 10109002),
    "9-L1": (1733834946545, 10110625),
    "9-L2": (1733849900766, 10097494),
    "9-L3": (1733866676869, 10095938),
    "9-S1": (1733861432668, 10091184),
    "9-S2": (1733855769237, 10104445),
    "9-S3": (1733865364077, 10088998),
    "11-L1": (1733817620503, 10112206),
    "11-L2": (1733843024845, 10101366),
    "11-L3": (1733850143316, 10108321),
    "11-S1": (1733850093321, 10078128),
    "11-S2": (1733820680962, 10135063),
    "11-S3": (1733853680468, 10101089),
    "13-L1": (1733854482809, 10084241),
    "13-L2": (1733836940826, 10050790),
    "13-L3": (1733840629978, 10077936),
    "13-S1": (1733855512008, 10060422),
    "13-S2": (1733849284034, 10105619),
    "13-S3": (1733821423103, 10080107),
    "17-L1": (1733860122681, 10109478),
    "17-L2": (1733841974379, 10085943),
    "17-S1": (1733856397386, 10120769),
    "17-S2": (1733845579169, 10120232),
    "17-S3": (1733859616142, 10130031),
}
HEADER = ["t", "t_zero_crossing", "frequency", "rms", "phase_angle_harmonic_0", "magnitude_harmonic_0"]

SUBSTATION, JUNCTION = 1034, 1081
# Meter: secondary bus, primary bus, transformer, channels of phases a, b, c.
SERVICES = {
    3: (1106, 1105, "tr_125", (1, 2, 3)),
    7: (1118, 1117, "tr_127", (1, 2, 3)),
    9: (1082, 1081, "tr_121", (1, 2, 3)),
    11: (1069, 1068, "tr_119", (1, 2, 3)),
    13: (1097, 1093, "tr_123", (3, 2, 1)),
}
LINES = {
    "line_409": (SUBSTATION, 1117),
    "line_408": (SUBSTATION, JUNCTION),
    "line_415": (JUNCTION, 1068),
    "line_416": (JUNCTION, 1105),
    "line_417": (JUNCTION, 1093),
}
FREQUENCY = 60.0
STEP_S, SAMPLE_S = 900, 10
START = np.datetime64("2024-11-14T07:00:00", "s")  # midnight in California
STEPS = 7 * 96
FIT = 2 * 96  # the taps come from the first two days, the errors from the other five
SENSOR_ERROR = 0.005  # the dataset's bound for its sensors


class Changed(Exception):
    """A download is not the file this script was written for."""


def checked(data: bytes, size: int, name: str) -> bytes:
    if len(data) != size:
        raise Changed(f"{name} has {len(data)} bytes, expected {size}: the dataset changed or the download broke")
    return data


def fetch(url: str, size: int, path: Path) -> Path:
    """Download once; never more than one byte past the expected size."""
    if not (path.exists() and path.stat().st_size == size):
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed https URLs
            path.write_bytes(checked(response.read(size + 1), size, path.name))
    return path


def phasors(path: Path) -> np.ndarray:
    """The fundamental of one channel at each 10 s sample of the week, turned to a common instant.

    A capture starts at its own time, and two channels of one meter differ by up to milliseconds,
    so the angle at the start is turned back by the time past the sample.
    """
    out = np.full(STEPS * STEP_S // SAMPLE_S, np.nan + 0j)
    with path.open(newline="") as file:
        rows = csv.reader(file)
        if next(rows, [])[: len(HEADER)] != HEADER:
            raise Changed(f"{path.name} does not start with the columns {', '.join(HEADER)}")
        for row in rows:
            try:
                past = float(row[0][17:])
                second = (np.datetime64(row[0][:19], "s") - START).astype(int)
                rms, angle = float(row[3]), float(row[4])
                harmonics = [float(x or 0) for x in row[5::2]]
            except (ValueError, IndexError) as e:
                raise Changed(f"{path.name} line {rows.line_num} is not a phasor: {e}") from e
            k, total = second // SAMPLE_S, math.hypot(*harmonics)
            if 0 <= k < len(out) and total > 0:
                turn = math.radians(angle - 360 * FREQUENCY * (past % SAMPLE_S))
                out[k] = rms * harmonics[0] / total * complex(math.cos(turn), math.sin(turn))
    return out


def average(samples: np.ndarray) -> np.ndarray:
    """Means per step; NaN where fewer than half of a step's samples are there."""
    steps = samples.reshape(-1, STEP_S // SAMPLE_S)
    there = np.isfinite(steps)
    count = there.sum(axis=1)
    total = np.where(there, steps, 0).sum(axis=1)
    return np.where(2 * count >= steps.shape[1], total / np.maximum(count, 1), np.nan)


def series(channel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The columns of week.csv: volts, watts and vars, consumed."""
    # Meter 17 measures a-b and, with reversed sign, b-c.
    ab, bc = channel["17-L1"], -channel["17-L2"]
    out = {f"u{SUBSTATION}_{pair}": average(abs(u)) for pair, u in (("ab", ab), ("bc", bc), ("ca", ab + bc))}
    for meter, (bus, _, _, order) in SERVICES.items():
        for phase, k in zip("abc", order, strict=True):
            u, i = channel[f"{meter}-L{k}"], channel[f"{meter}-S{k}"]
            out[f"u{bus}_{phase}"] = average(abs(u))
            out[f"p{bus}_{phase}"] = average((u * i.conj()).real)
            out[f"q{bus}_{phase}"] = average((u * i.conj()).imag)
    return out


def feeder(network: dict, cables: str) -> dict:
    """The grid model, from the dataset's network file and cable table."""
    table = {
        (r["MCM"], r["Strands"]): r for r in csv.DictReader(io.StringIO(cables.removeprefix("\ufeff"))) if r["MCM"]
    }
    named = {e["name"]: e for kind in ("Line", "Transformer") for e in network[kind]}
    foot = 0.3048
    lines = []
    for n, (name, (start, end)) in enumerate(LINES.items()):
        rating, length = named[name]["line_rating"]["phase"], named[name]["length"] * foot
        cable = table[rating["size"].removesuffix(" MCM"), str(rating["strands"])]
        r = float(cable["Cu Resistance AC 60Hz 60C (Ohm/1000 ft)"]) / (1000 * foot)
        # Positive sequence of three touching cables: ωμ₀/2π·ln(D/GMR) (Kersting 2017, §4.1).
        x = 2 * math.pi * FREQUENCY * 2e-7 * math.log(rating["o.d."] / 12 / float(cable["GMR (ft)"]))
        each = length / rating["cables"]
        sequence = {"r1_ohm": r * each, "x1_ohm": x * each, "r0_ohm": 3 * r * each, "x0_ohm": 3 * x * each}
        lines.append({"id": 30 + n, "from": start, "to": end, "length_m": round(length, 3),
                      "sequence": {k: float(f"{v:.6g}") for k, v in sequence.items()}})
    transformers, loads, measurements = [], [], [
        {"kind": "voltage", "id": 50, "node": SUBSTATION, "terminal": t, "connection": "delta",
         "u_v": 2400, "sigma_v": SENSOR_ERROR * 2400} for t in "abc"]
    for meter, (bus, primary, name, _) in SERVICES.items():
        plate = named[name]
        (u1, u2), sn, uk = (1000 * kv for kv in plate["kv"][0]), 1000 * plate["kva"][0], plate["percent_z"][0] / 100
        transformers.append({
            "id": 100 + meter, "from": primary, "to": bus, "u1_v": u1, "u2_v": u2, "sn_va": sn, "uk": uk,
            "pk_w": float(f"{uk * sn / math.hypot(1, 12.5):.6g}"), "winding_from": "d", "winding_to": "yn", "clock": 1,
            "tap": {"side": "from", "pos": 0, "min": -2, "max": 2, "size_v": 0.025 * u1}})
        loads.append({"id": 200 + meter, "node": bus, "p_w": round(sn / 3), "q_var": 0})
        for t in "abc":
            measurements += [
                {"kind": "voltage", "id": 500 + meter, "node": bus, "terminal": t, "u_v": 277,
                 "sigma_v": SENSOR_ERROR * 277},
                {"kind": "power", "id": 400 + meter, "element": 200 + meter, "terminal": t,
                 "p_w": round(sn / 9), "q_var": 0, "sigma_w": 1000}]
    low = {bus for bus, *_ in SERVICES.values()}
    buses = sorted({SUBSTATION, JUNCTION} | low | {primary for _, primary, *_ in SERVICES.values()})
    return {"frequency_hz": FREQUENCY,
            "nodes": [{"id": b, "u_rated_v": 480 if b in low else 2400} for b in buses],
            "sources": [{"id": 1, "node": SUBSTATION}],
            "lines": lines, "transformers": transformers, "loads": loads, "measurements": measurements}


def write(columns: dict[str, np.ndarray], model: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    text.write(",".join(["time", *columns]) + "\n")
    for k in range(STEPS):
        cells = ["" if np.isnan(v[k]) else f"{v[k]:.{2 if name[0] == 'u' else 0}f}" for name, v in columns.items()]
        text.write(",".join([str(START + k * STEP_S)[:16], *cells]) + "\n")
    (OUT / "week.csv").write_text(text.getvalue())
    parts = [f"{json.dumps(k)}: " + (json.dumps(v) if not isinstance(v, list) else
             "[\n  " + ",\n  ".join(json.dumps(e) for e in v) + "\n]") for k, v in model.items()]
    (OUT / "feeder.json").write_text("{" + ",\n".join(parts) + "}\n")


def report() -> None:
    """Taps and held-out errors from the written files."""
    import gridflow

    grid = gridflow.Grid.from_json((OUT / "feeder.json").read_text())
    with (OUT / "week.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    names = [f"u{SUBSTATION}_"] + [f"{q}{bus}_" for q in "up" for bus, *_ in SERVICES.values()]
    ids = [50] + [500 + m for m in SERVICES] + [400 + m for m in SERVICES]
    number = lambda text: float(text or "nan")  # noqa: E731
    value = np.array([[[number(r[n + p]) for p in (("ab", "bc", "ca") if n == names[0] else "abc")]
                       for n in names] for r in rows])
    q = np.array([[[number(r["q" + n[1:] + p]) if n[0] == "p" else math.nan for p in "abc"] for n in names]
                  for r in rows])
    # A step counts when every meter was read.
    whole = np.isfinite(value).all(axis=(1, 2))
    span = lambda a, b: np.flatnonzero(whole & (np.arange(STEPS) >= a) & (np.arange(STEPS) < b))  # noqa: E731
    batch = lambda steps: {"measurements": {"id": ids, "value": value[steps], "q_var": q[steps]}}  # noqa: E731
    fit, test = span(0, FIT), span(FIT, STEPS)
    print("SoCal 28-Bus sample (arXiv 2504.06588, CC BY 4.0), feeder behind tr_117, 15-minute means from", START)
    taps = {}
    for label, steps in (("days 1-2", fit), ("days 3-7", test)):
        taps[label] = grid.estimate_batch(batch(steps), taps=True).estimated_taps
        t = taps[label]
        print(f"taps from {label} ({len(steps)} steps):")
        for k in range(len(t["id"])):
            print(f"  {t['id'][k]}: {t['estimated'][k]:+.3f} ± {t['sigma'][k]:.3f} -> {t['position'][k]:+d}"
                  f"{'' if t['observable'][k] else ' (not observable)'}")
    services = [500 + m for m in SERVICES]
    for label, g in (("given taps", grid), ("taps of days 1-2", grid.at_taps(taps["days 1-2"]))):
        for what, sets in (("all service meters held out", [services]), ("one held out at a time", [[s] for s in services])):
            count, total, square, most = 0, 0.0, 0.0, 0.0
            for held in sets:
                h = g.estimate_batch(batch(test), held_out=held).held_out
                n = np.asarray(h["count"])
                count += int(n.sum())
                total += float((n * h["mean_abs_v"]).sum())
                square += float((n * np.asarray(h["rms_v"]) ** 2).sum())
                most = max(most, float(np.max(h["max_abs_v"])))
            print(f"days 3-7, {label}, {what}: n {count}, MAE {total / count:.3f} V, "
                  f"RMSE {math.sqrt(square / count):.3f} V, max {most:.3f} V")


def build(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(lambda c: fetch(SAMPLE + str(PHASORS[c][0]), PHASORS[c][1], folder / f"{c}.csv"), PHASORS))
    network, cables = (fetch(f"{REPOSITORY}/{p}", size, folder / p.split("/")[-1]) for p, size in (NETWORK, CABLES))
    with ProcessPoolExecutor(6) as pool:
        channels = dict(zip(PHASORS, pool.map(phasors, paths), strict=True))
    write(series(channels), feeder(json.loads(network.read_text()), cables.read_text()))


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            build(Path(sys.argv[1]))
        else:
            with tempfile.TemporaryDirectory() as folder:
                build(Path(folder))
    except Changed as e:
        sys.exit(f"stopped, nothing written: {e}")
    report()

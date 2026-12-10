+++
title = "gridflow"
template = "index.html"

[extra]
python = '''
```python
import gridflow

grid = gridflow.load("feeder.json")   # or Power Grid Model input
solution = grid.solve()

solution.u_pu(3)                      # 0.9551
solution.nodes.to_pandas()            # every node and conductor

# A year of hourly loads, all cores
result = grid.solve_batch({"loads": {"id": ids, "p_w": p}})
result.nodes["u_pu"]                  # scenarios × node rows
```
'''
rust = '''
```rust
use gridflow::{Grid, Options, Terminal};

let grid = Grid::from_json(&json)?;   // or Grid::from_pgm_json
let solution = grid.solve(&Options::default())?;

solution.u_pu(3, Terminal::A);        // Some(0.9551)
solution.losses();                    // total losses in W

// A year of hourly loads, all cores
let result = grid.solve_batch(batch, &Options::default())?;
let u = result.nodes().u_pu();       // every node, every scenario
```
'''

[[extra.features]]
title = "Three-phase unbalanced, four-wire"
text = "Every conductor is modelled: phases, neutral and earthing, so neutral-point shift and single-phase loads come out right in low-voltage grids."
link = "@/docs/model.md"

[[extra.features]]
title = "Time series, switching and N-1"
text = "Load, generation, source and switching profiles for thousands of scenarios, solved in parallel. N-1 contingency analysis takes every line and transformer out in turn, each an exact power flow on its own topology."
link = "@/docs/contingencies.md"

[[extra.features]]
title = "Power Grid Model and pandapower"
text = "Reads Power Grid Model input and batch update files and pandapower networks as they are, next to its own JSON format with units in every field name. A drop-in runpp writes pandapower's result tables."
link = "@/docs/pandapower.md"

[[extra.features]]
title = "Verified on every change"
text = "Power flow, switching, state estimation, tap regulation, short circuit, hosting capacity, envelopes and sensitivities against Power Grid Model; four-wire feeders and inverter control against OpenDSS; analytic cases. A result is converged or an error that says why."
link = "@/docs/verification.md"

[[extra.features]]
title = "Inverter and tap control"
text = "Fixed cos φ, cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105, solved exactly inside both solvers; on-load tap changers that hold a voltage band, with line-drop compensation and cascades."
link = "@/docs/regulation.md"

[[extra.features]]
title = "State estimation"
text = "The grid state from smart meters, feeder and transformer measurements, with schedules for unmetered loads and normalized residuals that point to bad data. One snapshot or a time series."
link = "@/docs/estimation.md"

[[extra.features]]
title = "Short circuit"
text = "IEC 60909 maximum and minimum currents at every node for every fault type, phase to neutral on four-wire feeders included, with peak and thermal currents and the whole grid during one fault."
link = "@/docs/short-circuit.md"

[[extra.features]]
title = "Hosting capacity and envelopes"
text = "Per node the largest PV system, heat pump or charging point within the voltage band, the voltage rise of VDE-AR-N 4105 and the loading. Per forecast step the import and export envelope of every flexible connection. Exact to a tolerance from batched power flows."
link = "@/docs/envelopes.md"

[[extra.features]]
title = "Sensitivities and command line"
text = "How every phase voltage and loading responds to a watt or var at each node, from one factorization of the power-flow Jacobian. Every calculation also runs from the shell: gridflow solve grid.json."
link = "@/docs/sensitivities.md"

[[extra.faq]]
q = "What is gridflow?"
a = "gridflow is an open-source library for power flow, state estimation, short-circuit currents, hosting capacity, dynamic operating envelopes, N-1 contingency analysis and sensitivities in distribution grids, written in Rust with a Python package and a command line. It computes node voltages, branch currents and flows, loading and losses for medium- and low-voltage grids, symmetric or three-phase unbalanced, three- or four-wire, radial or meshed."

[[extra.faq]]
q = "What is it for?"
a = "Grid studies that need many power flows: hosting capacity for photovoltaics (with Q(U) and P(U) inverter control), heat pumps and electric vehicles, time-series simulation of a year of smart-meter or synthetic profiles, voltage-band and loading checks in low-voltage planning, operating envelopes for flexible connections, N-1 security and switching studies, and unbalance and neutral-current analysis."

[[extra.faq]]
q = "How does it relate to Power Grid Model?"
a = "gridflow reads the Power Grid Model input and batch update format and is tested against Power Grid Model's results on the same grids. It adds four-wire grids with an explicit neutral and earthing. It is an independent implementation, not a binding or a port, and it is not affiliated with LF Energy."

[[extra.faq]]
q = "Can I use it with pandapower networks?"
a = "Yes. gridflow.Grid.from_pandapower(net) loads a pandapower network (lines, transformers with taps, loads, static generators, storage, shunts, switches, external grids), with bus indices as node ids, and refuses by name what it cannot represent. gridflow.pandapower.runpp(net) stands in for pandapower.runpp and writes the same result tables, agreeing within 1e-10 pu; on the Kerber Vorstadtnetz it is 2.6 times as fast, and a year of hourly steps as one batch takes 22 ms against 95 s for a loop of pandapower power flows."

[[extra.faq]]
q = "How fast is it?"
a = "On a 1000-node feeder, a year of hourly scenarios (8760 power flows) solves in 0.76 s on one core and 0.13 s on fourteen, against 2.4 s and 0.25 s for Power Grid Model's faster method on the same machine. A single solve takes about 0.5 ms; a year of hourly state estimates takes 0.51 s, against 0.54 s for Power Grid Model's fastest estimator; every fault type at every node takes 7 ms, against 15 ms for Power Grid Model's three-phase faults alone; the hosting capacity of every node takes 0.11 s; the import and export envelopes of every hour of a year take 3.3 s; N-1 of all 999 lines takes 59 ms, level with Power Grid Model. The verification page has the setup and the script to reproduce it."

[[extra.faq]]
q = "How do I know the results are right?"
a = "Every change is tested against Power Grid Model (twelve grids symmetric and asymmetric, switching, state estimation, tap regulation, short circuit, hosting capacity, sensitivities) and OpenDSS (four-wire feeders, inverter control), and against analytic cases. A solve that does not reach its tolerance is an error that says why, never a best guess."

[[extra.faq]]
q = "Does it model inverter control such as Q(U) and P(U)?"
a = "Yes. A generator can follow fixed cos φ, cos φ(P), Q(U) or P(U) after EN 50549-1 and VDE-AR-N 4105, with the VDE standard cos φ(P) curve as default. The controls are solved inside the power flow, not in an outer loop, and the results report curtailed power and controls at a limit. They are checked against OpenDSS."

[[extra.faq]]
q = "Does it model on-load tap changers and regulated distribution transformers?"
a = "Yes. A tap regulator keeps the voltage at one side of a transformer, or at a load centre behind line-drop compensation, inside a band; gridflow chooses the tap position in every solve and in every scenario of a batch, and reports the position and whether the band was reached. Cascaded HV/MV and MV/LV regulators are decided from the source outward. The positions agree with Power Grid Model's automatic tap changing."

[[extra.faq]]
q = "Can it estimate the state of a low-voltage grid from smart meters?"
a = "Yes. Grid.estimate fits voltage, power and current-magnitude measurements by weighted least squares, with the schedules of unmetered loads as pseudo-measurements, per phase where the meters are. It reports each measurement's residual and flags bad data. With smart meters at 15 % of households it meets the VDE FNN accuracy for low-voltage state estimation (2 % voltage, 10 % current), and it agrees with Power Grid Model's estimator."

[[extra.faq]]
q = "Does it calculate short-circuit currents?"
a = "Yes, after IEC 60909: maximum and minimum initial currents, peak and thermal currents at every node for three-phase, two-phase, two-phase-to-earth, phase-to-earth and phase-to-neutral faults, at the worst phase. On four-wire feeders the fault current returns through the modelled neutral and earthing. The currents agree with Power Grid Model's, and all fault types at every node of a 1000-node feeder take about 7 ms."

[[extra.faq]]
q = "Does it calculate hosting capacity?"
a = "Yes. Grid.hosting_capacity gives per node, or uniformly over a feeder, the largest generation or load within the voltage band, the voltage rise and the loading limits, and which limit binds. Each capacity holds in a converged power flow, exact to a stated tolerance and checked against Power Grid Model; every node of a 1000-node feeder takes about 0.11 s."

[[extra.faq]]
q = "Does it compute dynamic operating envelopes?"
a = "Yes. Grid.envelopes gives, for every step of a forecast, the import and export power that every flexible connection (heat pump, wallbox, PV inverter, battery) can use at once on top of the forecast, the same for each, with every phase voltage in its band and every line and transformer within its rating, and which limit binds. Each envelope comes from exact unbalanced power flows of its step, checked against Power Grid Model; a year of hourly steps of a 1000-node feeder takes 3.3 s."

[[extra.faq]]
q = "Does it do N-1 contingency analysis?"
a = "Yes. Grid.contingencies takes every line and transformer (or chosen branches) out of service in turn and solves an exact power flow on the remaining topology, with tap regulators and inverter controls acting. Per outage it reports the lowest and highest voltage, the highest loading, the nodes and load that lose supply and whether a limit is broken; an outage that does not converge is flagged, not dropped. Every line of a 1000-node feeder takes 59 ms on fourteen cores."

[[extra.faq]]
q = "Does it give voltage sensitivities?"
a = "Yes. Grid.sensitivities gives, at the solved operating point, the derivative of every phase-to-neutral voltage and every branch loading with respect to active and reactive power at each node: the linear model of the grid for § 14a limits, optimization constraints or a quick connection check. One factorization of the power-flow Jacobian serves all nodes; every node of a 1000-node feeder takes 16 ms."

[[extra.faq]]
q = "What does gridflow not cover?"
a = "Inverter contributions to short-circuit currents, three-winding transformers, time-domain tap changer behaviour, dynamic control, optimal power flow and transmission-grid studies. In state estimation it does not estimate topology and has no dynamic (Kalman) estimator. The scope page has the full list."

[[extra.faq]]
q = "How do I install it?"
a = "Rust: cargo add gridflow. Python 3.11 or later: pip install gridflow, with wheels for Linux, macOS and Windows; it also installs the gridflow command, which runs every calculation on a grid file from the shell. No C or C++ toolchain is needed. The scope page lists which elements and studies are covered."
+++

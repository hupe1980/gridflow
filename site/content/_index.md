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
text = "Reads Power Grid Model input and batch update files and pandapower and SimBench networks as they are, next to its own JSON format with units in every field name. Drop-in runpp, run_timeseries and calc_sc write pandapower's result tables."
link = "@/docs/pandapower.md"

[[extra.features]]
title = "Verified on every change"
text = "Every calculation against Power Grid Model, pandapower or OpenDSS on the same grids, and against analytic cases. A result is converged or an error that says why."
link = "@/docs/verification.md"

[[extra.features]]
title = "Inverter, voltage and tap control"
text = "Fixed cos φ, cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105, and generators that hold a voltage within reactive limits, solved inside the power flow; on-load tap changers that hold a voltage band, with line-drop compensation and cascades."
link = "@/docs/regulation.md"

[[extra.features]]
title = "Simulation over time"
text = "Step a grid through time with your own control in the loop: tap changers that act after their delays, batteries with a state of charge, and the hot-spot temperature and ageing of transformers after IEC 60076-7."
link = "@/docs/simulation.md"

[[extra.features]]
title = "State estimation"
text = "The grid state from smart meters, feeder and transformer measurements, with schedules for unmetered loads and normalized residuals that point to bad data. One snapshot or a time series."
link = "@/docs/estimation.md"

[[extra.features]]
title = "Short circuit"
text = "IEC 60909 maximum and minimum currents at every node for every fault type, phase to neutral on four-wire feeders included, fed by inverters, generators and motors, with peak and thermal currents and the whole grid during one fault."
link = "@/docs/short-circuit.md"

[[extra.features]]
title = "Hosting capacity and envelopes"
text = "Per node the largest PV system, heat pump or charging point within the voltage band, the voltage rise of VDE-AR-N 4105 and the loading. Per forecast step the import and export envelope of every flexible connection. Exact to a tolerance from batched power flows."
link = "@/docs/envelopes.md"

[[extra.features]]
title = "Sensitivities and command line"
text = "How every phase voltage and loading responds to a watt or var at each node and to each tap position, from one factorization of the power-flow Jacobian. Every calculation also runs from the shell: gridflow solve grid.json."
link = "@/docs/sensitivities.md"

[[extra.faq]]
q = "What is gridflow?"
a = "gridflow is an open-source library for power flow, state estimation, short-circuit currents, hosting capacity, dynamic operating envelopes, N-1 contingency analysis, sensitivities and simulation over time in distribution grids, written in Rust with a Python package and a command line. It computes node voltages, branch currents and flows, loading and losses for medium- and low-voltage grids, symmetric or three-phase unbalanced, three- or four-wire, radial or meshed."

[[extra.faq]]
q = "What is it for?"
a = "Grid studies that need many power flows: hosting capacity for photovoltaics (with Q(U) and P(U) inverter control), heat pumps and electric vehicles, time-series simulation of a year of smart-meter or synthetic profiles, voltage-band and loading checks in low-voltage planning, operating envelopes for flexible connections, N-1 security and switching studies, and unbalance and neutral-current analysis."

[[extra.faq]]
q = "How does it relate to Power Grid Model?"
a = "gridflow reads the Power Grid Model input and batch update format and is tested against Power Grid Model's results on the same grids. It adds four-wire grids with an explicit neutral and earthing. It is an independent implementation, not a binding or a port, and it is not affiliated with LF Energy."

[[extra.faq]]
q = "Can I use it with pandapower networks?"
a = "Yes. gridflow.Grid.from_pandapower(net) loads a pandapower or SimBench network, with bus indices as node ids, its storage as batteries and, on request, its tap controllers as regulators. gridflow.pandapower.runpp, run_timeseries and calc_sc stand in for pandapower's functions and write the same result tables. The networks bundled with pandapower and SimBench agree with pandapower within 1e-8 in every result column; what gridflow cannot represent is refused by name."

[[extra.faq]]
q = "How fast is it?"
a = "A year of hourly scenarios (8760 power flows) of a 1000-node feeder solves in 0.73 s on one core and 0.12 s on fourteen, 2–3 times as fast as Power Grid Model on the same machine. A quarter-hour year of SimBench 1-MV-semiurb takes 0.67 s, against 3 minutes for pandapower's run_timeseries. A single solve takes about 0.5 ms. The verification page has every benchmark and the script to reproduce it."

[[extra.faq]]
q = "How do I know the results are right?"
a = "Every change is tested against Power Grid Model, pandapower and OpenDSS on the same grids and against analytic cases; the verification page lists the grids and the largest deviation of each. A solve that does not reach its tolerance is an error that says why, never a best guess."

[[extra.faq]]
q = "Does it model inverter control such as Q(U) and P(U)?"
a = "Yes. A generator can follow fixed cos φ, cos φ(P), Q(U) or P(U) after EN 50549-1 and VDE-AR-N 4105, with the VDE standard cos φ(P) curve as default. The controls are solved inside the power flow, not in an outer loop, and the results report curtailed power and controls at a limit. They are checked against OpenDSS."

[[extra.faq]]
q = "Can generators hold a voltage (PV nodes)?"
a = "Yes. A generator with the voltage control holds its node at a set point with the reactive power that takes, within optional limits; several at one node share it. The limits are solved together with the power flow, so a generator sits at a limit only when the limit explains its voltage. Set points can change per scenario of a batch. Power Grid Model voltage regulators and pandapower's gen, xward and dcline tables are read, with enforce_q_lims."

[[extra.faq]]
q = "Does it model on-load tap changers and regulated distribution transformers?"
a = "Yes. A tap regulator keeps the voltage at one side of a transformer, or at a load centre behind line-drop compensation, inside a band; gridflow chooses the tap position in every solve and in every scenario of a batch, and reports the position and whether the band was reached. Cascaded HV/MV and MV/LV regulators are decided from the source outward. The positions agree with Power Grid Model's automatic tap changing."

[[extra.faq]]
q = "Can it estimate the state of a low-voltage grid from smart meters?"
a = "Yes. Grid.estimate fits voltage, power and current-magnitude measurements by weighted least squares, with the schedules of unmetered loads as pseudo-measurements, per phase where the meters are. It reports each measurement's residual and flags bad data. With smart meters at 15 % of households it meets the VDE FNN accuracy for low-voltage state estimation (2 % voltage, 10 % current), and it agrees with Power Grid Model's estimator."

[[extra.faq]]
q = "Does it calculate short-circuit currents?"
a = "Yes, after IEC 60909: maximum and minimum initial currents, peak and thermal currents at every node for three-phase, two-phase, two-phase-to-earth, phase-to-earth and phase-to-neutral faults, at the worst phase, with the contributions of PV and battery inverters, generators and motors. On four-wire feeders the fault current returns through the modelled neutral and earthing. The currents agree with Power Grid Model's and pandapower's, and all fault types at every node of a 1000-node feeder take about 7 ms."

[[extra.faq]]
q = "Does it calculate hosting capacity?"
a = "Yes. Grid.hosting_capacity gives per node, or uniformly over a feeder, the largest generation or load within the voltage band, the voltage rise and the loading limits, and which limit binds. Each capacity holds in a converged power flow, exact to a stated tolerance and checked against Power Grid Model; every node of a 1000-node feeder takes about 0.11 s."

[[extra.faq]]
q = "Does it compute dynamic operating envelopes?"
a = "Yes. Grid.envelopes gives, for every step of a forecast, the import and export power that every flexible connection (heat pump, wallbox, PV inverter, battery) can use at once on top of the forecast, the same for each, with every phase voltage in its band and every line and transformer within its rating, and which limit binds. Each envelope comes from exact unbalanced power flows of its step, checked against Power Grid Model; a year of hourly steps of a 1000-node feeder takes 3.3 s."

[[extra.faq]]
q = "Does it do N-1 contingency analysis?"
a = "Yes. Grid.contingencies takes every line and transformer (or chosen branches) out of service in turn and solves an exact power flow on the remaining topology, with tap regulators and inverter controls acting. Per outage it reports the lowest and highest voltage, the highest loading, the nodes and load that lose supply and whether a limit is broken; an outage that does not converge is flagged, not dropped. Every line of a 1000-node feeder takes 56 ms on fourteen cores."

[[extra.faq]]
q = "Does it give voltage sensitivities?"
a = "Yes. Grid.sensitivities gives, at the solved operating point, the derivative of every phase-to-neutral voltage and every branch loading with respect to active and reactive power at each node, on any phase, and to each tap position: the linear model of the grid for § 14a limits, optimization constraints or a quick connection check. One factorization of the power-flow Jacobian serves all nodes; every node of a 1000-node feeder takes 15 ms."

[[extra.faq]]
q = "How do I plot the voltage along a feeder?"
a = "Give the lines a length_m, or load a pandapower network, which brings its line lengths. Grid.distances then gives each node's distance from the source along the closed lines; joined to the node voltages of Grid.solve it is the voltage profile, per phase in unbalanced grids."

[[extra.faq]]
q = "Can I simulate batteries, tap changer delays and my own control?"
a = "Yes. Grid.simulation steps a grid through time and remembers tap positions with their delays, the state of charge of batteries and the temperature of transformers. Each step takes its own length and loads and returns a converged power flow, so your control is ordinary Python or Rust code between two steps. Tap movements and states of charge are checked against OpenDSS."

[[extra.faq]]
q = "Does it calculate transformer temperature and ageing?"
a = "Yes, after IEC 60076-7 for oil-immersed transformers: top-oil and hot-spot temperature, relative ageing rate and loss of life, from the loading in a simulation or, with transformer_temperature, from a series of load factors without a grid. The constants come from the standard's tables for the kind of cooling or from your own data. The results are checked against the standard's examples."

[[extra.faq]]
q = "Does it model phase-shifting transformers?"
a = "Yes. A transformer takes a phase shift of any angle on top of its vector group, and a tap can add its voltage at an angle, as quadrature boosters do, in balanced and unbalanced calculations. pandapower networks with phase shifters, ideal taps and tap tables load as they are. Results are checked against pandapower and against a phase shifter built from single-phase units in OpenDSS. The angle is an input: gridflow does not control the power over a phase shifter by itself."

[[extra.faq]]
q = "What does gridflow not cover?"
a = "Breaking and steady-state short-circuit currents, FACTS devices and direct-current grids, electromechanical dynamics, battery dispatch strategies and optimal power flow. In state estimation it does not estimate topology and has no dynamic (Kalman) estimator. The scope page has the full list."

[[extra.faq]]
q = "How do I install it?"
a = "Rust: cargo add gridflow. Python 3.11 or later: pip install gridflow, with wheels for Linux, macOS and Windows; it also installs the gridflow command, which runs every calculation on a grid file from the shell. No C or C++ toolchain is needed. The scope page lists which elements and studies are covered."
+++

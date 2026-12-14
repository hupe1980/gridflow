+++
title = "gridflow"
template = "index.html"

[extra]
python = '''
```python
import gridflow

grid = gridflow.load("feeder.json")   # or Power Grid Model, pandapower, SimBench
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
text = "Every conductor is modelled: phases, neutral and earthing, so neutral-point shift and single-phase loads come out right in low-voltage grids; the current and loading of every conductor, neutral included, is one call away. Any three-wire low-voltage grid, from SimBench or pandapower too, becomes four-wire TN-C-S in one call."
link = "@/docs/model.md"

[[extra.features]]
title = "Time series, switching and N-1"
text = "Profiles of load, generation, switching and cable parameters for thousands of scenarios, solved in parallel. N-1 contingency analysis takes every line and transformer out in turn, each an exact power flow on its own topology."
link = "@/docs/contingencies.md"

[[extra.features]]
title = "Power Grid Model, pandapower, SimBench"
text = "Opens their files as they are, in Rust and Python, next to its own JSON with units in every field name, and lists every value it fills in where a file is silent. Drop-in runpp, run_timeseries and calc_sc write pandapower's result tables."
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
a = "gridflow is an open-source library for power flow in distribution grids, written in Rust with a Python package and a command line. It computes voltages, currents, loading and losses of medium- and low-voltage grids, balanced or three-phase unbalanced, three- or four-wire, radial or meshed. It also does state estimation, short-circuit currents, hosting capacity, operating envelopes, N-1 analysis, sensitivities and simulation over time."

[[extra.faq]]
q = "What is it for?"
a = "Grid studies that need many power flows: hosting capacity for photovoltaics, heat pumps and electric vehicles, a year of load profiles, voltage and loading checks in low-voltage planning, operating envelopes, N-1 and switching studies, and unbalance and neutral currents."

[[extra.faq]]
q = "How fast is it?"
a = "A year of hourly scenarios (8760 power flows) of a 1000-node feeder takes 0.57 s on one core and 0.11 s on fourteen, 4.2 and 2.5 times as fast as Power Grid Model. A quarter-hour year of SimBench 1-MV-semiurb takes 0.67 s, against 3 minutes for pandapower's run_timeseries. The verification page has every benchmark and the script to reproduce it."

[[extra.faq]]
q = "How do I know the results are right?"
a = "They are tested against Power Grid Model, pandapower and OpenDSS on the same grids and against analytic cases; the verification page lists the largest deviation of each. A solve that does not reach its tolerance is an error that says why, never a best guess."

[[extra.faq]]
q = "How does it relate to Power Grid Model?"
a = "gridflow is an independent implementation that reads Power Grid Model's input and batch update files and is tested against its results. It adds four-wire grids with an explicit neutral and earthing. It is not affiliated with LF Energy."

[[extra.faq]]
q = "Can it replace pandapower's runpp?"
a = "Yes, for the networks it can represent. gridflow.pandapower.runpp, run_timeseries and calc_sc take the network and write pandapower's result tables. On the bundled networks that load, every result column agrees within 1e-8. What gridflow cannot represent is refused by name."

[[extra.faq]]
q = "Can I open pandapower and SimBench files in Rust?"
a = "Yes. Grid::from_pandapower_json reads the file pandapower.to_json writes, and Grid::from_simbench_csv the CSV tables of a SimBench grid, without Python. In Python and on the command line gridflow.load and gridflow solve take the same files and folders. Where a file is silent, such as the vector group of a SimBench transformer, the import fills the value in and lists it in Grid.assumptions."

[[extra.faq]]
q = "Are the results the same in the browser and on every system?"
a = "Yes, bit for bit. One version of gridflow gives identical results on Linux, macOS and Windows, on x86-64 and ARM, in WebAssembly and for any number of threads, because its sines, exponentials and powers come from one portable implementation rather than the system's math library. A test checks this on every change. Math done afterwards with the platform's functions, such as NumPy's abs, can differ in the last bit; u_pu and u_neutral_pu are portable."

[[extra.faq]]
q = "Does it give phase-to-neutral voltages for EN 50160?"
a = "Yes. In a four-wire grid every node reports its voltages against earth (u_pu) and against its own neutral (u_neutral_pu), so a single-phase load's neutral-point shift shows in the voltage EN 50160 judges. Both are computed for every scenario of a batch."

[[extra.faq]]
q = "How do I get the neutral current and loading of a cable?"
a = "Solve a four-wire grid and ask the solution: solution.current(line, \"to\", \"n\") gives the complex neutral current at the load end and solution.loading(line, \"to\", \"n\") the current over the cable's rating. The conductors table holds the same for every conductor of every line and transformer."

[[extra.faq]]
q = "Does it model inverter control such as Q(U) and P(U)?"
a = "Yes. A generator can follow a fixed cos φ, cos φ(P), Q(U) or P(U) after EN 50549-1 and VDE-AR-N 4105. The controls are solved inside the power flow, not in an outer loop, and the results report curtailed power."

[[extra.faq]]
q = "Can generators hold a voltage (PV nodes)?"
a = "Yes. A generator holds its node at a set point, within optional reactive limits that are solved together with the power flow. Several at one node share the reactive power, and set points can change per scenario of a batch."

[[extra.faq]]
q = "Does it model on-load tap changers?"
a = "Yes. A tap regulator keeps the voltage at one side of a transformer, or at a load centre behind line-drop compensation, inside a band, in every solve and every scenario of a batch. Cascaded HV/MV and MV/LV regulators are decided from the source outward."

[[extra.faq]]
q = "Can it estimate the state of a low-voltage grid from smart meters?"
a = "Yes. Grid.estimate fits voltage, power and current measurements by weighted least squares, with schedules for unmetered loads, and flags bad data. With smart meters at 15 % of households it meets the VDE FNN accuracy for low-voltage state estimation (2 % voltage, 10 % current)."

[[extra.faq]]
q = "Does it calculate short-circuit currents?"
a = "Yes, after IEC 60909: maximum and minimum initial, peak and thermal currents at every node, for three-phase, two-phase, earth and phase-to-neutral faults, with the contributions of inverters, generators and motors. On four-wire feeders the fault current returns through the modelled neutral and earthing."

[[extra.faq]]
q = "Does it calculate hosting capacity?"
a = "Yes. Grid.hosting_capacity gives per node, or uniformly over a feeder, the largest generation or load within the voltage band, the voltage rise and the loading limits, and names the limit that binds. Each capacity holds in a converged power flow."

[[extra.faq]]
q = "Does it compute dynamic operating envelopes?"
a = "Yes. Grid.envelopes gives for every forecast step the import and export power that all flexible connections can use at once, with every phase voltage in its band and every branch within its rating. Each envelope comes from exact unbalanced power flows."

[[extra.faq]]
q = "Does it do N-1 contingency analysis?"
a = "Yes. Grid.contingencies takes every line and transformer out of service in turn and solves an exact power flow on what remains. Each outage reports the lowest and highest voltage, the highest loading, and the nodes and load that lose supply."

[[extra.faq]]
q = "Can I compare cable types in one run?"
a = "Yes. A batch takes the resistance, reactance, capacitance and rating of a line per scenario, so each cable type is one scenario. Each result equals that of a grid built with those values."

[[extra.faq]]
q = "Does it give voltage sensitivities?"
a = "Yes. Grid.sensitivities gives how every phase voltage and branch loading changes per watt and var at each node and per tap position, from one factorization of the power-flow Jacobian."

[[extra.faq]]
q = "Can I simulate batteries, tap changer delays and my own control?"
a = "Yes. Grid.simulation steps a grid through time and remembers tap positions with their delays, the state of charge of batteries and the temperature of transformers. Your control is ordinary Python or Rust code between two steps."

[[extra.faq]]
q = "Does it calculate transformer temperature and ageing?"
a = "Yes, after IEC 60076-7 for oil-immersed transformers: top-oil and hot-spot temperature, ageing rate and loss of life, in a simulation or from a series of load factors without a grid."

[[extra.faq]]
q = "How do I plot the voltage along a feeder?"
a = "Give the lines a length_m, or load a pandapower or SimBench grid, which bring their line lengths. Grid.distances then gives each node's distance from the source, to plot against the voltages of Grid.solve."

[[extra.faq]]
q = "What does gridflow not cover?"
a = "Optimal power flow, electromechanical dynamics, FACTS devices, direct-current grids, breaking and steady-state short-circuit currents, and topology estimation. The scope page has the full list."

[[extra.faq]]
q = "How do I install it?"
a = "Rust: cargo add gridflow. Python 3.11 or later: pip install gridflow, with wheels for Linux, macOS and Windows; it also installs the gridflow command. No C or C++ toolchain is needed."
+++

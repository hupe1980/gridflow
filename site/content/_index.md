+++
title = "gridflow"
template = "index.html"

[extra]
python = '''
```python
import gridflow

grid = gridflow.example()             # built-in 90 kW feeder
solution = grid.solve()

print(round(solution.u_pu(3), 4))     # 0.9551
solution.nodes["u_pu"]                # every node and conductor

# A year of hourly loads, all cores
p = [[60_000], [120_000]] * 4380
result = grid.solve_batch({"loads": {"id": [40], "p_w": p}})
result.nodes["u_pu"]                  # scenarios × node rows
```
'''
rust = '''
```rust
use gridflow::{Batch, Grid, Options, Profile, Terminal};

let grid = Grid::from_json(gridflow::examples::FEEDER)?;
let solution = grid.solve(&Options::default())?;

let _u = solution.u_pu(3, Terminal::A); // about 0.9551 pu
println!("{:.1} W", solution.losses());

// A year of hourly loads, all cores
let p = [60_000., 120_000.].repeat(4380);
let batch = Batch::new(p.len()).load(Profile::new(40).p_w(p));
let result = grid.solve_batch(batch, &Options::default())?;
let _u = result.nodes().u_pu();       // every node, every scenario
```
'''

[[extra.features]]
title = "Unbalanced power flow"
text = "Read phase-to-neutral voltage, neutral current and conductor loading on radial or meshed networks."
link = "@/docs/model.md"

[[extra.features]]
title = "Time series"
text = "Vary demand, solar output and inverter ratings by scenario. Read voltages and branch loading in chunks."
link = "@/docs/batches.md"

[[extra.features]]
title = "State estimation"
text = "Fit smart-meter readings with gaps, estimate unmetered transformer taps from a recorded series, and check the fit against held-out meters."
link = "@/docs/estimation.md"

[[extra.features]]
title = "Open any export"
text = "Read pandapower, Power Grid Model, SimBench, MATPOWER and CGMES models, equipment-only ones included; every filled value is listed."
link = "@/docs/cgmes.md"

[[extra.features]]
title = "Hosting capacity"
text = "Find the node, voltage or branch rating that limits extra generation or demand."
link = "@/docs/hosting-capacity.md"

[[extra.features]]
title = "Operating envelopes"
text = "Calculate equal simultaneous import and export limits at selected connections for each forecast step."
link = "@/docs/envelopes.md"

[[extra.features]]
title = "N-1 contingencies"
text = "Check each outage for overloads, voltage violations and lost supply."
link = "@/docs/contingencies.md"

[[extra.features]]
title = "Short-circuit currents"
text = "Calculate initial, peak and thermal fault currents under IEC 60909."
link = "@/docs/short-circuit.md"

[[extra.features]]
title = "Time simulation"
text = "Track tap delays, battery charge and transformer temperatures between steps."
link = "@/docs/simulation.md"

[[extra.features]]
title = "Voltage regulation"
text = "Model tap changers, voltage bands and line-drop compensation."
link = "@/docs/regulation.md"

[[extra.faq]]
q = "What is gridflow?"
a = "gridflow is an open-source distribution grid solver with a Rust crate, Python package and command line. It calculates voltages, currents, loading and losses."

[[extra.faq]]
q = "How do I try it without a grid file?"
a = "After pip install gridflow, import gridflow in Python and run gridflow.example().solve(). The built-in feeder gives about 0.9551 pu at node 3."

[[extra.faq]]
q = "Which grid formats can I open?"
a = "Open gridflow JSON, Power Grid Model input, pandapower JSON, a SimBench CSV folder, a MATPOWER case file or a CGMES 2.4.15 or 3.0 model, also one with the equipment profile only. Inspect grid.assumptions for values supplied during import."

[[extra.faq]]
q = "Can gridflow estimate transformer tap positions from smart-meter data?"
a = "Yes. grid.estimate(taps=True) estimates them from one snapshot; grid.estimate_batch(series, taps=True) estimates each off-load tap once from a whole recorded series. A voltage reading upstream of the transformers is needed, otherwise the tap is reported unobservable."

[[extra.faq]]
q = "How do I compare a state estimate with field measurements?"
a = "Pass held_out=[meter ids]: those meters stay out of the fit and estimate.held_out reports the mean absolute, RMS and largest voltage error in volts. On a recorded week of a real feeder, estimated taps bring the mean error at held-out meters from 6.24 V to 0.96 V at 277 V."

[[extra.faq]]
q = "How do I move a house to other phases?"
a = "List its phases in another order: \"phases\": [\"b\", \"c\", \"a\"] turns a three-phase connection one phase on. Its per-phase powers and batch profiles stay as they are."

[[extra.faq]]
q = "Can I open a CGMES model that has only the equipment profile?"
a = "Yes. Switches, taps and shunts take their normal state, loads start at zero and every filled value is listed in grid.assumptions; supply operating points as batch profiles. In Rust, enable the feature cim."

[[extra.faq]]
q = "How do I check neutral loading?"
a = "Solve a four-wire model and call solution.loading(line, \"to\", \"n\") in Python. A value of 1 means the neutral carries its rated current."

[[extra.faq]]
q = "Should I use a batch or a simulation?"
a = "Use a batch for independent scenarios. Use a simulation when battery charge, tap delays or transformer temperatures carry over between steps."

[[extra.faq]]
q = "How do I model solar growth across planning years?"
a = "Use one generator per home. Set sn_va for each scenario’s inverter rating and p_w for available watts. Set status to 0 before installation."

[[extra.faq]]
q = "Which VDE-AR-N 4105 curve is available?"
a = "The vde_4105_2026_q_u preset models the static Q(U) curve in Figure 7 of the March 2026 edition. Its reactive limit scales with the scenario rating unless you supply q_max_var."

[[extra.faq]]
q = "How are results checked?"
a = "Tests compare common cases against Power Grid Model, pandapower, OpenDSS, MATPOWER's equations and the ENTSO-E CGMES conformity models; tap estimation is checked against exhaustive search. The verification guide lists tolerances and the scope of each comparison."

+++

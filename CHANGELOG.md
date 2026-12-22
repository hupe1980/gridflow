# Changelog

## 0.21.0 (2026-12-22)

**Results change: no.**

### Added

- Line-to-line voltage readings: `"connection": "delta"` on a voltage measurement
  (`Measurement::line_voltage`), for one pair of phases or all three, with angle, in batches,
  held out and with taps. Their rows have the quantity `u_ll` (`Quantity::Ull`).
- Evidence on a recorded feeder: taps and held-out voltage errors on a week of the SoCal 28-Bus
  dataset, asserted by `tests/socal.rs`, rebuilt by `oracle/socal.py`.
- The order of a load's or generator's `phases` is documented as its wiring and tested: listing
  b, c, a turns a house connection, in wye and delta, single solves and batches.

### Changed

- The CGMES reader (`cim`) is off by default: add `features = ["cim"]` to use
  `Grid::from_cgmes`. The default build no longer depends on cim-kit and quick-xml and compiles
  faster; a linked WebAssembly module that never reads CGMES keeps its size. The Python package
  and the command line still read CGMES.
- `Measurement::Voltage` has the field `connection`; struct literals need
  `connection: Connection::Wye`.

## 0.20.0 (2026-12-20)

**Results change: yes, for estimates only.** NaN in a measurement profile is a missing
reading (it was the grid's own reading). Tap estimates stop only on a step from a fresh gain:
continuous positions move by up to 1e-5, rounded positions and states are unchanged in every
test case. Power flows are unchanged.

### Added

- Taps from a recorded series: `Grid::estimate_batch_with` with taps (Python
  `estimate_batch(taps=...)`, CLI `estimate --profiles JSON --taps`) estimates each tap once
  from all steps; `BatchSolution::estimated_taps`. A failing step refuses the series by name.
- Held-out meters: `Estimation::held_out` (Python `held_out=`, CLI `--held-out`) keeps readings
  out of the fit and reports their error in volts (`HeldOutErrors`: count, mean absolute, RMS,
  max) per estimate and per step.
- Missing readings: NaN drops a reading from its step; a step without any voltage reading
  fails alone as `not_observable`.
- `BatchSolution::estimate(k)`: one step of a batch estimate in full.
- `Grid::at_taps`: the grid at the positions an estimate chose, e.g. to stream a series in
  chunks.
- CGMES models with the equipment profile only: normal switch, tap and shunt states, zero
  injections, controls off, a slack at nominal voltage; each filled value is an assumption.
  Connectivity nodes in a bay take the bay's voltage level.

### Changed

- `Estimation { taps, held_out }` is the one settings value for `estimate_with`,
  `estimate_batch_with`, `estimate_batch_chunks_with` and `observability`.
  `Grid::estimate_taps` is removed.
- A CGMES switch without an SSH position lists its normal position as a `switch_normal`
  assumption.

## 0.19.0 (2026-12-16)

**Results change: yes, within the tolerance.** Newton's line search on grids with held
voltages measures the mismatch per node in units of its admittance, so iterates and last
digits differ; a hold next to an ideal source, which stalled, now converges. Where several
generators hold one node with reactive limits, the limited solve starts from the unlimited
one; such cases that hit the iteration limit now converge. A Newton attempt past the nose
point fails as `unsolvable` instead of `iteration_limit` or `stagnation`. All other converged
results, and every estimate at given taps, are unchanged.

### Added

- Tap positions in the state estimate: `Grid::estimate_taps`, `grid.estimate(taps=...)`,
  `gridflow estimate --taps`. Each tap is a continuous unknown, rounded to the nearest step;
  `Estimate::taps` reports position, standard deviation, observability and limit, and the
  other tables are the state at the rounded taps.
- `Grid::observability` (`gridflow observability`): sources and taps the measurements do not
  determine, without estimating.
- `Estimate::bad_data(confidence)`: the χ² test of `J` and the largest normalized residual;
  nothing is removed.
- `Solution::islands()` (`solution.islands`, `--table islands`): per island the largest
  Kirchhoff current mismatch, where it is and its relative size, independent of the solver's
  stopping test.
- `Grid::check` (`grid.check`, `gridflow check GRID --voltages CSV`): another tool's voltages
  evaluated on gridflow's model, every result table recomputed from them;
  `gridflow.pandapower.check(net)` checks pandapower's `res_bus`.
- Newton stops as `unsolvable` when the grid cannot carry the load and names the terminal
  with the largest mismatch.
- MATPOWER case files: `Grid::from_matpower`, `Grid.from_matpower`, `gridflow.load`; MATPOWER's
  cases up to case2869pegase agree with MATPOWER's equations within 3e-13 pu.
- CGMES 2.4.15 and 3.0 models (default feature `cim`): `Grid::from_cgmes`, `Grid.from_cgmes`,
  `gridflow.load`, from folders, zip archives, XML files or texts. Elements keep their mRID;
  everything that cannot be represented is listed in one error. Remote regulation, reactive
  capability curves, static var compensator slopes, mixed node-breaker and bus-branch models
  and phase shifters after Annex D are read; the ENTSO-E conformity models agree with their
  published results.
- A generator can hold another node of its island (`Control::Voltage::node`) along a slope
  `U = U_set − slope·Q` (`slope_v_per_var`).
- A line may join nodes of one voltage class whose rated voltages differ by up to 10 %.
- A generated corpus of weak, meshed, inverter-heavy low-voltage grids, and a README status
  section on what is verified and what is not.

### Fixed

- Several generators at one node lost the reactive power their hold needed beyond the sum of
  their limits before limits applied, so Newton stalled and restarted flat. ENTSO-E's RealGrid
  (6,051 nodes) now converges with limits in 10 iterations.

### Changed

- The estimator indexes nodes once instead of scanning them per voltage measurement: the first
  estimate of a grid with thousands of meters is several times faster.
- A failed solve with reactive limits names the generators at a limit (`Attempt::at_limit`).
- Validation problems of an imported grid name the source rows (`(ACLineSegment 7009…)`).
- Error text escapes bidirectional formatting characters, so a name cannot reorder a terminal.

### Breaking changes

- New variants `StopReason::Unsolvable` and `SolveMethod::Given`; new fields
  `Control::Voltage::{node, slope_v_per_var}` and `Attempt::{mismatch, at_limit}`.
- Shared holds from two nodes (`shared_hold`), holds outside the island (`held_elsewhere`) and
  pandapower lines between buses of different `vn_kv` are refused.
- `gridflow check` takes `-f`, `-o`, `--table` and `--symmetry`.
- `gridflow.load` reads a folder with `.xml` or `.zip` files and no `Node.csv` as CGMES.
- The minimum supported Rust version is 1.88.

## 0.18.0 (2026-12-14)

### Added

- Set generator ratings per scenario with `Profile::sn_va` in Rust or
  `generators.sn_va` in Python. Q(U) and cos φ(P) use the scenario rating.
  VDE Q(U) scales its reactive limit proportionally unless `q_max_var` overrides it.
- `gridflow solve --profiles profiles.json` reads native batch arrays.
  Use JSON `null` for the default in a scenario.

### Breaking changes

- Rust `Profile` literals need `sn_va` and `q_max_var`. Use `Profile::new(id)`
  or `..Profile::default()` for the grid defaults.
- Python batch IDs must be integers in the signed 64-bit range. Generator
  `u_pu`, `sn_va` and `q_max_var` arrays must have shape (scenarios, IDs).

### Fixed

- A shared `q_var` array can leave controlled generators at NaN while
  setting reactive power for other generators.

## 0.17.0 (2026-12-14)

### Added

- Built-in feeder, measured grid and substation in Rust `gridflow::examples`,
  Python `gridflow.example()` and the `gridflow example` command.
- `solve_batch_chunks` and `estimate_batch_chunks` in Rust and Python.
  Each result includes its starting scenario index.
- `voltages()` and `loadings()` read selected batch columns without building
  full tables. Both are available through CLI `solve --batch ... --table`.
- Static Q(U) preset `vde_4105_2026_q_u` for VDE-AR-N 4105:2026-03, Figure 7.
  Set `q_max_var` explicitly. Optional `watt_priority` enforces the inverter
  rating per connection. `limited` includes capability limits and `curtailed`
  includes withheld charging power.

### Breaking changes

- Update exhaustive Rust matches for `Control::Vde4105Qu` and `Limit::Unsupplied`.
  Add `watt_priority` to `Control::QU` literals. JSON defaults to false.
- `BatchNodes` includes `energized`. CLI batch rows include `ok`.
  CSV and JSON stream rows and JSON whitespace has changed.
- Python batch IDs must be one-dimensional. Measured P and Q need matching
  phase counts. Negative voltage and current magnitudes are rejected.
  Native string columns are read-only.

### Fixed

- A disconnected selection yields zero common import and export with the
  lowest affected node ID. Forecast validation precedes probe insertion.
  Capacity searches reject probe ID overflow and use explicit supply flags.
- Loading checks preserve the larger of nearly equal currents.
- `Batch::scenario` retains measurement profiles. Empty Python batch tables
  preserve their shape. CLI output errors return a diagnostic.
- Packaged Rust tests include their generated grid inputs.

## 0.16.0 (2026-12-14)

One conductor's current and loading, one node's phase-to-neutral voltage.

- `Solution::current(branch, side, terminal)` and `Solution::loading(branch, side, terminal)`
  (Python `Solution.current`, `Solution.loading`): the current into a branch at one side and
  conductor, and its loading. `Solution::u_neutral_pu(node, terminal)` (Python
  `Solution.u_neutral_pu`): one node's phase-to-neutral voltage, beside the phase-to-earth `u_pu`.
  Symmetric solutions answer every phase and a neutral without current.
- `ConductorTable::loading` (Python and command-line column `loading`): a line conductor's current
  over `i_rated_a`, the neutral included; a transformer phase's over the rated current of its side;
  none for a transformer neutral or a link. A branch's loading is the largest of its conductors'.
- Faster: `Solution::voltage` and `u_pu` find their row in constant time instead of scanning the
  table; the index is built on the first lookup.
- Changed: `ConductorTable` has a new public field, so struct literals of it need `loading`.

## 0.15.0 (2026-12-13)

Imported elements keep their names.

- `Grid::names`, `Grid::name(id)` and `Grid::id(table, name)` (Python `Grid.names`, a dict from id to
  name, and `Grid.id`): the `name` of every pandapower row (files and networks in memory) and the `id`
  of every SimBench row stay with the element made of it. `Grid::id` gives no id for a name several
  rows share; Python raises `KeyError` saying how many. `Imported::names` and `Name` carry them.
- Messages of the pandapower import and assumptions of the four-wire build name named elements:
  `trafo 3 "T1": no vector group …`.
- The command line writes a `name` column after `id` (or `node`) for a named grid, with control
  characters escaped in the aligned table.
- Removed: `simbench::Network::id` and `Network::ids`, Python `gridflow.simbench_ids`; use
  `Grid::id` and `Grid.names`.

## 0.14.0 (2026-12-13)

Four-wire low-voltage grids from what exports give.

- `Grid::four_wire(&FourWire)` (Python `Grid.four_wire(customer_earthing_ohm)`, command line
  `--four-wire OHMS`): builds a grid's low-voltage part four-wire, TN-C-S: a neutral in every node
  and line, the transformer's star point on it, earthed at the substation (solid unless stated) and
  through the given impedance at each customer. Refuses windings without an earthed star point.
  `Grid::assumptions` names every neutral taken as large as a phase (rule `neutral_conductor`).
- `SequenceParameters::neutral` (JSON `sequence.neutral`): a line with its neutral, a four-core
  cable whose 4×4 matrix comes from the positive sequence by Carson's equations; the positive
  sequence is kept exactly, batch line profiles reach it. Needs `length_m`, refuses zero-sequence data.
- `MatrixParameters::from_geometry`: a line's matrix from its conductors' positions, radii and
  resistances by Carson's equations, checked against OpenDSS.
- Changed: the command line heads assumptions `gridflow: assumed:`; `gridflow check` takes `--quiet`
  and `--four-wire`. `examples/feeder.json` gives line 30 a length.

## 0.13.1 (2026-12-12)

- The README on crates.io and PyPI gives the benchmark of 0.13.0. No change to the code.

## 0.13.0 (2026-12-12)

Phase-to-neutral voltages, and the same bits for Python batches.

- `NodeTable::u_neutral_pu` and `BatchNodes::u_neutral_pu` (Python and command-line column
  `u_neutral_pu`): voltages against the node's neutral, as EN 50160 judges four-wire grids; against
  earth at a node without a neutral, NaN on the neutral's own row.
- Changed: Python batch `nodes["u_pu"]` is computed in the core instead of with NumPy, so it has the
  same bits on every platform.
- The methods guide says where identical bits end: math on the results with the platform's functions
  (`Complex::norm`, NumPy's `abs`) is not covered; `norm_sqr().sqrt()` and the `libm` crate are.

## 0.12.0 (2026-12-12)

The same bits on every platform, and imports that say what they assumed.

- Results are bitwise identical on Linux, macOS, Windows (x86-64 and ARM) and WebAssembly: sines,
  cosines, exponentials and powers come from one portable implementation (the `libm` crate) instead of
  the system's. A test pins the bits natively and in WebAssembly; clippy refuses the system functions.
- `Grid::assumptions` (Python `Grid.assumptions`): what a pandapower or SimBench import filled in where
  the file leaves a value open, by table, row, field (`None` where the file has no column), rule and
  value: a transformer's vector group, an external grid's short-circuit power, zero-sequence data that
  is blank or that the model cannot hold, a blank SimBench `tappos`. The command line prints them to
  stderr, one line per kind; `--quiet` leaves them out.
- `Grid::from_import` and `Grid::from_simbench_csv_with`.
- pandapower `x0x_max` and `r0x0_max` (`_min` for minimum currents) set an external grid's
  zero-sequence impedance; without them it is the positive sequence's, as before.
- Changed: `pandapower::Network::to_model` and `simbench::Network::to_model` return `Imported` (model
  and assumptions); `Grid::from_import` builds the grid from it.
- Fixed: SimBench messages named the element twice (`Storage "Bat": storage 0: …`).

## 0.11.0 (2026-12-11)

pandapower and SimBench files in Rust, line parameters per scenario, and large switched grids up to
240 times faster.

- `Grid::from_pandapower_json` and `gridflow::pandapower`: the JSON files pandapower 2 and 3 write, with the
  ids and refusals of `Grid.from_pandapower`, which uses the same converter. Python
  `Grid.from_pandapower_json`.
- `Grid::from_simbench_csv` and `gridflow::simbench`: SimBench grids from their CSV tables, with
  `Network::id` and `Network::ids` from names to ids. Python `Grid.from_simbench_csv` and `simbench_ids`.
- `gridflow.load` and the command line detect both.
- `LineProfile`, `Batch::line` (Python `updates["lines"]`): impedances, capacitances and rating of a line
  per scenario, to compare cable types or draw unknown ones.
- `Error::Import` with `ImportProblem`: everything an imported network holds that gridflow cannot
  represent, by table, row, field and rule.
- pandapower shunts with `step_dependency_table` take their powers from `shunt_characteristic_table`.
- Grids with many switches solve much faster: the SimBench grid of every voltage level (105,615 nodes,
  73,511 switches) in 0.06 s instead of 15 s.
- Changed: gridflow brings its own sparse LU; `faer` and its dependencies are gone, the unmaintained `paste`
  (RUSTSEC-2024-0436) among them. Results no longer depend on what the processor supports.
- Changed: text in a pandapower column of numbers raises `gridflow.Error` by row (`not_a_number`), not
  `ValueError`.
- Fixed: a pandapower switch without a bus or element ended in an unrelated error; it is a named problem.
- Fixed: a negative `i0_percent` of a pandapower three-winding transformer lost its magnetising current.
- Fixed: a pandapower machine with a rating of zero was refused outside short circuits.

## 0.10.0 (2026-12-11)

Phase-shifting transformers, sensitivities to tap positions, line lengths, and power flows that
converge on large transmission networks.

- `Transformer::shift_deg`: a phase shift of any angle on top of the clock number. `Tap::angle_deg`:
  the angle of the voltage a tap adds, for quadrature boosters and other phase shifters. Both
  balanced and unbalanced, in every calculation.
- Grids with generators that hold a voltage converge from further away: Newton takes the steps of
  the power balance in polar coordinates.
- `Grid.from_pandapower`, `runpp`, `run_timeseries`: any `shift_degree`, `Ratio`, `Symmetrical` and
  `Ideal` taps with angles, tap tables (`trafo_characteristic_table`) and pandapower 2's
  `tap_phase_shifter`, with two and three windings. 58 of pandapower's 69 bundled networks load
  and agree (before: 54).
- `Sensitivities::du_dtap`, `dloading_dtap` with `transformer` and `position` (Python `taps`): the
  change per tap position of every transformer with a tap, or of `transformers`. Command line:
  `--of du_dtap`, `--of dloading_dtap`.
- `SitePhase::Each` (Python and command line `"each"`): sensitivities for each phase of every node
  in one call.
- `Line::length` (`length_m`) and `Grid::distances`: how far each node is from the nearest source or
  a chosen node. pandapower networks bring their line lengths.
- `gridflow::VERSION`: the crate's version.
- Changed: `SensitivityOptions::phase` is a `SitePhase`, and `Sensitivities::column` takes the phase.
  Python `Sensitivities.sites` is a table of `node` and `phase`.
- Changed: `Transformer`, `Tap` and `Line` have these new public fields, so struct literals need them.
- Changed: `runpp` refuses `calculate_voltage_angles` other than `True` (`"auto"` included), which it
  ignored before.
- Fixed: a blank `vector_group`, which pandapower stores as the text `nan`, was refused.
- Fixed: a second tap changer (`tap2_pos`) off its neutral position, spline impedances
  (`tap_dependent_impedance`), pandapower 2's phase shifters, and a `shift_degree` that is no
  multiple of 30 beside a vector group with a clock number were ignored. They are read or refused
  by name.

## 0.9.0 (2026-12-11)

Simulation over time: tap changer delays, batteries and transformer temperatures, with the
caller's control between the steps.

- `Grid::simulation`, `Simulation::step`, `Step` (Python `Grid.simulation`): tap positions with
  delays, states of charge and transformer temperatures carry over from step to step. A failed
  step leaves the simulation as it was; a copy is independent.
- `Regulator::delay_s` and `step_delay_s` (default 15 s and 2 s), `Regulator::delays`.
- `Load::storage` (`Storage`, `Load::storing`): a generator as a battery with state of charge,
  efficiencies and power limits.
- `Transformer::thermal` (`Thermal`, `Cooling`): top-oil and hot-spot temperature, ageing rate and
  loss of life after IEC 60076-7; `Thermal::temperatures` (Python `transformer_temperature`)
  without a grid.
- `Grid.from_pandapower`: `storage` with `max_e_mwh` is a battery, and `tap_control=True` reads
  `DiscreteTapControl` controllers as regulators.
- Changed: pandapower `storage` rows are generators of the grid, so their powers in batches go
  under `generators`, positive to discharge. They were loads. `runpp` and `run_timeseries` keep
  pandapower's sign.
- `Batch::scenario`: one scenario of a batch as a batch of its own.
- Changed: `Regulator`, `Transformer` and `Load` have these new public fields, so struct literals
  need them.
- Fixed: a P(U) control reduces feed-in only. It also reduced the power of a generator that draws,
  such as a charging battery, at high voltage.

## 0.8.0 (2026-12-10)

Short-circuit contributions of inverters and machines, voltage-controlled generators, zigzag
transformers, and pandapower time series, short circuits and SimBench networks.

### Short circuit

- `Load::short_circuit` (`ShortCircuitModel`, `Load::feeding_faults`): loads and generators
  feed faults as a converter, a synchronous or an asynchronous machine (IEC 60909-0:2016).
  `Grid::fault` lists every unit with its power.
- `ShortCircuitTable::rk`, `xk` and `FaultSolution::zk`: the impedance that limits the current.
- `ShortCircuitOptions::lv_tolerance_percent` (10 or 6) sets `c_min`, `c_max` and `K_T`; Python
  `lv_tolerance_percent`, command line `--lv-tolerance`.
- Changed: the low-voltage `c_min` is 0.90, for the default tolerance of ±10 %. It was 0.95,
  which overstated minimum currents by up to 5.6 %.
- Changed: `K_T` takes `c_max` of the transformer's lower-voltage side.
- Three-phase and two-phase faults need no zero-sequence line data.

### Voltage-controlled generators

- `Control::Voltage` (`"mode": "voltage"`, `u_pu`, `q_min_var`, `q_max_var`): a generator holds
  the voltage at its connection within reactive limits (a PV node), in every solve, study and
  batch; generators at one node share equally. Such grids are solved by Newton;
  `Method::FixedPoint` is refused.
- `Profile::u_pu` (Python: `u_pu` in `generators`): the set point per scenario of a batch.
- Power Grid Model's `voltage_regulator` of generators, with `u_ref` in batch updates.

### Transformers

- Zigzag windings, `Winding::Z` and `Winding::Zn` (`"z"`, `"zn"`), in every calculation and input
  format.

### pandapower

- `gridflow.pandapower.run_timeseries`: a time series from profiles keyed `(table, column)`, as
  SimBench gives them, in place of pandapower's.
- `gridflow.pandapower.calc_sc`: three-phase and two-phase faults, in place of pandapower's.
- `gen`, `xward`, `dcline`, `trafo3w`, `impedance`, `ward` and `motor` are read, with their result
  tables; `enforce_q_lims` in `runpp`, `run_timeseries` and `Grid.from_pandapower`; `t3` switches;
  vector groups without a clock number; the short-circuit data of generators and motors.
- `vk_percent` of 100 or more, a negative `i0_percent` and tap positions outside the given range
  are read. A load's `type` is a description unless it is `delta`.
- Changed: a tap acts only for tap changer type `Ratio` or `Symmetrical`, as in pandapower 3;
  SimBench networks were a tap step off.
- `runpp` on the Kerber Vorstadtnetz takes 2.8 ms instead of 3.5 ms.
- A refusal names each table and rule once, with a count.

### Fixed

- Power flow and short circuit no longer find a network singular when a shunt without zero
  sequence, a line with `c0_f` 0 or a star-star transformer without magnetising current is the
  only link between an isolated part and earth.
- Branches with an open side are exact in asymmetric calculations; an open delta or star winding
  carried a round-off error of up to 2e-7 pu.
- `runpp` gives an in-service branch switched open at both ends NaN results, and a transformer's
  own voltage at a side opened by a switch, as pandapower does.

### API

- `Load` gains the field `short_circuit`; `Control` gains the variant `Voltage` and `Winding`
  the variants `Z` and `Zn`. Struct literals and exhaustive matches need them.

## 0.7.0 (2026-12-10)

Dynamic operating envelopes and pandapower networks.

- `Grid::envelopes` (`EnvelopeOptions`, `EnvelopeTable`): per scenario of a forecast batch,
  or the grid as given, the import and the export envelope: the largest power every
  connection can draw or feed in at once, the same for each, on top of the forecast,
  within the voltage band and branch loading, with the binding limit, element and phase.
  A scenario that already breaks a limit has zero with `base_case`. Python:
  `Grid.envelopes`; command line: `gridflow envelopes`.
- pandapower networks: `Grid.from_pandapower` and `gridflow.pandapower.runpp`, which writes
  pandapower's result tables; bus indices are node ids, `element_id` gives the others;
  unsupported elements and values are refused by name. Verified against pandapower on the
  Kerber, CIGRE and a meshed MV/LV network; benchmark rows.
- Hosting capacity refuses a node given twice.
- Switched and tap-changed networks reuse the grid's elimination order: N-1 about 5 %
  faster.
- Verification against Power Grid Model for envelopes, voltage and loading limits; a
  benchmark row.

## 0.6.0 (2026-12-09)

Switching and N-1 contingency analysis.

- `BranchProfile` (`Batch::branch`): per-scenario statuses of lines, links and
  transformers. Scenarios with the same statuses form a switching state, solved on its own
  topology; each state's network is built when solved and dropped after. Python:
  `branches` in batch mappings. Power Grid Model batch updates of `line`, `asym_line`,
  `link` and `transformer` statuses are read.
- `Grid::contingencies` (`ContingencyOptions`, `ContingencyTable`): every line and
  transformer, or chosen branches, out of service in turn, each an exact power flow; per
  outage the voltage extremes, the highest loading, the nodes and load lost and whether a
  limit is broken. Python: `Grid.contingencies`; command line: `gridflow contingencies`.
- `Grid::estimate_batch` refuses branch profiles.
- `CITATION.cff`.
- Verification against Power Grid Model for switched batches; a benchmark row for N-1.

## 0.5.0 (2026-12-09)

Short circuit, hosting capacity, sensitivities and a command line.

- `Grid::short_circuit` (`ShortCircuitOptions`, `ShortCircuitTable`, `FaultCase`,
  `FaultKind`, `TerminalSet`): IEC 60909-0 maximum and minimum `I_k''`, `i_p` and `I_th` at
  every energized node for five fault types, at the worst phase. Faults are solved in the
  phase frame, so on four-wire feeders the current returns through the modelled neutral and
  earthing. Python: `Grid.short_circuit`.
- `Grid::fault` (`Fault`, `FaultSolution`): one fault with its currents per conductor and
  the grid's tables during the fault. Python: `Grid.fault`.
- `Grid::hosting_capacity` (`HostingOptions`, `HostingTable`, `Direction`, `Limit`): per
  node, or the same power at every node (`together`), the largest added generation or load
  within the voltage band, the voltage change (VDE-AR-N 4105, 4110) and branch loading,
  with the binding limit. Python: `Grid.hosting_capacity`.
- `Grid::sensitivities` (`SensitivityOptions`, `Sensitivities`): the derivative of every
  phase voltage and branch loading with respect to P and Q at each node, from one
  factorization of the Newton Jacobian. Python: `Grid.sensitivities`.
- Command line `gridflow` (and `python -m gridflow`): `check`, `solve` (`--batch`),
  `estimate`, `short-circuit`, `hosting-capacity`, `sensitivities`; table, CSV or JSON.
- `gridflow.load` and `gridflow.read_text` refuse a file above 256 MiB before reading it.
- State estimation assembles a smaller gain matrix on metered feeders.
- Verification against Power Grid Model for short circuit, hosting capacity and
  sensitivities; a benchmark row for each.

## 0.4.0 (2026-12-09)

Tap regulation.

- `Model::regulators` (`Regulator`): on-load tap changers that keep the voltage of a
  transformer side, or of a load centre behind line-drop compensation (`r_ohm`, `x_ohm`),
  in `u_set_v ± u_band_v/2`. `Grid::solve` and `Grid::solve_batch` choose the positions,
  regulators in series from the source outward; `Options::taps` (`Taps::Band`, `Lowest`,
  `Highest`, `Hold`) says which position in the band.
- `Solution::regulators` (`RegulatorTable`: tap, controlled voltage, `RegulatorState`
  in band, outside, at limit, off); `BatchSolution::taps`, `BatchSolution::regulators`.
- `Error::Regulation` (kind `regulation`) when regulators do not settle within their bound.
- Validation: regulators need a known transformer with a tap, at most one each, positive set
  point and band, non-negative compensation and at most 255 tap positions.
- The Power Grid Model reader reads `transformer_tap_regulator` instead of ignoring it.
- Fix: a tap range given from `min` above `max` now moves the winding voltage the other way,
  as the field names say (before, the sign was ignored).
- Python: `Grid.solve(taps=…)`, `Grid.solve_batch(taps=…)`, `Solution.regulators`,
  `BatchSolution.regulators`.
- Verification: tap positions and voltages against Power Grid Model's automatic tap
  changing (every strategy, line-drop compensation, cascade, asymmetric, batch); a benchmark
  row for a year with a regulated HV/MV transformer.

Faster state estimation, same results.

- The estimation system is factorised as a block `LDLᵀ` in an order taken from the network,
  each pin's voltage pivoted together with its Kirchhoff multipliers, with the structure of
  the factor computed once per grid. Steps are solved to a forcing term and the starting
  power flow to a loose tolerance; a start that violates Kirchhoff's law is first moved to
  the nearest point that satisfies it, so the loose start converges where a tight one does.
  On the benchmark feeder a fresh single estimate takes 1.45 ms instead of 2.6 ms and a year
  of hourly estimates 0.55 s instead of 0.94 s (on a par with Power Grid Model's
  iterative-linear estimator, 1.6× faster than its Newton estimator).

## 0.3.0 (2026-12-09)

State estimation.

- `Grid::estimate`: weighted least-squares state estimation from voltage (magnitude and
  optionally angle), power and current-magnitude measurements, with the network equations
  as exact constraints and the scheduled powers of unmetered loads and generators as
  pseudo-measurements (`Options::pseudo_sigma`). Symmetric and asymmetric, per phase where
  a measurement names one. `Estimate` gives the solution tables, the objective, the degrees
  of freedom and a `MeasurementTable` with residuals and normalized residuals
  (`MeasurementTable::worst` points to bad data).
- `Error::NotObservable` (kind `not_observable`) when the measurements do not determine
  the state; `SolveMethod::Wls` in convergence reports.
- `Grid::estimate_batch`: time series of measurements (`MeasurementProfile`,
  `Batch::measurement`) and schedules, over all cores; `BatchSolution::objective` per step.
- Model: `measurements` (`Measurement::Voltage`, `Power`, `Current`) in gridflow JSON, with
  validation rules for them. The Power Grid Model reader turns voltage, power and current
  sensors into measurements instead of ignoring them.
- Python: `Grid.estimate`, `Grid.estimate_batch`, `Estimate`, `BatchSolution.objective`.
- Verification: estimates against Power Grid Model, and the VDE FNN accuracy for
  low-voltage state estimation with smart meters at 15 % of households.

## 0.2.0 (2026-12-08)

Grid-code inverter control.

- Generator control after EN 50549-1:2019 and VDE-AR-N 4105:2018-11: fixed cos φ, cos φ(P)
  (with the VDE standard curve as default), Q(U) and P(U), set per generator with `control`
  and the rating `sn_va` (`Control`, `Excitation`, `Load::controlled`). Q(U) and P(U) are
  solved inside both methods, with exact Newton derivatives, in single solves and batches.
- Appliance tables gain `curtailed` (active power held back by P(U)) and `limited` (a control
  at the end of its characteristic or reducing P), in Rust, Python and batch results.
- Validation: rules for controls (`missing_rating`, `bad_points`, `too_many_points`,
  `q_with_control`, `control_on_load`, `control_needs_constant_power`).
- `Attempt::controls`: a solve that does not converge names the Q(U) and P(U) generators at
  the node where the residual was largest.
- Verification: an OpenDSS feeder with `InvControl` volt-var and volt-watt.

## 0.1.0 (2026-12-08)

The power-flow core.

- `Grid`: load a grid from gridflow JSON (`Grid::from_json`, written back by `to_json`), the
  Power Grid Model input format (`Grid::from_pgm_json`) or a `Model` built in code. It is
  validated once, with every problem reported at once by element, field, rule and fix.
- Conductor model: nodes with terminals a, b, c, n, earthing per terminal (solid or an
  impedance), refusal of floating conductors.
- Elements: sequence and matrix lines (pi model), links, two-winding transformers (every
  vector group, taps), sources, loads and generators (wye, delta, single-phase, ZIP), shunts.
- `Grid::solve`: fixed point with Anderson acceleration and Newton-Raphson (current
  injection), `Method::Auto` falling back from one to the other; `Symmetry::Auto` choosing
  symmetric or asymmetric. The result converges within the tolerance or is
  `Error::NotConverged` listing every attempt.
- Results: node, branch, conductor, appliance and per-phase connection tables, losses,
  convergence history.
- `Grid::solve_batch`: a `Batch` of dense load, generator and source profiles (`Profile`,
  `SourceProfile`; NaN keeps the grid's value), solved in lockstep blocks over all cores,
  bitwise identical for any thread count; Power Grid Model batch updates
  (`Grid::batch_from_pgm_json`). `BatchSolution::nodes` gives the node voltages and
  `BatchSolution::flows` the branch flows and loading, appliance powers and losses of every
  scenario, keyed by element; failed scenarios are NaN.
- Isolated three-wire networks (fed only through `d` or `y` windings) are referenced to
  earth by a negligible symmetric capacitance; a floating neutral is refused. A grid
  without a source is refused (`no_source`), as is earthing on a winding that cannot use
  it (`unused`). Transformer loading is the worst phase current over the rated current.
  The fixed point stops on divergence, and `Method::Auto` moves on to Newton at once.
- Sparse LU in the style of KLU: approximate minimum degree ordering on `A + Aᵀ` and
  left-looking LU with partial pivoting (faer), computed once per grid and symmetry.
- Input limits (`Limits`) refuse oversized input before parsing.
- The crate builds for `wasm32-unknown-unknown` (batches run single-threaded there).
- Python package `gridflow`: `load`, `Grid`, `Solution` and `BatchSolution` with NumPy
  tables, pandas and polars export, batches from NumPy arrays or Power Grid Model updates.
  Built with PyO3 and maturin, abi3 wheels for CPython 3.11 and later; the release workflow
  publishes it to PyPI with trusted publishing.
- Verification against Power Grid Model and OpenDSS (`oracle/`, `just oracle`) and a
  benchmark against Power Grid Model (`just bench`).
- Documentation site (Zola): landing page, guides with an on-page table of contents,
  structured data, `llms.txt`.

## 0.0.1 (2026-12-08)

Reserves the name. No API yet.

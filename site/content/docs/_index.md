+++
title = "Documentation"
description = "Guides for power flow, state estimation, short circuit, hosting capacity, envelopes, N-1, sensitivities and time simulation in Rust and Python."
sort_by = "weight"
template = "section.html"
page_template = "page.html"

[extra]
head_title = "Documentation: power flow in Rust and Python"
+++

A **power flow** (or load flow) computes the steady state of an electrical grid: given
where power is consumed and produced, it finds the voltage at every node and the current
in every line and transformer. From those follow the checks a grid planner or operator
needs: do voltages stay within their band (for example ±10 % in EN 50160), is any cable or
transformer overloaded, how large are the losses.

Low-voltage feeders are **unbalanced**: households, heat pumps and solar inverters connect
to single phases, and the **neutral** carries the rest. gridflow models every conductor,
neutral and earthing included, and uses the faster symmetric model when a grid is balanced.
The guides cover [batches](@/docs/batches.md) of many scenarios,
[simulation over time](@/docs/simulation.md) with your own control, [state
estimation](@/docs/estimation.md), [short circuit](@/docs/short-circuit.md), [hosting
capacity](@/docs/hosting-capacity.md), [operating envelopes](@/docs/envelopes.md),
[contingencies](@/docs/contingencies.md) (N-1),
[sensitivities](@/docs/sensitivities.md) and the
[command line](@/docs/cli.md). Grids load from [Power Grid Model](@/docs/power-grid-model.md)
files, [pandapower](@/docs/pandapower.md) networks and [SimBench](@/docs/simbench.md) grids as they are.

Start with [getting started](@/docs/getting-started.md); the [grid model](@/docs/model.md)
is the reference for the JSON format, [methods](@/docs/methods.md) explains how a result is
computed and where each equation comes from. The [scope](@/docs/scope.md) says what is
covered and what is not.

+++
title = "Documentation"
description = "What a power flow is, how to run one in Rust and Python, and how gridflow computes and checks its results."
sort_by = "weight"
template = "section.html"
page_template = "page.html"
+++

A **power flow** (or load flow) computes the steady state of an electrical grid: given
where power is consumed and produced, it finds the voltage at every node and the current
in every line and transformer. From those follow the checks a grid planner or operator
needs: do voltages stay within their band (for example ±10 % in EN 50160), is any cable or
transformer overloaded, how large are the losses.

Distribution grids need more than the textbook balanced case. Low-voltage feeders are
**unbalanced**: households, heat pumps and solar inverters connect to one phase or another,
so the three phases carry different currents and the **neutral** conductor carries the
rest. Its voltage rises along the feeder, which a single-phase (symmetric) model cannot
show. gridflow models every conductor, including the neutral and its earthing, and falls
back to the fast symmetric model when a grid is balanced. Studies of hosting capacity or
of a year of smart-meter profiles need thousands of power flows of one grid, which is what
[batches](@/docs/batches.md) are for. Where the loads are not known but measured in part,
a [state estimate](@/docs/estimation.md) finds the state that best fits the measurements.

Start with [getting started](@/docs/getting-started.md); the [grid model](@/docs/model.md)
is the reference for the JSON format, [methods](@/docs/methods.md) explains how a result is
computed and where each equation comes from. The [scope](@/docs/scope.md) says what is
covered and what is not.

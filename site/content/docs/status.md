+++
title = "Status"
description = "What gridflow implements today, and what the first release brings."
weight = 120
+++

gridflow is **reserved**: version 0.0.1 holds the name and the project setup and has no
API yet.

## Planned for the first release

| Part | Scope |
|---|---|
| Power flow | Newton-Raphson and a method for radial grids; symmetric and three-phase unbalanced |
| Grid model | nodes, lines, cables, transformers, loads, generators, sources; typed units |
| Input | its own JSON and the Power Grid Model input format |
| Results | voltages, currents, branch loading, losses, convergence report |
| Verification | the same grids solved by Power Grid Model and other open tools, compared in CI |

## Not in scope

Transmission-grid studies, optimal power flow, dynamics and protection.

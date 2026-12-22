# A recorded feeder: SoCal 28-Bus

`week.csv` and `feeder.json` are adapted from

> Y. Xie, L. Werner, K. Chen, T.-L. Le, C. Ortega and S. Low, *A Digital Twin of an Electrical
> Distribution Grid: SoCal 28-Bus Dataset*, [arXiv 2504.06588](https://arxiv.org/abs/2504.06588),
> <https://github.com/caltech-netlab/digital-twin-dataset>

licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These two files stay
under that licence, not gridflow's. They are not part of the published crate or wheel. The data
comes without warranty.

Changes made: from the public sample (14 to 21 November 2024), the fundamental phasors of six of
the meters, turned to a common instant per 10 s sample, became 15-minute means of voltage magnitude
(V), active power (W) and reactive power (var) per phase; a mean needs half of its samples and is
empty otherwise. `feeder.json` is the network behind transformer tr_117 with that week's switch
states as a gridflow model. `oracle/socal.py` makes both files and lists what it assumes.

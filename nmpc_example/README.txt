Native NMPC single-route supplement, v1 (2026-12-01)

This example runs the corrected-plant controller on the first frozen WGAN TEST
layout (test_130001; 1000 m profile, zero injected bumps). It executes an
idealized zero-delay closed loop with a 50 ms release period. The reference
comes from the original native held-out episode. The road CSV and metadata
are byte-identical to the learned-controller evaluation supplement.

1. Extract all files into a writable directory.
2. Use Python 3.10.10 and the four pinned packages in requirements.txt,
   e.g. python -m pip install -r requirements.txt in a clean environment.
3. From the extracted root, run python run_nmpc.py --output replay.json
   (the replay itself needs no network). A zero exit status records a pass.
4. Check pass_all_checks and trace_max_absolute_errors in replay.json.
   Output reports local dependency versions, simulated outcomes and differences.

The optimizer runs afresh at each control decision, using the current simulated
state and current preview. The archived commands and plant samples are used
only for comparison after simulation. The archived four trace arrays span all
internal plant samples (time, position, speed and vertical seat acceleration).
The reference includes the ordered control actions, route time, distance,
seat RMS, peak, objective, Wk-weighted RMS and weighted VDV, solver failures
and command counts. Array tolerances and scalar tolerances are explicit in
reference/expected.json and are absolute in the listed units. A different
numerical library, platform or processor may give different results. Runtime
and real-time deadline claims are outside this deterministic replay.

The 5-DOF symmetric predictor, seven-DOF plant, release scheduler and
frequency-weighting implementation are the frozen computational sources.
The historical vehicle module in source/NMPC_WGAN.py contains the verbatim
parameter, class and helper definitions used to build this predictor. Historical
notebook, plotting and unrelated evaluation entry points were omitted. The
original module and archived inputs are identified by SHA-256 in provenance.json.
The installed CasADi release is required by the inherited controller module;
the active FastModalMPC uses scipy.optimize SLSQP with analytic gradients.

One layout from the primary native (zero-delay) NMPC benchmark is supported
here. This archive does not replay all 120 native roads, tunings or delayed
controllers, train an agent, or test a physical vehicle.

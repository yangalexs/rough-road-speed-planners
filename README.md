# Rough-road speed-planner benchmark

Data and evaluation code for *A Simulation Workflow for Rough-Road Construction and Closed-Loop Evaluation of Speed Planners* (Applied Sciences manuscript `applsci-4737543`). Release `v1.0` corresponds to the revised manuscript.

## Download the reviewer archive

Open **Releases → v1.0 → Assets** and download the four files listed below into one directory. For an offline copy of this project, the same files are in `release-assets/`.

| File | Contents |
| --- | --- |
| `Paper1_reproducibility_v1.zip` | 288 road profiles with layout records, 20 frozen SAC and TD3 policies with their training seeds and evaluation configurations, evaluation code, 2,400 policy–road reference results, a single-road NMPC replay and numerical verification records. |
| `Travel_Time_Sensitivity.zip` | Calibration rules, frozen settings, test road pairs and simulation drivers for the travel-time sensitivity analysis in Section 6.4 and Appendix Table D.5. |
| `recompute_table_d5.py` | Recomputes Table D.5 directly from the paired measurements in `Travel_Time_Sensitivity.zip`. |
| `README.txt` | Download and execution notes that travel with the release assets. |

The repository's [SHA256SUMS](SHA256SUMS) lists the SHA-256 digest of each download. The main archive also includes a member-level manifest in `SHA256.json`.

## Recompute Table D.5

From the directory containing the four downloads, run the following command with Python 3. It uses only the standard library.

```sh
python recompute_table_d5.py
```

The output lists each road source and planner. With the fixed 55 km/h calibration, 16 of 20 policy mean travel-time differences and 172 of 240 paired road differences fall within 1 s. The expanded calibration gives 17 of 20 and 188 of 240. The companion ZIP also records the inputs used by the full simulation drivers, which refer to the authors' original benchmark and matched-time directory layouts.

## Replay the benchmark

Extract `Paper1_reproducibility_v1.zip` into a working directory. Start each example below from that extracted directory. SAC and TD3 use the recorded Python, NumPy, SciPy and PyTorch versions in [tested_runtime.json](controller_evaluation/tested_runtime.json). The NMPC example has its own [requirements file](nmpc_example/requirements.txt).

| Material | Location inside the extracted archive |
| --- | --- |
| Road elevations and scenario definitions | `controller_evaluation/roads/` stores the CSV profiles and companion JSON layout records. `controller_evaluation/manifest.json` maps each road ID to both files. |
| Policy weights, seeds and configurations | `controller_evaluation/policies/` contains the frozen actors, configurations and provenance for seeds 22, 42, 73, 104 and 205. |
| Reference outcomes | `controller_evaluation/reference_results/` groups the original per-road metrics by policy and test domain. |
| Numerical and spectral checks | `verification/` contains scripts and paired results for the integration grid, road grid, historical spectra and matched-time comparisons. |

**Replay a learned planner.** This case evaluates SAC, seed 42, on WGAN test layout `test_130001`. The output includes the simulated trajectory and route metrics. [Evaluation code](controller_evaluation/portable_evaluate.py)

```sh
cd controller_evaluation
python portable_evaluate.py --package-root . --policy-id SAC_WGAN_s42_qv1 --road-id WGAN/test/test_130001 --output ../replay_case
```

**Replay NMPC on the same road.** The controller computes the commands afresh. The output file reports `pass_all_checks` and the differences from the archived reference. [NMPC code](nmpc_example/run_nmpc.py)

```sh
cd nmpc_example
python -m pip install -r requirements.txt
python run_nmpc.py --output replay.json
```

**Verify the paired comparisons.** This command uses the Python standard library to check file hashes and reconstruct the paired comparisons for the plant grid, road grid and matched travel times. [Verification code](verification/verify_evidence.py)

```sh
cd verification
python verify_evidence.py
```

The four historical road metadata records use relative labels for files from the original generator workspace. Their archived centerlines and event positions support the historical spectrum check.

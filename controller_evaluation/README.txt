Paper 1. Paired speed-planner evaluation. Reviewer release, 2026-12-01.
This archive runs trained SAC/TD3 policies on a selected frozen road. It includes 20 final actors (five seeds for each of four training conditions), 288 road profiles and their layout metadata, 2,400 reference records, and the recorded numerical flags. NMPC execution, GAN or policy training, and raw source point clouds are outside this archive.

Unzip the files together and use a Python environment with the package versions listed in tested_runtime.json. An example command from the extracted directory is

python portable_evaluate.py --package-root . --policy-id SAC_WGAN_s42_qv1 --road-id WGAN/test/test_130001 --output ../replay_case

Read reference_results/<policy identity>/<test domain>/roads.json to locate the corresponding whole-route result. The original engine and actor bytes are unchanged. The release entry point verifies the exported configuration checksum after converting the training continuation pointer to a repository-relative name. Original configuration and checkpoint checksums remain recorded in lineage proofs. Exported road records use the packaged CSV path. All numerical values in these records are preserved.

Road labels WGAN, ISO and MEASURED denote the source of regular background roughness. ISO denotes an analytically synthesized background with the specified level matching. Scheduled disturbances within a layout use the same measured templates. The separate expanded-data road generator and its controlled-road validation did not supply these controller inputs.

Run SHA-256 checks against manifest.json to verify file integrity. The original same-machine relocation study reproduced 30 whole-route/command metrics in three zero-bump runs. Both the original and release copies are evaluation archives, with single-host numerical checks. Ratings of ride comfort concern simulated vertical seat acceleration. The individual event outputs do not implement the later road-level union-of-contact-windows statistic.

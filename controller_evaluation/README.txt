Replaying SAC and TD3 speed planners

Run the following example from controller_evaluation/ after extracting the
archive. See tested_runtime.json for the recorded software versions.

python portable_evaluate.py --package-root . --policy-id SAC_WGAN_s42_qv1 --road-id WGAN/test/test_130001 --output ../replay_case

To load the inputs and construct the actor without running the simulation,
replace --output ../replay_case with --check-only. The keys under policies
and roads in manifest.json identify the available inputs. The 20 actors
cover two algorithms, two training backgrounds and five seeds.

Compare result.json with the corresponding record in
reference_results/<policy id>/<test domain>/roads.json. The 2,400 records
contain whole-route results. For local vibration, the evaluation script
measures individual events. Combining overlapping contact windows requires
additional analysis.

The 288 stored profiles use three backgrounds. WGAN denotes archived
generated pavement patches, ISO denotes a synthetic inverse-square spectrum
and MEASURED denotes resampled pavement measurements. The versions of a
given layout share the same measured bumps. Replaying the stored roads
requires only their elevations and layout records.

Each actor retains the original weights and the training lineage record.
The exported configuration uses a relative path for the continuation
pointer. The packaged TD3 source uses a descriptive prefix for eleven
optional reporting settings. Inference uses the same network, parameters
and control logic. The ten exported TD3 configurations identify the source
included here. The v1.0 source and export digests are preserved separately
in manifest.json under upstream_sha256. The files map contains the
digests and byte counts for this distribution.

The release supports inference. Resuming training requires the optimizer,
critic and replay states. Numerical results can vary across platforms.

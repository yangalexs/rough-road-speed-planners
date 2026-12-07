"""Replay and compare the frozen single-route, zero-delay NMPC supplement."""
import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("nmpc_replay.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for relative, digest in manifest["files"].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Release file differs from the manifest: {relative}")

    sys.path.insert(0, str(root / "benchmark" / "mpc"))
    sys.path.insert(0, str(root / "benchmark" / "metrics"))
    from comfort_metrics import dense_metrics
    from fast_modal_mpc import FastModalMPC
    from latency_closedloop import run_episode
    from move_blocked_mpc import MPCConfig

    reference = json.loads((root / "reference" / "expected.json").read_text(encoding="utf-8"))
    settings = reference["controller"]
    controller = FastModalMPC(MPCConfig(**{f.name: settings[f.name] for f in fields(MPCConfig)}))
    metrics, env, _, decisions = run_episode(
        root / "roads" / "test" / "WGAN" / "test_130001.csv", controller,
        latency_s=0., env_config=reference["environment"]
    )
    if metrics["road_sha256"] != reference["road_sha256"] or not metrics["completed_route"]:
        raise RuntimeError("Route did not match the archived completed episode")
    values = {k: metrics[k] for k in reference["episode"]}
    weighted = dense_metrics(env.trace["t"], env.trace["a_seat"])["wk_weighted"]
    values["wk_rms_m_s2"] = weighted["rms_m_s2"]
    values["wk_vdv_m_s1p75"] = weighted["vdv_m_s1p75"]
    expected = {**reference["episode"], **reference["weighted"]}
    differences = {k: abs(values[k] - v) for k, v in expected.items()}
    errors = {}
    passed = True
    with np.load(root / "reference" / "plant_trace.npz", allow_pickle=False) as original:
        for name in ("t", "s", "v", "a_seat"):
            simulated = np.asarray(env.trace[name])
            same_shape = simulated.shape == original[name].shape
            errors[name] = float(np.max(np.abs(simulated - original[name]))) if same_shape else None
            passed &= bool(same_shape and errors[name] <= reference["trace_atol"][name])
    actions = np.array([d["action"] for d in decisions])
    expected_actions = np.load(root / "reference" / "actions.npy", allow_pickle=False)
    same_actions = actions.shape == expected_actions.shape
    errors["actions"] = float(np.max(np.abs(actions - expected_actions))) if same_actions else None
    passed &= bool(same_actions and errors["actions"] <= reference["trace_atol"]["actions"])
    passed &= all(err <= reference["metric_atol"][k] for k, err in differences.items())
    report = dict(
        release=manifest["release"], route="test/WGAN/test_130001", simulated_delay_s=0,
        completed_route=metrics["completed_route"], plant_samples=len(env.trace["t"]),
        solver_requests=len(actions), values=values, expected=expected, absolute_errors=differences,
        trace_max_absolute_errors=errors, pass_all_checks=bool(passed),
        runtime={"python": platform.python_version(), **{k: version(k) for k in manifest["libraries"]}}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())


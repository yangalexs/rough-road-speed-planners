"""Portable inference-only reproduction of an already registered RL policy.

This separate entry point does not train, resume, select policies, or replace the
original full-lineage/formal-test validators. Original configs and an exported
lineage proof are retained byte-for-byte as evidence; their old absolute paths
are never followed here. Files are located only through the package manifest.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import sys
import time

import numpy as np
import torch

sys.dont_write_bytecode = True
torch.set_num_threads(1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


class Package:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest_path = self.root / "manifest.json"
        self.manifest = read_json(self.manifest_path)
        self.manifest_sha256 = digest(self.manifest_path)
        self.checked = {}
        if not isinstance(self.manifest.get("files"), dict):
            raise ValueError("Manifest.files must map package-relative paths to hashes")
        if self.manifest.get("sources_root") != "sources":
            raise ValueError("Expected adjacent frozen-source folders below sources/")
        registered_entry = self.file("portable_evaluate.py")
        if digest(__file__) != digest(registered_entry):
            raise ValueError("Running entry point differs from the manifest-registered version")

    def file(self, name):
        if not isinstance(name, str) or "\\" in name or ":" in name:
            raise ValueError("Only POSIX package-relative file names are allowed")
        relative = PurePosixPath(name)
        if relative.is_absolute() or any(p in ("", ".", "..") for p in relative.parts):
            raise ValueError("Unsafe package-relative path: " + name)
        path = (self.root / Path(*relative.parts)).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("Missing file or link escaping package: " + name)
        record = self.manifest["files"].get(name)
        if not isinstance(record, dict):
            raise ValueError("File is not registered in package manifest: " + name)
        actual = digest(path)
        if actual != record.get("sha256") or path.stat().st_size != record.get("bytes"):
            raise ValueError("Package file integrity mismatch: " + name)
        self.checked[name] = actual
        return path

    def source(self, relative):
        return self.file("sources/" + relative)

    def check_manifest_unchanged(self):
        if digest(self.manifest_path) != self.manifest_sha256:
            raise ValueError("Package manifest changed during execution")


def load_module(name, path):
    path = Path(path).resolve()
    old = sys.modules.get(name)
    if old is not None:
        if Path(old.__file__).resolve() != path:
            raise ValueError("An unrelated module already owns import name " + name)
        return old
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_sources(package, method):
    # Check the complete import closure before executing any copied source.
    names = ["environment/common_env.py", f"training/algorithms/{method.lower()}.py",
             "metrics/comfort_metrics.py", "metrics/postprocess_mpc.py",
             "evaluation/event_windows.py"]
    paths = {name: package.source(name) for name in names}
    for folder in ("environment", "metrics", "evaluation"):
        sys.path.insert(0, str(package.root / "sources" / folder))
    env = load_module("common_env", paths["environment/common_env.py"])
    algorithm = load_module("portable_algorithm_" + method,
                            paths[f"training/algorithms/{method.lower()}.py"])
    comfort = load_module("comfort_metrics", paths["metrics/comfort_metrics.py"])
    events = load_module("event_windows", paths["evaluation/event_windows.py"])
    post = load_module("postprocess_mpc", paths["metrics/postprocess_mpc.py"])
    return env, algorithm, comfort, events, post


class ActorPolicy:
    """Construct only the frozen actor, with exactly the formal inference path."""
    def __init__(self, module, config, actor_path):
        self.method = config["method"]
        values = dict(config["algorithm"])
        values["device"] = "cpu"
        acfg = getattr(module, self.method + "Config")(**values)
        common = dict(obs_dim=4018, act_dim=1,
                      action_low=np.array([-3.7], dtype=np.float32),
                      action_high=np.array([2.5], dtype=np.float32),
                      hidden_dim=acfg.hidden_dim,
                      num_hidden_layers=acfg.num_hidden_layers)
        if self.method == "SAC":
            self.actor = module.SquashedGaussianActor(
                **common, log_std_min=acfg.log_std_min, log_std_max=acfg.log_std_max)
        elif self.method == "TD3":
            self.actor = module.DeterministicActor(**common)
        else:
            raise ValueError("Only the archived SAC and TD3 actors are supported")
        # Preserve the original FP32 weights AND FP32 scaling buffers before
        # promoting to FP64. Do not regenerate mathematical 3.1 / -0.6 in FP64.
        self.actor.cpu().float()
        before = digest(actor_path)
        payload = torch.load(actor_path, map_location="cpu", weights_only=True)
        if digest(actor_path) != before:
            raise ValueError("Actor file changed during loading")
        if not isinstance(payload, dict) or set(payload) != {"actor"}:
            raise ValueError("Expected actor-only payload, without optimizer/replay state")
        if not all(torch.is_tensor(v) and torch.isfinite(v).all()
                   for v in payload["actor"].values()):
            raise ValueError("Actor contains invalid or nonfinite tensors")
        self.actor.load_state_dict(payload["actor"], strict=True)
        self.actor.double().eval()

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float64)
        if obs.shape != (4018,) or not np.isfinite(obs).all():
            raise ValueError("Expected 4018 finite, unrounded float64 observations")
        with torch.inference_mode():
            tensor = torch.as_tensor(obs[None, :], dtype=torch.float64)
            if self.method == "SAC":
                mean, _ = self.actor(tensor)
                action = self.actor.action_scale * torch.tanh(mean) + self.actor.action_bias
            else:
                action = self.actor(tensor)
        result = action.numpy().reshape(-1)
        if result.shape != (1,) or not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite or incorrectly shaped actor output")
        return result


def prepare(package, policy_id, road_id):
    policy = package.manifest["policies"][policy_id]
    road = package.manifest["roads"][road_id]
    config_path = package.file(policy["config"])
    actor_path = package.file(policy["actor"])
    proof_path = package.file(policy["lineage_proof"])
    csv_path = package.file(road["csv"])
    metadata_path = package.file(road["metadata"])
    config = read_json(config_path)
    proof = read_json(proof_path)
    if digest(config_path) != policy["export_config_sha256"]:
        raise ValueError("Export configuration checksum mismatch")
    bindings = {"source_policy_id": policy_id,
                "original_config_sha256": policy["original_config_sha256"],
                "original_final_sha256": policy["original_final_sha256"],
                "actor_only_sha256": digest(actor_path),
                "verifier_source_sha256": "71d828b74d9e6abd443f5ae725af6bb11d21dc29478cf380369dc908b759f63f"}
    for key, expected in bindings.items():
        if proof.get(key) != expected:
            raise ValueError("Export proof is not bound to the selected policy: " + key)
    for key in ("exported_actor_tensors_equal_to_final", "original_lineage_verifier_passed",
                "inference_only_export"):
        if proof.get(key) is not True:
            raise ValueError("Missing asserted exporter verification: " + key)
    if proof.get("full_training_resume_supported") is not False:
        raise ValueError("Inference-only export must not assert training-resume support")
    if proof.get("lineage", {}).get("root_seed") != config["seed"]:
        raise ValueError("Export proof has another independent training seed")
    for pkey, ckey in (("method", "method"), ("train_condition", "condition"),
                      ("seed", "seed"), ("qv_multiplier", "qv_multiplier"),
                      ("transition_budget", "transition_budget")):
        if policy[pkey] != config[ckey]:
            raise ValueError("Manifest/config policy identity differs: " + pkey)
    if policy["transition_budget"] != 200000:
        raise ValueError("This export entry point is for fixed final 200k policies")
    if policy["method"] not in ("SAC", "TD3"):
        raise ValueError("Unsupported policy method")
    metadata = read_json(metadata_path)
    if digest(csv_path) != metadata.get("csv_sha256"):
        raise ValueError("Road CSV does not match the hash in its original metadata")
    if metadata["condition"] != road["condition"]:
        raise ValueError("Road condition differs from its original metadata")
    for key in ("split", "layout_id"):
        if metadata["layout"][key] != road[key]:
            raise ValueError("Road identity differs from its original metadata: " + key)
    envmod, algorithm, comfort, events, post = load_sources(package, policy["method"])
    sources = {k.replace("\\", "/"): v for k, v in config["source_sha256"].items()}
    for key in ("environment/common_env.py", f"training/algorithms/{policy['method'].lower()}.py"):
        if sources[key] != digest(package.source(key)):
            raise ValueError("Exported source does not match original policy: " + key)
    ecfg = dict(config["environment"])
    if set(ecfg) != set(envmod.DEFAULT_CONFIG):
        raise ValueError("Unexpected environment configuration fields")
    for key, value in envmod.DEFAULT_CONFIG.items():
        if key not in ("Q_v", "record_trace") and ecfg[key] != value:
            raise ValueError("Environment differs from the archived nominal contract: " + key)
    if ecfg["Q_v"] != envmod.DEFAULT_CONFIG["Q_v"] * config["qv_multiplier"]:
        raise ValueError("Stage cost multiplier differs from original configuration")
    actor = ActorPolicy(algorithm, config, actor_path)
    package.check_manifest_unchanged()
    return dict(policy=policy, road=road, config=config, environment=ecfg,
                metadata=metadata, csv_path=csv_path, proof_path=proof_path,
                envmod=envmod, actor=actor, comfort=comfort, events=events, post=post)


def evaluate(package, policy_id, road_id, output):
    prepared = prepare(package, policy_id, road_id)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Existing output is preserved; choose an empty directory")
    # An output may be inside or outside the package, but must never replace an
    # existing archive file. The no-overwrite check above also applies to resume.
    output.mkdir(parents=True, exist_ok=True)
    ecfg = dict(prepared["environment"], record_trace=True)
    env = prepared["envmod"].VehicleEnv([prepared["csv_path"]], ecfg)
    env.reset(seed=0, road_path=prepared["csv_path"])
    sparse = []
    error = None
    started = time.perf_counter()
    try:
        for _ in range(int(math.ceil(ecfg["max_episode_seconds"] / ecfg["control_dt"])) + 2):
            obs = env.observation(dtype=np.float64)
            action = prepared["actor"].act(obs)
            _, reward, done, info = env.step(action)
            if not np.isfinite(reward):
                raise FloatingPointError("Nonfinite interval reward")
            sparse.append(info)
            if done:
                break
        else:
            raise RuntimeError("Explicit maximum control-step count reached")
    except (FloatingPointError, ValueError, RuntimeError) as exc:
        error = repr(exc)
    metrics = env.metrics()
    success = bool(env.terminated and not env.truncated and error is None)
    fields = ["t", "s", "v_kmh", "dt", "a_cmd", "a_seat", "seat_energy",
              "speed_energy", "grade_energy", "command_energy", "cost",
              "interval_peak", "plant_substeps"]
    arrays = {key: np.array([row.get(key, np.nan) for row in sparse]) for key in fields}
    env.save_trace(output / "dense.npz")
    np.savez_compressed(output / "steps.npz", **arrays)
    derived = None
    if sparse and env.t > 0:
        trace = {key: np.asarray(value) for key, value in env.trace.items()}
        comfort = prepared["comfort"].dense_metrics(trace["t"], trace["a_seat"])
        if abs(comfort["raw_dense"]["rms_m_s2"] - metrics["seat_rms_m_s2"]) > 1e-9:
            raise AssertionError("Dense and simulator continuous RMS differ")
        if abs(comfort["raw_dense"]["peak_abs_m_s2"] - metrics["peak_abs_seat_m_s2"]) > 1e-9:
            raise AssertionError("Dense and simulator peak differ")
        if abs(float(np.sum(arrays["seat_energy"])) - comfort["raw_dense"]["energy_m2_s3"]) > max(1e-8, abs(env.seat_energy)*1e-10):
            raise AssertionError("Control-interval and dense seat energies differ")
        starts = np.arange(len(sparse)) * ecfg["control_dt"]
        if not np.allclose(arrays["t"] - arrays["dt"], starts, rtol=0, atol=2e-8):
            raise AssertionError("Unexpected control-release clock")
        commands = prepared["post"].command_metrics(
            [{"t_before": float(t), "a_cmd": float(u)}
             for t, u in zip(starts, arrays["a_cmd"])], comfort["duration_s"], ecfg["control_dt"])
        local = prepared["events"].analyze(trace["t"], trace["s"], trace["a_seat"], prepared["metadata"])
        if local["bump_events"]:
            wt, _, wa = prepared["comfort"].resample_and_weight(trace["t"], trace["a_seat"])
            for event in local["bump_events"]:
                if event["window_duration_s"] > 0:
                    event["wk_weighted"] = prepared["post"].interval_metrics(
                        wt, wa, event["window_start_time_s"], event["window_end_time_s"])
        derived = {"comfort": comfort, "command_smoothness": commands, "events": local}
        metrics.update(raw_vdv_m_s1p75=comfort["raw_dense"]["vdv_m_s1p75"],
                       wk_rms_m_s2=comfort["wk_weighted"]["rms_m_s2"],
                       wk_peak_abs_seat_m_s2=comfort["wk_weighted"]["peak_abs_m_s2"],
                       wk_vdv_m_s1p75=comfort["wk_weighted"]["vdv_m_s1p75"], **commands)
    package.check_manifest_unchanged()
    result = {"portable_evaluation_only": True, "policy_id": policy_id, "road_id": road_id,
              "policy": prepared["policy"], "road": prepared["road"],
              "success": success, "error": error, "metrics": metrics, "derived": derived,
              "environment": ecfg, "wall_time_s": time.perf_counter() - started,
              "inference": {"device": "cpu", "threads": 1,
                            "dtype": "full_float64_observation_and_actor",
                            "SAC_action": "action_scale*tanh(mean)+action_bias; no sampling",
                            "torch_version": str(torch.__version__), "numpy_version": str(np.__version__)},
              "manifest_sha256": package.manifest_sha256,
              "verified_package_files": package.checked,
              "entrypoint_sha256": digest(__file__),
              "provenance_scope": "Manifest file integrity and actor/config/source identity checked. This lightweight actor-only entry point does not revalidate full training replay/optimizer/RNG lineage; the original lineage proof is preserved as evidence, not rerun.",
              "interpretation": "Reproduction of an already archived policy/road pair, with all failures retained. This is neither new model selection nor additional independent experimental replication."}
    # Keep the archived row field names directly accessible for reproduction
    # comparisons, in addition to the complete nested numerical/derived record.
    for key in ("travel_time_s", "seat_rms_m_s2", "peak_abs_seat_m_s2", "total_cost",
                "raw_vdv_m_s1p75", "wk_rms_m_s2", "wk_peak_abs_seat_m_s2",
                "wk_vdv_m_s1p75", "applied_command_variation_per_time_m_s3",
                "rms_discrete_command_rate_m_s3"):
        result[key] = metrics.get(key)
    write_json(output / "result.json", result)
    write_json(output / "artifact_manifest.json", {"sha256": {
        name: digest(output / name) for name in ("result.json", "dense.npz", "steps.npz")}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--policy-id", required=True)
    parser.add_argument("--road-id", required=True)
    parser.add_argument("--output")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify selected inputs and construct actor without a rollout")
    args = parser.parse_args()
    package = Package(args.package_root)
    if args.check_only:
        prepare(package, args.policy_id, args.road_id)
        print(json.dumps({"checked": True, "rollout_executed": False,
                          "verified_files": package.checked}, ensure_ascii=False))
        return
    if not args.output:
        parser.error("--output is required unless --check-only is supplied")
    result = evaluate(package, args.policy_id, args.road_id, args.output)
    print(json.dumps({"policy_id": args.policy_id, "road_id": args.road_id,
                      "success": result["success"], "error": result["error"],
                      "metrics": result["metrics"]}, ensure_ascii=False, allow_nan=False))
    if not result["success"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

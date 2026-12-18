"""Recompute Appendix Table B.4 from the archived paired measurements.

Place this script beside Travel_Time_Sensitivity.zip and run
    python recompute_travel_time.py
The script uses only the Python 3 standard library.
"""

import csv
from collections import defaultdict
from io import TextIOWrapper
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


GROUPS = (("WGAN", "SAC"), ("WGAN", "TD3"), ("ISO", "SAC"), ("ISO", "TD3"))
SEEDS = {22, 42, 73, 104, 205}
LAYOUTS = {f"test_{number}" for number in range(130001, 130013)}


def summarize(archive, filename, mode):
    policies = defaultdict(dict)
    with archive.open(filename) as raw, TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != mode:
                continue
            key = (row["condition"], row["method"], int(row["seed"]))
            layout = row["layout"]
            if layout in policies[key]:
                raise ValueError(f"Repeated road for {key}: {layout}")
            time_gap = float(row["nmpc_time_s"]) - float(row["rl_time_s"])
            weighted_gap = float(row["nmpc_wk_rms_m_s2"]) - float(row["rl_wk_rms_m_s2"])
            policies[key][layout] = (time_gap, weighted_gap)
    if set(policies) != {(bg, method, seed) for bg, method in GROUPS for seed in SEEDS}:
        raise ValueError("The expected 20 policies were not all present.")

    counts = {}
    for bg, method in GROUPS:
        matched_means = []
        matched_roads = 0
        for seed in sorted(SEEDS):
            roads = policies[bg, method, seed]
            if set(roads) != LAYOUTS:
                raise ValueError(f"Expected 12 test layouts for {bg}, {method}, seed {seed}.")
            times, weighted = zip(*roads.values())
            matched_roads += sum(abs(t) <= 1 for t in times)
            if abs(mean(times)) <= 1:
                matched_means.append(mean(weighted))
        counts[bg, method] = (len(matched_means), matched_roads, matched_means)
    return counts


def main():
    path = Path(__file__).with_name("Travel_Time_Sensitivity.zip")
    with ZipFile(path) as archive:
        fixed = summarize(archive, "test_paired_roads.csv", "per_seed")
        expanded = summarize(archive, "extended_test_paired_roads.csv", "extended")
    print("Table B.4. The two counts show the fixed and expanded calibrations, respectively.")
    print("Background   Planner   Seeds   Road pairs   Weighted RMS range, expanded (m/s^2)")
    for bg, method in GROUPS:
        seed_fixed, roads_fixed, _ = fixed[bg, method]
        seed_expanded, roads_expanded, signed_means = expanded[bg, method]
        name = "ISO-shaped" if bg == "ISO" else bg
        print(f"{name:<12} {method:<8}  {seed_fixed}/{seed_expanded}     {roads_fixed}/{roads_expanded}"
              f"        {min(signed_means):+.6f}, {max(signed_means):+.6f}")
    for label, groups in [("Fixed", fixed), ("Expanded", expanded)]:
        seeds = sum(row[0] for row in groups.values())
        pairs = sum(row[1] for row in groups.values())
        print(f"{label}: {seeds}/20 policy means and {pairs}/240 road and policy pairs within 1 s.")


if __name__ == "__main__":
    main()

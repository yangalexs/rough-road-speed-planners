"""Verify supplement hashes and reconstruct reported paired comparisons. Standard Python 3."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
from statistics import fmean
import csv
import json
import math

ROOT=Path(__file__).resolve().parent
def rows(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def check(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1.e-11,abs_tol=1.e-12),(a,b)
def main():
    hashes=json.loads((ROOT/"checksums.json").read_text(encoding="utf8"))
    for name,ref in hashes.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==ref,name
    plant={(r["background"],r["layout_id"],r["method"],r["seed"],r["metric"]):r for r in rows("plant_grid/route_metrics.csv")}
    pair=rows("plant_grid/paired_gaps.csv"); assert len(pair)==2000
    reversals=defaultdict(int)
    for r in pair:
        bg,layout,metric=r["background"],r["layout_id"],r["metric"]
        rl=plant[bg,layout,r["method"],r["seed"],metric]
        mpc=plant[bg,layout,"NMPC","0",metric]
        for grid in ("nominal","refined"):
            check(float(rl[grid])-float(mpc[grid]),r[grid+"_gap"])
        reversals[metric]+=float(r["nominal_gap"])*float(r["refined_gap"])<0
    assert [reversals[k] for k in ("raw_rms","wk_rms","raw_peak","wk_peak")]==[0,0,6,3]
    road={(r["condition"],r["layout"],r["method"],r["variant"]):r for r in rows("road_grid/all_route_metrics.csv")}
    for r in rows("road_grid/paired_controller_gaps.csv"):
        left,right=r["comparison"].split("-")
        for grid in ("nominal","refined"):
            l=road[r["condition"],r["layout"],left,grid]
            h=road[r["condition"],r["layout"],right,grid]
            check(float(l[r["metric"]])-float(h[r["metric"]]),r[grid+"_gap"])
    trips=defaultdict(list);wt=defaultdict(list)
    for r in rows("matched_time/primary_seed42_per_road.csv"):
        key=(r["condition"],r["rl"])
        d=float(r["NMPC_time_s"])-float(r["RL_time_s"])
        check(d,r["delta_time_s"]); trips[key].append(d)
        g=float(r["NMPC_wk_rms_m_s2"])-float(r["RL_wk_rms_m_s2"])
        check(g,r["delta_wk_rms_m_s2"]);wt[key].append(g)
    for r in rows("matched_time/calibration_vs_test.csv"):
        key=(r["condition"],r["rl"])
        assert len(trips[key])==12 and abs(fmean(trips[key]))<1
        check(fmean(trips[key]),r["test_mean_delta_time_s"])
        check(fmean(wt[key]),r["test_mean_delta_wk_rms_m_s2"])
        check(fmean(map(abs,wt[key])),r["test_mean_abs_delta_wk_rms_m_s2"])
    print(f"Verified {len(hashes)} files, {len(pair)} plant-gap rows, {len(road)} road-grid route records, and four held-out operating-point matches.")
if __name__=="__main__":main()


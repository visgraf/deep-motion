"""#41, the render test: T0 on R3 as rendered (stage16_T0.json, t0_turn.json) against T0 with the turn's floor diffuse
(floor-diffuse/stage16_T0.json, floor-diffuse/t0_turn.json). Code; reads the two records, changes nothing.

The straight path is the same renders in both: its T0 must be identical (the control: a difference there would mean
the runs differ in something other than the turn's floor).

    .venv/bin/python docs/runs/dm-issue-41/floor_test_compare.py --out docs/runs/dm-issue-41/floor-diffuse/compare.txt
"""
import argparse
import json
import sys
from pathlib import Path

D = Path("docs/runs/dm-issue-41")
A = {"T0": D / "stage16_T0.json", "turn": D / "t0_turn.json", "cause": D / "t0_cause.json"}
B = {"T0": D / "floor-diffuse/stage16_T0.json", "turn": D / "floor-diffuse/t0_turn.json",
     "cause": D / "floor-diffuse/t0_cause.json"}
TERMS = ("0.015", "0.02")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ra, rb = ({k: json.loads(v.read_text()) for k, v in X.items()} for X in (A, B))
    lines, rec = [], {}
    say = lambda m: (print(m, flush=True), lines.append(m))

    # the control: the straight path identical
    sa, sb = ra["T0"]["paths"]["straight"]["calibration"]["T0"], rb["T0"]["paths"]["straight"]["calibration"]["T0"]
    same = sa == sb and ra["T0"]["paths"]["straight"]["report"] == rb["T0"]["paths"]["straight"]["report"]
    rec["control_straight_identical"] = same
    say(f"== the control: the straight path's T0 identical in both runs: {same}")
    rec["sources"] = {"as rendered": ra["T0"]["sources"], "floor diffuse": rb["T0"]["sources"]}

    # the selection rows and the paths
    say("== calibration by term, as rendered -> the turn's floor diffuse (no selection is drawn from the second)")
    rec["by_term"] = {}
    for p in ("straight", "turn"):
        ca = ra["T0"]["paths"][p]["calibration"]["T0"]["by_model_term"]
        cb = rb["T0"]["paths"][p]["calibration"]["T0"]["by_model_term"]
        rec["by_term"][p] = {t: [ca[t], cb[t]] for t in ca}
        say(f"  {p}: " + "; ".join(f"{float(t):.2%} {ca[t]['calibrated']:.3f} -> {cb[t]['calibrated']:.3f} (halved "
                                   f"{ca[t]['halved']:.3f} -> {cb[t]['halved']:.3f})" for t in TERMS))
    pa, pb = ra["T0"]["model_term"]["calibrated_by_term"], rb["T0"]["model_term"]["calibrated_by_term"]
    rec["by_term"]["pooled"] = {t: [pa[t], pb[t]] for t in pa}
    say("  pooled: " + "; ".join(f"{float(t):.2%} {pa[t]:.3f} -> {pb[t]:.3f}" for t in pa))
    for p in ("straight", "turn"):
        Ta, Tb = ra["T0"]["paths"][p]["report"]["T0"], rb["T0"]["paths"][p]["report"]["T0"]
        say(f"  {p}: tracked {Ta['tracked']:,} -> {Tb['tracked']:,}; median error seed -> final "
            f"{Ta['median_rel_err_seed']:.4f} -> {Ta['median_rel_err_final']:.4f}, against "
            f"{Tb['median_rel_err_seed']:.4f} -> {Tb['median_rel_err_final']:.4f}; reach of 64 cm "
            f"{Ta['reach']['64 cm']:.3f} -> {Tb['reach']['64 cm']:.3f}; stopped by q {Ta['stops']['consistency q']:,} -> "
            f"{Tb['stops']['consistency q']:,}")
    sa_, sb_ = ra["cause"]["pooled"], rb["cause"]["pooled"]
    rec["term_for_95%"] = [sa_["term_for_95%"], sb_["term_for_95%"]]
    say(f"  pooled, the term for 95 %: {sa_['term_for_95%']:.4f} -> {sb_['term_for_95%']:.4f} (t0_cause)")

    # the surfaces
    say("== the surfaces, calibrated at 2 % (all tracked; full tracks): as rendered -> floor diffuse")
    rec["surfaces"] = {}
    for k, va in ra["turn"]["surfaces"].items():
        vb = rb["turn"]["surfaces"].get(k)
        if not vb or not va["all"]["features"]:
            continue
        rec["surfaces"][k] = {"all": [va["all"]["calibrated_2%"], vb["all"]["calibrated_2%"]],
                              "full": [va["full"]["calibrated_2%"], vb["full"]["calibrated_2%"]],
                              "features": [va["all"]["features"], vb["all"]["features"]]}
        say(f"  {k}: {va['all']['calibrated_2%']:.3f} -> {vb['all']['calibrated_2%']:.3f} ({va['all']['features']:,} -> "
            f"{vb['all']['features']:,}); full tracks {va['full']['calibrated_2%'] or float('nan'):.3f} -> "
            f"{vb['full']['calibrated_2%'] or float('nan'):.3f}")

    # the turn's floor by reference and by direction
    say("== the turn: the floor and the rest per reference, calibrated at 2 %: as rendered -> floor diffuse")
    rec["turn_by_reference"] = {}
    for k, va in ra["turn"]["floor_by_reference"].items():
        if not k.startswith("turn"):
            continue
        vb = rb["turn"]["floor_by_reference"][k]
        rec["turn_by_reference"][k] = {w: [va[w]["calibrated_2%"], vb[w]["calibrated_2%"]] for w in ("floor", "other")}
        say(f"  {k}: floor {va['floor']['calibrated_2%']:.3f} -> {vb['floor']['calibrated_2%']:.3f} (median |z_noise| "
            f"{va['floor']['median_abs_z_noise']:.2f} -> {vb['floor']['median_abs_z_noise']:.2f}); the rest "
            f"{va['other']['calibrated_2%']:.3f} -> {vb['other']['calibrated_2%']:.3f}")
    say("== the turn's floor by the ray's world azimuth (0 = +X, the window wall): as rendered -> floor diffuse")
    rec["turn_floor_by_azimuth"] = {}
    for k, va in ra["turn"]["floor_by_world_azimuth"].items():
        if not k.startswith("turn") or not va["features"]:
            continue
        vb = rb["turn"]["floor_by_world_azimuth"][k]
        rec["turn_floor_by_azimuth"][k] = [va["calibrated_2%"], vb["calibrated_2%"]]
        say(f"  {k}: {va['calibrated_2%']:.3f} -> {vb['calibrated_2%']:.3f} ({va['features']:,} -> {vb['features']:,})")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1))
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()

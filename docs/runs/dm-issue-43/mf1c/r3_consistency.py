"""#43, P-D26's R3 consistency check (Code): MF1c's rows in stage16_all_C.json must reproduce, in cells and share right
at 0.5 m, the composition tested on R3: own_support_r3.json's "zone 6 px + S" (T1 and track-confirmed) and the 6 px
set's T1 (own_support_r3.json and MF3a's edge_zone_cost_r3.json). A mismatch means the built rule is not the tested one.
Control: MF1c's T1 row compared against the 6 px set's reference values must not match.

    .venv/bin/python docs/runs/dm-issue-43/mf1c/r3_consistency.py --out docs/runs/dm-issue-43/mf1c/r3_consistency.txt
"""
import argparse
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parents[1]
TOL = 1e-12


def at05(rec, path, label):
    m = rec["paths"][path]["models"][label]["spans"]["0.5"]
    return m["model"]["cells"], m["model"]["right"], m["gate"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=str(D / "stage16_all_C.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    st = json.loads(Path(a.record).read_text())
    osr = json.loads((D / "own_support_r3.json").read_text())
    ezc = json.loads((D / "edge_zone_cost_r3.json").read_text())
    lines, ok_all, ctl_all = [], True, True
    same = lambda x, y: x[0] == y[0] and x[1] is not None and y[1] is not None and abs(x[1] - y[1]) < TOL
    for path in ("straight", "turn"):
        o = osr["paths"][path]["sets"]
        e = ezc["paths"][path]["variants"]["zone 6 px"]["models"]
        pairs = [
            ("T1 (MF1c)", at05(st, path, "T1"), "own_support_r3 T1, zone 6 px + S",
             (o["T1, zone 6 px + S"]["cells"], o["T1, zone 6 px + S"]["right"])),
            ("track-confirmed (MF1c)", at05(st, path, "track-confirmed"), "own_support_r3 track-confirmed, zone 6 px + S",
             (o["track-confirmed, zone 6 px + S"]["cells"], o["track-confirmed, zone 6 px + S"]["right"])),
            ("T1, zone 6 px (no support test)", at05(st, path, "T1, zone 6 px (no support test)"),
             "own_support_r3 T1, zone 6 px", (o["T1, zone 6 px"]["cells"], o["T1, zone 6 px"]["right"])),
            ("T1, zone 6 px (no support test)", at05(st, path, "T1, zone 6 px (no support test)"),
             "edge_zone_cost_r3 zone 6 px, T1", (e["T1"]["cells"], e["T1"]["right"])),
        ]
        for mine_name, mine, ref_name, ref in pairs:
            ok = same(mine, ref)
            ok_all &= ok
            lines.append(f"{'PASS' if ok else 'FAIL'} {path}: {mine_name} {mine[0]:,} / {mine[1]!r} ({mine[2]}) against "
                         f"{ref_name} {ref[0]:,} / {ref[1]!r}")
        ctl_ref = (o["T1, zone 6 px"]["cells"], o["T1, zone 6 px"]["right"])
        ctl = not same(at05(st, path, "T1"), ctl_ref)
        ctl_all &= ctl
        lines.append(f"   control ({path}): MF1c's T1 against the 6 px set's {ctl_ref[0]:,} / {ctl_ref[1]!r}: "
                     f"{'differs, as it must' if ctl else 'MATCHES'}")
    lines.append(f"== R3 consistency: {'PASS' if ok_all else 'FAIL'}; control {'fails, as it must' if ctl_all else 'DOES NOT FAIL'}"
                 f" (record {Path(a.record).name}, computed at "
                 f"{st.get('computed_by', {}).get('deep-motion', {}).get('commit', '?')[:7]})")
    print("\n".join(lines))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
    return 0 if ok_all and ctl_all else 1


if __name__ == "__main__":
    sys.exit(main())

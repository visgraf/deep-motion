"""#38, Code: the figures of D1's failure on the Classroom (display only; reads the truth; no setting changed).

1. d1_misses.png: reference 100 of each path, every detected feature on the reference. Calibrated features are grey;
   the misses are coloured by their class, in this order: within 7 px of a lamp (luminance >= 2 of the run's p99 scale),
   within 4 px of a depth edge (deep/mflow.py's ratio test on the true range), other. The dashed curves are psi = 15 and
   165 deg (the heading cones). d1_cause.txt holds the numbers at this reference.
2. d1_calibration.png: from d1_rings.json (all twelve references), the calibrated share by the distance to the nearest
   depth edge, and by sector beyond 4 px of any depth edge; D1's bar at 90 %.

    .venv/bin/python docs/runs/dm-issue-38/d1_figures.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
from deep import e2e, mflow as mf  # noqa: E402
from d1_rings import PATHS, RINGS, edge_within  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# the reference palette's first three categorical slots (light), validated all-pairs (dataviz validate_palette.js)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, TEXT, TEXT2, GRID = "#8a8a8a", "#191919", "#666666", "#e5e5e5"
REF = 100


def _hex(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def misses_figure(out_png):
    s = mf.SETTINGS
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.titlelocation": "left", "text.color": TEXT,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 5.6), constrained_layout=True)
    for ax, (name, (r128, r1024)) in zip(axes, PATHS.items()):
        l128, truth, _, _ = e2e.render_path(r128, refs=[REF])
        l1024, _, _, _ = e2e.render_path(r1024, refs=[REF])
        c = np.asarray(l1024[REF][1], float)
        nz = mf.noise_model(np.asarray(l1024[REF][3], float), np.asarray(l128[REF][3], float), s)
        o = mf.detect(l1024, REF, nz, s)
        rng, _ = mf._truth_arrays(truth, REF, c)
        e4 = edge_within(rng, 4)
        det = o["detected"] & np.isfinite(rng)
        with np.errstate(invalid="ignore"):
            cal = np.abs(o["rho"] - 1.0 / rng) <= s["cov_z"] * o["sigma"]
        Iref = np.nan_to_num(np.asarray(l1024[REF][3], float))
        lamp_px = Iref >= 2.0
        near = np.zeros_like(lamp_px)
        for dr in range(-7, 8):
            for dc in range(-7, 8):
                near |= mf._shift(lamp_px, dr, dc)
        miss = det & ~cal
        cls = {"lamp": miss & near, "edge": miss & e4 & ~near, "other": miss & ~e4 & ~near}
        # the reference, lightened, as the surface; the features painted per pixel
        g = mf.mt._gauss(Iref, s["blur_px"])
        g = np.clip(g / np.nanpercentile(g, 99.5), 0, 1) ** 0.6
        rgb = np.repeat((0.80 + 0.18 * g)[..., None], 3, -1)            # the scene, faint
        rgb[det & cal] = _hex(GREY)
        for k, col in (("other", AQUA), ("edge", BLUE), ("lamp", ORANGE)):
            rgb[cls[k]] = _hex(col)
        H, W = Iref.shape
        band = slice(int(H * (90 - s["lat_max_deg"]) / 180), int(H * (90 + s["lat_max_deg"]) / 180))
        ext = (-180, 180, -s["lat_max_deg"], s["lat_max_deg"])
        ax.imshow(rgb[band], extent=ext, aspect="auto", interpolation="nearest")
        lon = (np.arange(W) + 0.5) / W * 360 - 180
        lat = 90 - (np.arange(H) + 0.5) / H * 180
        cs = ax.contour(lon, lat[band], o["psi"][band], levels=[15, 165], colors=TEXT, linewidths=0.9,
                        linestyles="dashed")
        ax.clabel(cs, fmt={15: "ψ 15°", 165: "ψ 165°"}, fontsize=6.5, colors=TEXT, manual=[(0, -14), (-170, -14)])
        n, nm = int(det.sum()), int(miss.sum())
        sh = lambda k: f"{int(cls[k].sum()):,} ({cls[k].sum() / nm:.0%})"
        ax.set_title(f"{name} path, reference {REF}: {n:,} features, {(det & cal).sum() / n:.1%} calibrated\n"
                     f"misses {nm:,}: depth edge {sh('edge')} · lamp {sh('lamp')} · other {sh('other')}")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["behind", "left", "ahead", "right", "behind"])
        ax.set_yticks([-60, 0, 60])
        ax.set_ylabel("elevation (°)")
        for sp in ax.spines.values():
            sp.set_color(GRID)
    handles = [Patch(color=GREY, label="calibrated"), Patch(color=BLUE, label="miss within 4 px of a depth edge"),
               Patch(color=ORANGE, label="miss within 7 px of a lamp"), Patch(color=AQUA, label="other miss"),
               plt.Line2D([], [], color=TEXT, lw=0.9, ls="dashed", label="ψ = 15° and 165°: the heading cones")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=6.8, frameon=False, handlelength=1.4)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def calibration_figure(out_png):
    rec = json.loads((HERE / "d1_rings.json").read_text())["paths"]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.titlelocation": "left", "text.color": TEXT,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True, constrained_layout=True)
    series = (("straight", BLUE), ("turn", ORANGE))
    # (a) by the nearest depth edge
    x = np.arange(len(RINGS))
    for name, col in series:
        t = rec[name]["table"]
        y = [100 * t[r]["all"]["calibrated"] for r in RINGS]
        a.plot(x, y, color=col, lw=2, marker="o", ms=5.5, mec="white", mew=1.0, zorder=3)
        hi = name == max(("straight", "turn"), key=lambda n: rec[n]["table"][RINGS[-1]]["all"]["calibrated"])
        a.annotate(name, (x[-1], y[-1]), xytext=(6, 5 if hi else -5), textcoords="offset points", va="center",
                   color=TEXT, fontsize=7.5)
        a.annotate(f"{y[0]:.0f} %", (x[0], y[0]), xytext=(-6, 0), textcoords="offset points", va="center",
                   ha="right", color=TEXT, fontsize=7)
    tot = {n: rec[n]["table"]["all"]["all"]["detected"] for n, _ in series}
    labs = ["within 2 px", "3–4 px", "5–7 px", "beyond 7 px"]
    a.set_xticks(x)
    a.set_xticklabels([f"{l}\n{rec['straight']['table'][r]['all']['detected'] / tot['straight']:.0%} / "
                       f"{rec['turn']['table'][r]['all']['detected'] / tot['turn']:.0%}" for l, r in zip(labs, RINGS)])
    a.set_xlim(-0.6, len(RINGS) - 0.25)
    a.set_xlabel("nearest depth edge (share of the features: straight / turn)", color=TEXT2)
    a.set_title("Calibrated share by the distance to the nearest depth edge")
    # (b) beyond 4 px, by sector
    secs = list(rec["straight"]["table"]["all"].keys())
    secs = [k for k in secs if k != "all"]
    xs = np.arange(len(secs))
    for name, col in series:
        t = rec[name]["table"]["beyond 4 px of any depth edge"]
        y = [100 * t[k]["calibrated"] for k in secs]
        b.plot(xs, y, color=col, lw=2, marker="o", ms=5.5, mec="white", mew=1.0, zorder=3)
        other = rec["turn" if name == "straight" else "straight"]["table"]["beyond 4 px of any depth edge"]
        for i in (0, len(secs) - 1):
            up = t[secs[i]]["calibrated"] >= other[secs[i]]["calibrated"]
            b.annotate(f"{y[i]:.0f} % ({t[secs[i]]['detected']:,})", (xs[i], y[i]),
                       xytext=(0, 7 if up else -11), textcoords="offset points", ha="center",
                       color=TEXT, fontsize=6.5)
        b.annotate(name, (xs[2], y[2]), xytext=(0, 7 if name == "straight" else -11), textcoords="offset points",
                   ha="center", color=TEXT, fontsize=7.5)
    b.set_xticks(xs)
    b.set_xticklabels([f"{k}°" for k in secs])
    b.set_xlim(-0.5, len(secs) - 0.5)
    b.set_xlabel("sector of ψ, the angle from the heading", color=TEXT2)
    b.set_title("Beyond 4 px of any depth edge, by sector")
    for ax in (a, b):
        ax.axhline(90, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_ylim(50, 100)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(length=0)
    a.annotate("D1's bar, 90 %", (-0.55, 90), xytext=(0, 3), textcoords="offset points", color=TEXT2, fontsize=6.5)
    a.set_ylabel("calibrated (%): truth within ρ̂ ± 1.96σ̂")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    calibration_figure(HERE / "d1_calibration.png")
    misses_figure(HERE / "d1_misses.png")
    print("wrote", HERE / "d1_calibration.png", HERE / "d1_misses.png")

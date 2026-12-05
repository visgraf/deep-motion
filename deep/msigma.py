"""P-D19 (#41): sigma^'s model term for MF2's tracker, refitted from the tracker's own record.

T0 on R3 (#41) found sigma^'s noise part honest (Code, 6e68b6f) but its model term the wrong shape: one constant
relative term t rho over-covers the precise core and under-covers the rest, and the error common to two renders grows
like sigma_n^0.56 over the deciles of precision. The candidates, from Chat's note on #41 (2026-12-01) and the handoff
of 2026-12-04:

    M0  (the reference)  sigma^2 = sigma_gls^2 + (t rho)^2                            TRACK's shape, t refitted
    M1  a pixel error    each rung's variance + (m_px / J_k)^2 in the GLS,  then + (a rho)^2 (a floor common to the rungs)
    M2  noise-following  sigma^2 = sigma_gls^2 + c sigma_gls rho + (a rho)^2
    +Q  (with any)       each rung's noise variance times max(1, q_k^2), q_k its fit's own residual ratio

J_k is the rung's px per unit rho at the window's centre (the tracker's "J"); q_k its consistency (the tracker's "q").
The GLS is re-solved per feature from the tracker's record (z0, v0, zk, Ck: the seed, each accepted rung's own
measurement and the rungs' noise covariance, the template's share off the diagonal), so the reweighting of M1 and Q
moves rho^ as it would in the GLS. Inside the tracker the next rung's scale and J would also follow the reweighted
rho^; the refit keeps each rung's measurement as tracked (a second-order difference, measured where it matters).

The parameters are fitted by maximum likelihood (a Gaussian error, -log L = sum ln sigma^2 + e^2 / sigma^2) on T0's
errors e = rho^ - rho_true, then judged as #41 asks: calibration at 1.96 sigma^ (about 95 %), the sigma^-halved
control (near a Gaussian's 67 %, so it fails P-D16's < 80 % with margin), and flat across the deciles of sigma_n / rho
and across the tracks' last rungs. Nothing here is a gate: P-D19 is a proposal, and the fresh path judges later."""
from __future__ import annotations

import numpy as np

Z95, Z_HALF = 1.96, 0.98
CANDIDATES = {                      # name: (kind, q_scale)
    "M0": ("rel", False), "M0+Q": ("rel", True),
    "M1": ("px", False), "M1+Q": ("px", True),
    "M2": ("noise", False), "M2+Q": ("noise", True),
}
PARAMS = {"rel": ("t",), "px": ("m_px", "a"), "noise": ("c", "a")}
RANGES = {"t": (0.0, 0.06), "m_px": (0.0, 1.0), "a": (0.0, 0.03), "c": (0.0, 0.08)}   # the fit's search ranges


# ======================================================================================================== the GLS
def gls(tr, extra=None, scale=None, offdiag=True):
    """Each feature's GLS over its seed and accepted rungs, from the tracker's record. extra (n, nr): a variance added
    to each rung's diagonal; scale (n, nr): each rung's diagonal (its noise variance) multiplied first. offdiag False:
    the template's share between rungs dropped (a control). Features with no accepted rung keep the seed.
    Returns rho (n,), var (n,): the estimate and its GLS variance."""
    z0, v0, zk, Ck, nacc = (np.asarray(tr[k]) for k in ("z0", "v0", "zk", "Ck", "rungs"))
    n, nr = zk.shape
    rho, var = z0.astype(float).copy(), v0.astype(float).copy()
    for k in range(1, nr + 1):
        m = np.flatnonzero(nacc == k)
        if not len(m):
            continue
        C = np.zeros((len(m), k + 1, k + 1))
        C[:, 0, 0] = v0[m]
        Cr = Ck[m][:, :k, :k].copy()
        if not offdiag:
            Cr = Cr * np.eye(k)[None]
        d = np.arange(k)
        if scale is not None:
            Cr[:, d, d] *= np.asarray(scale)[m][:, :k]
        if extra is not None:
            Cr[:, d, d] += np.asarray(extra)[m][:, :k]
        C[:, 1:, 1:] = Cr
        z = np.concatenate([z0[m][:, None], zk[m][:, :k]], 1)
        ok = np.all(np.isfinite(C.reshape(len(m), -1)), 1) & np.all(np.isfinite(z), 1)
        if not ok.any():
            continue
        Ci1 = _solve_ones(C[ok])
        good = np.all(np.isfinite(Ci1), 1)
        den = Ci1[good].sum(1)
        idx = m[ok][good]
        rho[idx] = np.einsum("ni,ni->n", z[ok][good], Ci1[good]) / den
        var[idx] = 1.0 / den
    return rho, var


def _solve_ones(C):
    """C^-1 1 for a batch of covariances; a singular one gives NaN (as the tracker skips it) instead of failing all."""
    one = np.ones(C.shape[:2] + (1,))
    try:
        return np.linalg.solve(C, one)[..., 0]
    except np.linalg.LinAlgError:
        out = np.full(C.shape[:2], np.nan)
        for i in range(len(C)):
            try:
                out[i] = np.linalg.solve(C[i], one[i])[:, 0]
            except np.linalg.LinAlgError:
                pass
        return out


def _chol(C):
    """Cholesky factors of a batch; a matrix that is not positive definite is clipped to its non-negative part."""
    try:
        return np.linalg.cholesky(C)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(C)
        return V * np.sqrt(np.clip(w, 0.0, None))[:, None, :]


def q_scale(tr):
    """Each accepted rung's max(1, q^2) (NaN beyond the accepted rungs: unused)."""
    return np.maximum(1.0, np.asarray(tr["q"], float) ** 2)


def apply(tr, cand, params, gls_cache=None):
    """Candidate `cand` (a name in CANDIDATES) with `params`: (rho^, sigma^, sigma_gls) per feature."""
    kind, qs = CANDIDATES[cand]
    sc = q_scale(tr) if qs else None
    if kind == "px":
        m_px, a = params
        J = np.asarray(tr["J"], float)
        extra = (m_px / np.maximum(J, 1e-9)) ** 2
        rho, var = gls(tr, extra=extra, scale=sc)
    else:
        key = ("gls", qs)
        if gls_cache is not None and key in gls_cache:
            rho, var = gls_cache[key]
        else:
            rho, var = gls(tr, scale=sc)
            if gls_cache is not None:
                gls_cache[key] = (rho, var)
    sn = np.sqrt(var)
    if kind == "rel":
        (t,) = params
        sig2 = var + (t * rho) ** 2
    elif kind == "px":
        sig2 = var + (a * rho) ** 2
    else:
        c, a = params
        sig2 = var + c * sn * np.abs(rho) + (a * rho) ** 2
    return rho, np.sqrt(sig2), sn


# ======================================================================================================== the fit
def nll(e, sig):
    """Mean negative log-likelihood of errors e under N(0, sig^2), constants dropped."""
    return float(np.mean(np.log(sig ** 2) + (e / sig) ** 2))


def _zoom_1d(f, lo, hi, n=21, rounds=5):
    """Minimise f on [lo, hi] by a grid, zoomed about the best point `rounds` times."""
    best = None
    for _ in range(rounds):
        xs = np.linspace(lo, hi, n)
        vals = np.array([f(x) for x in xs])
        i = int(np.nanargmin(vals))
        best = (xs[i], vals[i])
        step = xs[1] - xs[0]
        lo, hi = max(xs[0], xs[i] - 2 * step), min(xs[-1], xs[i] + 2 * step)
    return best


def _zoom_2d(f, r1, r2, n=17, rounds=5):
    best = None
    for _ in range(rounds):
        x1, x2 = np.linspace(*r1, n), np.linspace(*r2, n)
        vals = np.array([[f(a, b) for b in x2] for a in x1])
        i, k = np.unravel_index(int(np.nanargmin(vals)), vals.shape)
        best = ((x1[i], x2[k]), vals[i, k])
        s1, s2 = x1[1] - x1[0], x2[1] - x2[0]
        r1 = (max(x1[0], x1[i] - 2 * s1), min(x1[-1], x1[i] + 2 * s1))
        r2 = (max(x2[0], x2[k] - 2 * s2), min(x2[-1], x2[k] + 2 * s2))
    return best


def fit(tr, rt, keep, cand, ranges=RANGES, gls_cache=None):
    """Maximum likelihood of candidate `cand`'s parameters on T0's errors (features in `keep`). Returns
    {"params": {...}, "nll": float}. M1 re-solves the GLS for each m_px; its floor a is fitted for each."""
    kind, qs = CANDIDATES[cand]
    names = PARAMS[kind]
    rt = np.asarray(rt, float)
    if kind == "px":
        sc = q_scale(tr) if qs else None
        J = np.asarray(tr["J"], float)
        inner = {}

        def f_m(m_px):
            rho, var = gls(tr, extra=(m_px / np.maximum(J, 1e-9)) ** 2, scale=sc)
            e, v, r = (rho - rt)[keep], var[keep], rho[keep]
            best = _zoom_1d(lambda a: nll(e, np.sqrt(v + (a * r) ** 2)), *ranges["a"])
            inner[m_px] = best[0]
            return best[1]

        m_best, val = _zoom_1d(f_m, *ranges["m_px"], n=13, rounds=4)
        p = (m_best, inner[m_best])
    else:
        key = ("gls", qs)
        if gls_cache is not None and key in gls_cache:
            rho, var = gls_cache[key]
        else:
            rho, var = gls(tr, scale=q_scale(tr) if qs else None)
            if gls_cache is not None:
                gls_cache[key] = (rho, var)
        e, v, r = (rho - rt)[keep], var[keep], np.abs(rho[keep])
        if kind == "rel":
            p0, val = _zoom_1d(lambda t: nll(e, np.sqrt(v + (t * r) ** 2)), *ranges["t"])
            p = (p0,)
        else:
            sn = np.sqrt(v)
            p, val = _zoom_2d(lambda c, a: nll(e, np.sqrt(v + c * sn * r + (a * r) ** 2)), ranges["c"], ranges["a"])
    return {"params": {k: float(x) for k, x in zip(names, p)}, "nll": float(val), "n": int(np.sum(keep))}


# ======================================================================================================== the report
def deciles(x, keep, n=10):
    """Decile edges of x over `keep` (n + 1 edges, the last one inclusive)."""
    return np.quantile(np.asarray(x)[keep], np.linspace(0, 1, n + 1))


def calibration(e, sig, keep, noise_rel, last_rung, edges, min_n=100):
    """Calibration at 1.96 sigma^, the sigma^-halved control, and both by decile of noise_rel (sigma_n / rho of the
    tracker as run, so that the bins are the same for every candidate) and by the track's last rung (1-5)."""
    z = np.abs(np.asarray(e)) / np.asarray(sig)
    cal, half = z <= Z95, z <= Z_HALF
    k = np.asarray(keep, bool)
    out = {"n": int(k.sum()), "calibrated": float(cal[k].mean()), "halved": float(half[k].mean()),
           "rms_z": float(np.sqrt(np.mean(z[k] ** 2))), "median_z": float(np.median(z[k])),
           "by_decile": [], "by_rung": {}}
    nb = len(edges) - 1
    b = np.clip(np.searchsorted(edges, noise_rel, side="right") - 1, 0, nb - 1)
    for i in range(nb):
        m = k & (b == i)
        out["by_decile"].append({"range": [float(edges[i]), float(edges[i + 1])], "n": int(m.sum()),
                                 "calibrated": float(cal[m].mean()) if m.any() else None,
                                 "halved": float(half[m].mean()) if m.any() else None})
    for r in range(1, 6):
        m = k & (np.asarray(last_rung) == r)
        out["by_rung"][r] = {"n": int(m.sum()), "calibrated": float(cal[m].mean()) if m.any() else None,
                             "halved": float(half[m].mean()) if m.any() else None}
    dv = [d["calibrated"] for d in out["by_decile"] if d["n"] >= min_n]
    rv = [v["calibrated"] for v in out["by_rung"].values() if v["n"] >= min_n]
    out["spread_deciles"] = float(max(dv) - min(dv)) if dv else None
    out["spread_rungs"] = float(max(rv) - min(rv)) if rv else None
    return out


def evaluate(tr, rt, keep, cands=tuple(CANDIDATES), frozen=None, extra_rows=None, log=print):
    """Fit each candidate on (tr, rt, keep) by maximum likelihood, or apply the `frozen` parameters ({cand: params}),
    and report its calibration. extra_rows: {label: (kind, params, q)} reported beside them (e.g. TRACK's 1.5 %).
    Returns {"rows": {label: {...}}, "edges": [...]}."""
    rt = np.asarray(rt, float)
    keep = np.asarray(keep, bool) & np.isfinite(rt)
    rho0, var0 = gls(tr)
    noise_rel = np.sqrt(var0) / np.abs(rho0)
    edges = deciles(noise_rel, keep)
    last = np.asarray(tr["rungs"])
    cache = {}
    rows = {}
    todo = [(c, None) for c in cands]
    for label, (cand, params) in (extra_rows or {}).items():
        todo.append((label, (cand, params)))
    for label, spec in todo:
        if spec is None:
            cand = label
            if frozen is not None and cand in frozen:
                p = frozen[cand]
                p = p if isinstance(p, dict) else dict(zip(PARAMS[CANDIDATES[cand][0]], p))
                f = {"params": dict(p), "nll": None, "frozen": True}
            else:
                f = fit(tr, rt, keep, cand, gls_cache=cache)
            params = tuple(f["params"][k] for k in PARAMS[CANDIDATES[cand][0]])
        else:
            cand, params = spec
            f = {"params": dict(zip(PARAMS[CANDIDATES[cand][0]], params)), "nll": None, "fixed": True}
        rho, sig, sn = apply(tr, cand, params, gls_cache=cache)
        e = rho - rt
        c = calibration(e, sig, keep & np.isfinite(rho) & np.isfinite(sig), noise_rel, last, edges)
        if f.get("nll") is None:
            f["nll"] = nll(e[keep], sig[keep])
        med = float(np.median((sig / np.abs(rho))[keep]))
        rows[label] = {"candidate": cand, **f, "calibration": c, "median_sigma_rel": med,
                       "median_abs_rel_err": float(np.median(np.abs(e / rt)[keep]))}
        log(f"  {label:>14}: {fmt_params(f['params'])}; -logL {f['nll']:.4f}; calibrated {c['calibrated']:.3f}, halved "
            f"{c['halved']:.3f}, rms z {c['rms_z']:.2f}; spread over deciles {_f(c['spread_deciles'])}, over rungs "
            f"{_f(c['spread_rungs'])}; median sigma/rho {med:.4f}, median |e|/rho {rows[label]['median_abs_rel_err']:.4f}")
    return {"rows": rows, "edges": [float(x) for x in edges], "n": int(keep.sum())}


def _f(x, d=3):
    return "-" if x is None else f"{x:.{d}f}"


def fmt_params(p):
    return ", ".join(f"{k} {v:.4f}" if k != "m_px" else f"{k} {v:.3f}" for k, v in p.items())


def table(res, log=print):
    """By decile and by last rung, each candidate's calibration / halved (one line per candidate)."""
    for label, r in res["rows"].items():
        c = r["calibration"]
        dec = " ".join(f"{d['calibrated']:.2f}/{d['halved']:.2f}" if d["n"] else "  -  " for d in c["by_decile"])
        rg = " ".join(f"{v['calibrated']:.2f}/{v['halved']:.2f}({v['n']})" if v["n"] else "-" for v in c["by_rung"].values())
        log(f"  {label:>14} deciles: {dec}")
        log(f"  {'':>14} rungs 1-5: {rg}")


# ======================================================================================================== unit tests
def simulate(tr, cand, params, rng):
    """A record whose measurements are drawn from candidate `cand`'s own model, on the tracker's record (W2: the fit
    recovers what it was given). The truth is the record's rho^. The seed and the accepted rungs get the noise
    covariance (v0, Ck; Q's scaling and M1's pixel term on the rungs' diagonal); then one error common to the seed and
    every rung, of variance (a rho)^2 (M1, M2) or (t rho)^2 (M0), plus M2's c sigma_gls rho: an error the GLS cannot
    average away, as a model term is. Returns (the simulated record, the truth)."""
    kind, qs = CANDIDATES[cand]
    v0, Ck, nacc = (np.asarray(tr[k]) for k in ("v0", "Ck", "rungs"))
    n, nr = np.asarray(tr["zk"]).shape
    truth = np.asarray(tr["rho"], float).copy()
    sc = q_scale(tr) if qs else np.ones((n, nr))
    extra = (params[0] / np.maximum(np.asarray(tr["J"], float), 1e-9)) ** 2 if kind == "px" else np.zeros((n, nr))
    sim = {k: np.array(tr[k], float, copy=True) for k in ("z0", "v0", "zk", "Ck", "J", "q")}
    sim["rungs"] = nacc
    sim["z0"] = truth + rng.normal(size=n) * np.sqrt(v0)
    sim["zk"][:] = np.nan
    for k in range(1, nr + 1):
        m = np.flatnonzero(nacc == k)
        if not len(m):
            continue
        Cr = Ck[m][:, :k, :k].copy()
        d = np.arange(k)
        Cr[:, d, d] = Cr[:, d, d] * sc[m][:, :k] + extra[m][:, :k]
        L = _chol(Cr)
        sim["zk"][m, :k] = truth[m][:, None] + np.einsum("nij,nj->ni", L, rng.normal(size=(len(m), k)))
    _, var = gls(sim, extra=extra if kind == "px" else None, scale=sc if qs else None)
    if kind == "rel":
        add = (params[0] * truth) ** 2
    elif kind == "px":
        add = (params[1] * truth) ** 2
    else:
        add = params[0] * np.sqrt(var) * np.abs(truth) + (params[1] * truth) ** 2
    common = rng.normal(size=n) * np.sqrt(add)
    sim["z0"] = sim["z0"] + common
    sim["zk"] = sim["zk"] + common[:, None]
    return sim, truth

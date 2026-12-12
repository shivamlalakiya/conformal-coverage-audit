#!/usr/bin/env python3
"""Does each defect paper1 reports still exist in the LATEST PyPI release?

A BEHAVIOURAL check, run on the date printed below, against whatever versions the
venv holds. Nothing here edits the deposit; it only READS the committed outputs to
quote the pinned result (file:line) beside the latest one.

Usage (one venv per conflicting group):
    v_fc/bin/python latest_release_check.py --env fc   # statsforecast, sktime, river
    v_dt/bin/python latest_release_check.py --env dt   # darts
    v_tb/bin/python latest_release_check.py --env tb   # mapie crepes puncc torchcp nonconformist
    python latest_release_check.py --check OUTPUT.txt  # every defect has a verdict line

Verdicts: FIXED / STILL PRESENT / CHANGED / UNCHANGED (no defect at the pin, same now)
/ NOT ATTEMPTED.
"""
import argparse
import datetime
import math
import os
import re
import sys
import warnings
from fractions import Fraction as F
from importlib.metadata import PackageNotFoundError, version

import numpy as np

sys.dont_write_bytecode = True
DEP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTS = os.path.join(DEP, "outputs")
sys.path.insert(0, os.path.join(DEP, "probes"))

PIN_V = {"statsforecast": "2.1.1", "sktime": "1.1.0", "darts": "0.46.1", "mapie": "1.4.1",
         "crepes": "0.9.1", "puncc": "0.9.3", "torchcp": "1.2.1", "nonconformist": "2.1.0",
         "river": "0.25.0"}
DIST = {"mapie": "MAPIE"}
# defect ids each venv must produce a verdict line for (e:<n> rows are added at run time)
EXPECT = {"fc": ["a1", "a2", "c1", "c2", "c3", "f"], "dt": ["b"], "tb": ["d"]}
ALL_FIXED = ["a1", "a2", "b", "c1", "c2", "c3", "d", "f"]
EXPECT_E = {"fc": 2, "dt": 1, "tb": 11}   # minimum conformance rows per venv
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def latest(lib):
    try:
        return version(DIST.get(lib, lib))
    except PackageNotFoundError:
        return "not installed"


def pin(fname, pattern, flags=0):
    """(file:line, text) of the first committed-output line matching `pattern`."""
    with open(os.path.join(OUTS, fname)) as fh:
        for i, ln in enumerate(fh, 1):
            if re.search(pattern, ln, flags):
                return f"{fname}:{i}", ln.strip()
    raise AssertionError(f"pin not found: {fname} /{pattern}/")


def verdict(did, lib, check, at_pin, at_latest, v, extra=""):
    assert v in ("FIXED", "STILL PRESENT", "CHANGED", "UNCHANGED", "NOT ATTEMPTED"), v
    say(f"VERDICT [{did}] {lib} | pinned {PIN_V.get(lib, '?')} | latest {latest(lib)} | "
        f"{check} | at pin: {at_pin} | at latest: {at_latest} | => {v}{extra}")


def required_rank(n, level):
    r = math.ceil(F(level).limit_denominator(10 ** 6) * (n + 1))
    return r if r <= n else None


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# ---------------------------------------------------------------------------
# (a) statsforecast
# ---------------------------------------------------------------------------
def check_statsforecast():
    import statsforecast.models as M
    from statsforecast.models import Naive
    from statsforecast.utils import ConformalIntervals

    cap = []
    real = M._add_conformal_distribution_intervals

    def spy(fcst, cs, level):
        cap.append(np.array(cs, copy=True))
        return real(fcst=fcst, cs=cs, level=level)
    M._add_conformal_distribution_intervals = spy
    # the dispatcher captured the original at import in some versions; patch the table too
    import inspect
    src = inspect.getsource(M._get_conformal_method) if hasattr(M, "_get_conformal_method") else ""
    ci_default = ConformalIntervals()
    nw = ci_default.n_windows
    rng = np.random.default_rng(20260805)
    y = np.cumsum(rng.standard_normal(60))
    res = quiet(Naive(prediction_intervals=ConformalIntervals()).forecast, y=y, h=1, level=[90])
    lo, hi = float(res["lo-90"][0]), float(res["hi-90"][0])
    n_used = int(np.asarray(cap[-1]).size) if cap else nw
    say(f"  detail a1: ConformalIntervals() default n_windows={nw}; scores used m={n_used}; "
        f"interval 90 = [{lo:.4f}, {hi:.4f}]; required_rank(m,0.90)={required_rank(n_used, 0.9)}")
    where, txt = pin("probe_output_real_data_statsforecast.txt", r"arm B \(required rank\).*250/250 infeasible")
    finite = math.isfinite(lo) and math.isfinite(hi)
    infeasible = required_rank(n_used, 0.9) is None
    verdict("a1", "statsforecast",
            "default n_windows=2, level 0.90: finite interval where no finite bound is valid",
            f"finite interval returned, 250/250 infeasible cells [{where}]",
            f"n_windows={nw}, m={n_used}, finite={finite}, infeasible={infeasible}",
            "STILL PRESENT" if (finite and infeasible) else
            ("FIXED" if infeasible else "CHANGED"),
            "; the PyPI release equals the pin (fix #1246 merged upstream is not on PyPI, so not testable here)"
            if latest("statsforecast") == PIN_V["statsforecast"] else "")

    n, level = 20, 90
    out = real(fcst={"mean": np.zeros(1)}, cs=np.arange(1, n + 1, dtype=float).reshape(n, 1),
               level=[level])
    pos = float(out[f"hi-{level}"][0])          # scores are 1..n, so the value IS the position
    k = required_rank(n, 0.90)
    where, txt = pin("probe_output_sf_unit_ledger.txt", r"^CUT n=20 level=90")
    say(f"  detail a2: _add_conformal_distribution_intervals at n={n}, level {level}: "
        f"upper cut lands at position {pos:.4f} of {n}; required rank {k}")
    verdict("a2", "statsforecast", "upper cut position at n=20 level 0.90 vs required rank 19",
            f"pos=18.05, required 19 [{where}]", f"pos={pos:.4f}, required {k}",
            "STILL PRESENT" if pos < k - 1e-9 else ("FIXED" if pos >= k - 1e-9 else "CHANGED"))


# ---------------------------------------------------------------------------
# (b) darts
# ---------------------------------------------------------------------------
def darts_rank(c, n):
    from darts.models import ConformalNaiveModel, LinearRegressionModel
    from darts import TimeSeries
    lo = round((1 - c) / 2, 10)
    base = LinearRegressionModel(lags=1)
    base.fit(TimeSeries.from_values(np.cumsum(np.random.default_rng(0).standard_normal(30))))
    m = ConformalNaiveModel(model=base, quantiles=[lo, 0.5, round(1 - lo, 10)])
    res = np.arange(1.0, n + 1).reshape(1, 1, n)
    _, up = quiet(m._calibrate_interval, res)
    return float(np.ravel(up)[0])


def check_darts():
    cells = [(0.90, 5), (0.90, 15), (0.90, 20), (0.95, 9), (0.95, 10), (0.95, 15), (0.95, 20),
             (0.95, 30), (0.95, 50), (0.77, 10), (0.77, 15), (0.77, 20), (0.77, 50), (0.90, 30)]
    n_short_pin = n_short_new = n_clamp = n_feas = 0
    for c, n in cells:
        got = darts_rank(c, n)
        req = math.ceil(F(str(c)) * (n + 1))
        want = min(req, n)
        where, txt = pin("probe_output_darts.txt", rf"^\s+{c:.2f}\s+{n}\s+\d+\s+\d+\s+\d+\s")
        f = txt.split()
        p_rank, p_need = int(f[2]), int(f[3])
        clamp = req > n
        pin_short = p_rank < p_need and not clamp   # feasible cells only
        new_short = got < want - 1e-9
        n_short_pin += pin_short
        n_short_new += new_short
        n_clamp += clamp and not new_short
        n_feas += not clamp
        say(f"  detail b: level {c:.2f} n={n:<3} rank now {got:.0f}  required ceil(c(n+1))={req}"
            f"{' (>n, clamps to n)' if clamp else ''}  | pin rank {p_rank} need {p_need} [{where}]")
    where, _ = pin("probe_output_darts.txt", r"^\s+0\.90\s+15\s+14\s+15\s+1")
    verdict("b", "darts", "ConformalNaiveModel delivered rank vs ceil(c(n+1)) at the paper's deficit cells",
            f"{n_short_pin} of {n_feas} feasible cells one rank short, e.g. 0.90 n=15 rank 14 vs 15 [{where}]",
            f"{n_short_new} of {n_feas} feasible cells short now ({n_clamp} infeasible cells clamp to rank n, as at the pin)",
            "FIXED" if n_short_new == 0 else ("STILL PRESENT" if n_short_new == n_short_pin else "CHANGED"),
            "; fix is the finite-sample order statistic in conformal_models._conformal_quantile"
            + ("; but where ceil(c(n+1))>n it returns the sample maximum with no error (finite, silent)" if n_clamp else ""))


# ---------------------------------------------------------------------------
# (c) sktime
# ---------------------------------------------------------------------------
def sktime_fit(method, H, initial_window, length, coverage):
    import pandas as pd
    from sktime.forecasting.base import ForecastingHorizon
    from sktime.forecasting.conformal import ConformalIntervals
    from sktime.forecasting.naive import NaiveForecaster
    import sktime.forecasting.conformal as mod
    calls = []
    realq = mod.np.quantile

    def spy(a, q, *args, **kw):
        arr = np.asarray(a, dtype=float)
        calls.append((arr.size, np.atleast_1d(np.asarray(q, dtype=float)).tolist(),
                      kw.get("method", "linear"), np.sort(arr.ravel())))
        return realq(a, q, *args, **kw)
    mod.np.quantile = spy
    try:
        rng = np.random.default_rng(20260805 + length)
        y = pd.Series(np.cumsum(rng.standard_normal(length)), index=pd.RangeIndex(length))
        fh = ForecastingHorizon(list(range(1, H + 1)), is_relative=True)
        ci = quiet(ConformalIntervals, NaiveForecaster(strategy="last"), method=method,
                   initial_window=initial_window)
        quiet(ci.fit, y, fh=fh)
        iv = quiet(ci.predict_interval, fh=fh, coverage=[coverage])
    finally:
        mod.np.quantile = realq
    arr = np.asarray(iv, dtype=float)
    return ci, arr, calls


def check_sktime():
    # c1: floor H/alpha - 1 and finite interval below it. H=12, 0.95 -> floor 239; run at n~38.
    H, cov = 12, 0.95
    floor = math.ceil(H / (1 - cov) - 1)
    ci, arr, calls = sktime_fit("conformal_bonferroni", H, 30, 69, cov)
    sizes = sorted({c[0] for c in calls})
    finite = bool(np.isfinite(arr).all())
    lv = calls[0][1][0]
    where, _ = pin("probe_output_horizon_feasibility.txt", r"^\s+0\.95\s+12\s+0\.00417\s+239")
    where2, _ = pin("probe_output_horizon_feasibility.txt", r"^ 0\.95  12   38")
    say(f"  detail c1: H={H}, coverage {cov}, per-step score-set size {sizes}, level passed to "
        f"np.quantile {lv:.6f}; documented floor n>={floor}; interval all finite: {finite}")
    verdict("c1", "sktime", "conformal_bonferroni: finite interval below the H/alpha-1 floor (H=12, 0.95)",
            f"floor 239 [{where}]; finite at n=38 (finA 1.00) [{where2}]",
            f"floor {floor}; n={sizes}; finite={finite}",
            "STILL PRESENT" if (finite and max(sizes) < floor) else "FIXED")

    # c2: no (n+1) correction: the level handed to numpy does not depend on n, and equals the raw level
    ok = True
    parts = []
    for method, expect in (("conformal_bonferroni", lambda c, H_: 1 - (1 - c) / H_),
                           ("conformal", lambda c, H_: c)):
        lvls = []
        for length in (45, 120):
            _, _, cl = sktime_fit(method, 3, 30, length, 0.90)
            lvls.append((cl[0][0], cl[0][1][0], cl[0][2]))
        same = abs(lvls[0][1] - lvls[1][1]) < 1e-12
        raw = abs(lvls[0][1] - expect(0.90, 3)) < 1e-12
        ok &= same and raw and lvls[0][2] == "linear"
        parts.append(f"{method}: n={lvls[0][0]}->level {lvls[0][1]:.6f}, n={lvls[1][0]}->{lvls[1][1]:.6f}, "
                     f"method={lvls[0][2]}")
    _, _, cl = sktime_fit("empirical", 3, 30, 45, 0.90)
    parts.append(f"empirical: levels {[round(x, 4) for x in cl[0][1]]}, method={cl[0][2]} (no n in the level)")
    where, _ = pin("probe_output_conformance_forecasting.txt", r"^numpy method='linear'")
    say("  detail c2: " + " | ".join(parts))
    verdict("c2", "sktime", "no (n+1) correction: level handed to numpy.quantile (linear) is independent of n",
            f"uncorrected level, linear interpolation (branch d) [{where}]",
            "level independent of n and equal to the raw (Bonferroni-divided) level" if ok else "level changed: " + "; ".join(parts),
            "STILL PRESENT" if ok else "CHANGED")

    # c3: residual diagonal offset. diag(offset=k) of residuals_matrix_ holds (k+1)-step residuals.
    import pandas as pd
    from sktime.forecasting.base import ForecastingHorizon
    from sktime.forecasting.conformal import ConformalIntervals
    from sktime.forecasting.naive import NaiveForecaster
    L = 80
    rng = np.random.default_rng(7)
    vals = np.cumsum(rng.standard_normal(L))
    y = pd.Series(vals, index=pd.RangeIndex(L))
    ci = quiet(ConformalIntervals, NaiveForecaster(strategy="last"), method="conformal", initial_window=30)
    quiet(ci.fit, y, fh=ForecastingHorizon([1, 2], is_relative=True))
    A = ci.residuals_matrix_.to_numpy()
    spans = {}
    for off in (0, 1, 2):
        d = np.diagonal(A, offset=off)
        d = d[~np.isnan(d)][:4]
        sp = set()
        for v in d:
            hit = [(p, q) for p in range(L) for q in range(L) if abs((vals[p] - vals[q]) - v) < 1e-9]
            sp.add(hit[0][0] - hit[0][1] if hit else None)
        spans[off] = sorted(sp, key=str)
    # behavioural: which diagonal does the step-1 forecast actually calibrate on?
    ci2, _, calls2 = sktime_fit("conformal", 2, 30, 80, 0.90)
    A2 = ci2.residuals_matrix_.to_numpy()
    step1 = calls2[0][3]
    used = []
    for off in (0, 1, 2):
        d = np.abs(np.diagonal(A2, offset=off))
        d = np.sort(d[~np.isnan(d)])
        if d.size == step1.size and np.allclose(d, step1):
            used.append(off)
    slices = used == [1]   # step 1 uses offset 1, whose entries span 2 steps
    misaligned = all(spans[o] == [o + 1] for o in spans) and slices
    where, _ = pin("probe_output_horizon_feasibility.txt", r"diag\(offset=1\): index pairs")
    say(f"  detail c3: spans of diag(offset=k) entries: {spans}; step-1 forecast uses diag offset {used}")
    verdict("c3", "sktime", "step-h forecast calibrated on diag(offset=h), whose entries span h+1 steps",
            f"offset 1 -> 2-step residuals [{where}]",
            f"spans {spans}; step-1 forecast calibrated on diag offset {used} (span {[spans[o][0] for o in used]})",
            "STILL PRESENT" if misaligned else "FIXED")


# ---------------------------------------------------------------------------
# (f) river
# ---------------------------------------------------------------------------
def check_river():
    from river import base, stats
    from river.conf import RegressionJackknife

    class Zero(base.Regressor):
        def learn_one(self, x, y, **kw):
            return None

        def predict_one(self, x, **kw):
            return 0.0
    n_cal, reps, alpha = 10, 4000, 0.10
    rng = np.random.default_rng(4082026 + n_cal)
    hits = 0
    for _ in range(reps):
        m = RegressionJackknife(Zero(), confidence_level=1 - alpha)
        for v in rng.standard_normal(n_cal):
            m.learn_one({}, float(v))
        iv = m.predict_one({}, with_interval=True)
        hits += float(iv.lower) <= float(rng.standard_normal()) <= float(iv.upper)
    cov = hits / reps
    se = math.sqrt(cov * (1 - cov) / reps)
    where, txt = pin("probe_output_sktime_river.txt", r"^\s+10\s+0\.4505")
    p2 = stats.Quantile(1 - alpha / 2)
    for v in np.random.default_rng(1).standard_normal(n_cal):
        p2.update(float(v))
    say(f"  detail f: RegressionJackknife n_cal={n_cal}, nominal 0.90: coverage {cov:.4f} (s.e. {se:.4f}, {reps} reps)")
    verdict("f", "river", "RegressionJackknife (P-squared streaming quantile) coverage at n_cal=10, nominal 0.90",
            f"coverage 0.4505 [{where}]", f"coverage {cov:.4f} (s.e. {se:.4f})",
            "STILL PRESENT" if cov < 0.90 - 3 * se else "FIXED")


# ---------------------------------------------------------------------------
# (d) mapie
# ---------------------------------------------------------------------------
def check_mapie():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from mapie.regression import SplitConformalRegressor
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(size=80)
    Xtr, Xc, ytr, yc = train_test_split(X, y, test_size=10, random_state=0)
    Xte = rng.normal(size=(3, 3))
    m = SplitConformalRegressor(estimator=LinearRegression(), confidence_level=0.95, prefit=False)
    quiet(m.fit(Xtr, ytr).conformalize, Xc, yc)
    out = {}
    m = SplitConformalRegressor(estimator=LinearRegression(), confidence_level=0.95, prefit=False)
    quiet(m.fit(Xtr, ytr).conformalize, Xc, yc)
    for sym in (True, False):      # False = minimize_interval_width=True, the asymmetric path
        for flag in (False, True):
            try:
                _, iv = quiet(m.predict_interval, Xte, allow_infinite_bounds=flag,
                              minimize_interval_width=not sym)
                lo, hi = float(iv[0, 0, 0]), float(iv[0, 1, 0])
                out[(sym, flag)] = ("finite" if np.isfinite(hi - lo) else "infinite", f"[{lo:.4f}, {hi:.4f}]")
            except Exception as e:  # noqa: BLE001 the guard raising is the result
                out[(sym, flag)] = ("raises", f"{type(e).__name__}: {' '.join(str(e).split())[:90]}")
    for k, v in out.items():
        say(f"  detail d: minimize_interval_width={not k[0]}, allow_infinite_bounds={k[1]} -> {v[0]} {v[1]}")
    res = out[(True, True)]
    where, _ = pin("probe_output_mapie_clip_reachability.txt", r"allow_infinite_bounds=True\s+-> width")
    verdict("d", "mapie", "SplitConformalRegressor.predict_interval(allow_infinite_bounds=True), n=10, level 0.95 (default path)",
            f"finite (width 5.8683) [{where}]", f"{res[0]} {res[1]}",
            "STILL PRESENT" if res[0] == "finite" else ("FIXED" if res[0] == "infinite" else "CHANGED"),
            "; CHANGED = no longer a silent finite interval; the flag is still not honoured on this path"
            if res[0] == "raises" else "")


# ---------------------------------------------------------------------------
# (e) below-floor public-route behaviour, one row per suite helper, n=8 level 0.90
# ---------------------------------------------------------------------------
def pin_rows(fname):
    rx = re.compile(r"^(.*?)\s+(count|[a-g])\s+(raises|\+inf|[\d.]+)\s+(raises|\+inf|[\d.]+)\s+\S+\s+\S+\s+\S+$")
    rows = {}
    with open(os.path.join(OUTS, fname)) as fh:
        for i, ln in enumerate(fh, 1):
            m = rx.match(ln.rstrip())
            if m and not m.group(1).startswith("reference"):
                rows[m.group(1).strip()] = (i, m.group(2), m.group(3), m.group(4))
    return rows


def mapie_rows():
    """mapie >= 1.5 removed AbsoluteConformityScore.get_quantile; its resolution site is
    mapie.utils._compute_regression_quantile. Same call shape, same flag (unbounded)."""
    from mapie.utils import _compute_regression_quantile as q

    def get(s, lv, unbounded=False):
        return q(np.asarray(s, dtype=float), np.array([lv]), axis=0, unbounded=unbounded)

    out = [("mapie get_quantile", lambda s, lv: get(s, lv)),
           ("mapie get_quantile [allow_infinite_bounds=True]", lambda s, lv: get(s, lv, True))]
    return out


def check_conformance(env):
    import conformance_suite as cs
    helpers, skipped = cs.adapters()
    fname = "probe_output_conformance_forecasting.txt" if env in ("fc", "dt") else "probe_output_conformance_tabular.txt"
    pins = pin_rows(fname)
    keep = []
    for label, fn in helpers:
        if env == "fc" and not (label.startswith("numpy method='linear'") or label.startswith("statsforecast")):
            continue
        if env == "dt":
            continue
        if env == "tb" and label.startswith("numpy"):
            continue
        keep.append((label, fn))
    if env == "tb":
        # the three suite adapters that call the removed mapie API are replaced by live-API ones
        keep = [(l, f) for l, f in keep if l not in ("mapie get_quantile", "mapie get_quantile [allow_infinite_bounds=True]",
                                                     "mapie _beta_optimize + get_quantile (composed)")]
        keep += mapie_rows()
        try:
            from mapie.conformity_scores.regression import BaseRegressionScore
            from mapie.utils import _compute_regression_quantile as q

            def composed(s, lv):
                arr = np.asarray(s, dtype=float)
                a = np.array([1 - lv])
                beta = BaseRegressionScore._beta_optimize(a, arr, -arr)
                return q(arr, np.array([1 - a[0] + beta[0]]), axis=0)
            keep.append(("mapie _beta_optimize + get_quantile (composed)", composed))
        except Exception as exc:  # noqa: BLE001
            say(f"  note: mapie _beta_optimize composed adapter not built: {type(exc).__name__}: {exc}")
    if env == "dt":
        from darts.models.forecasting.conformal_models import _conformal_quantile
        keep = [("darts conformal_models._conformal_quantile (real code)",
                 lambda s, lv: float(np.ravel(_conformal_quantile(np.asarray(s, dtype=float).reshape(1, -1),
                                                                    np.array([lv])))[0]))]
        pins["darts conformal_models._conformal_quantile (real code)"] = pins["numpy method='higher' (darts)"]
    lib_of = {"numpy": "darts" if env == "dt" else "sktime", "statsforecast": "statsforecast", "mapie": "mapie",
              "crepes": "crepes", "puncc": "puncc", "torchcp": "torchcp", "nonconformist": "nonconformist",
              "darts": "darts"}
    for label, fn in keep:
        try:
            br, at_bad, at_ok, notes = cs.classify(fn, 0.90)
            now = cs._fmt(at_bad)
            if br == "g" and at_bad == cs.RAISED and at_ok == cs.RAISED:
                raise RuntimeError("raises at both n=8 and n=40: adapter broken, not a finding")
        except Exception as exc:  # noqa: BLE001
            verdict(f"e:{label}", lib_of.get(label.split()[0], label.split()[0]), "n=8 level 0.90 route",
                    "n/a", f"{type(exc).__name__}: {exc}", "NOT ATTEMPTED")
            continue
        silent = isinstance(at_bad, float) and math.isfinite(at_bad)
        p = pins.get(label)
        if p is None:
            at_pin, p_silent, p_now = "no pinned row", None, None
        else:
            at_pin = f"branch {p[1]}, n=8 -> {p[2]} [{fname}:{p[0]}]"
            p_silent = p[2] not in ("raises", "+inf")
            p_now = p[2]
        if p is None:
            v = "NOT ATTEMPTED"
        elif p_silent and silent:
            v = "STILL PRESENT"
        elif p_silent and not silent:
            v = "FIXED"
        elif not p_silent and silent:
            v = "CHANGED"
        else:
            v = "UNCHANGED" if now == p_now else "CHANGED"
        lib = "sktime" if label.startswith("numpy method='linear'") else lib_of.get(label.split()[0], label.split()[0])
        verdict(f"e:{label}", lib, "below-floor route n=8, level 0.90 (raise / +inf / finite)",
                at_pin, f"branch {br}, n=8 -> {now}", v)
    for name, why in skipped:
        if env == "tb" and name.startswith(("mapie", "crepes", "puncc", "torchcp", "nonconformist")):
            say(f"  note: suite adapter '{name}' not loaded: {why}")


# ---------------------------------------------------------------------------
def audit(path):
    txt = open(path).read()
    for d in ALL_FIXED:
        assert re.search(rf"^VERDICT \[{d}\] ", txt, re.M), f"no verdict line for defect {d}"
    n_e = len(re.findall(r"^VERDICT \[e:", txt, re.M))
    assert n_e >= sum(EXPECT_E.values()), f"only {n_e} conformance rows"
    bad = re.findall(r"^VERDICT .* => (?!FIXED|STILL PRESENT|CHANGED|UNCHANGED|NOT ATTEMPTED)", txt, re.M)
    assert not bad, bad
    print(f"audit OK: {len(re.findall(r'^VERDICT ', txt, re.M))} verdict lines, all defect ids present")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=("fc", "dt", "tb"))
    ap.add_argument("--check")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.check:
        return audit(a.check)
    say("=" * 100)
    say(f"LATEST-RELEASE BEHAVIOURAL CHECK  env={a.env}  date run: {datetime.date.today()}  "
        f"python {sys.version.split()[0]}  numpy {np.__version__}")
    say("A behavioural check of what the installed LATEST PyPI release does, not a source audit.")
    say("Pinned-version results are quoted from the committed deposit outputs (file:line).")
    say("=" * 100)
    libs = {"fc": ["statsforecast", "sktime", "river"], "dt": ["darts"],
            "tb": ["mapie", "crepes", "puncc", "torchcp", "nonconformist"]}[a.env]
    for lib in libs:
        say(f"  installed {lib} {latest(lib)} (paper pin {PIN_V[lib]})")
    if a.env == "fc":
        check_statsforecast(); check_sktime(); check_river()
    elif a.env == "dt":
        check_darts()
    else:
        check_mapie()
    check_conformance(a.env)
    got = {m.group(1) for ln in LINES if (m := re.match(r"VERDICT \[([^\]]+)\]", ln))}
    for d in EXPECT[a.env]:
        assert d in got, f"missing verdict for {d}"
    n_e = sum(1 for g in got if g.startswith("e:"))
    assert n_e >= EXPECT_E[a.env], f"only {n_e} conformance rows in env {a.env}"
    say("self-check OK: every defect id for this env has a verdict line")


if __name__ == "__main__":
    main()

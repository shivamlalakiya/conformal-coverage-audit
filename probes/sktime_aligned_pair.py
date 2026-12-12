"""Clean aligned vs shipped pairing for sktime empirical, naive-last, window 20.
Frame S: arm A = library interval (offset-1 diag), arm B = required span on offset-1 diag.
Frame O: arm A = shipped quantile rule applied to offset-0 diag, arm B = required span on offset-0 diag.
Reports measured delta, mean predicted delta, per-series clustered se, a_cov vs pred_a.
Run: python sktime_aligned_pair.py > ../outputs/probe_output_sktime_aligned_pair.txt
(the whole eligible pool; an optional argument N subsamples it every len(pool)//N series)."""
import os, sys, math, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_real_data as SK
import sample_robustness as SR
from concurrent.futures import ProcessPoolExecutor
IW = 20
def interval_rule(resid, point, c):
    q = np.quantile(resid, [0.5 - 0.5 * c, 0.5 + 0.5 * c])
    return point + q[0], point + q[1]
def cell(args):
    s, ov = args
    out = []
    for o in SR.origins(s, 4):
        f1 = SK.fit_series(o, IW, "empirical", SK.LEVELS, offset=1)
        f0 = SK.fit_series(o, IW, "empirical", SK.LEVELS, offset=0)
        if f1 is None or isinstance(f1, dict) or f0 is None or isinstance(f0, dict): continue
        iv, point, r1, y = f1
        _, _, r0, _ = f0
        rec = {}
        for c in SK.LEVELS:
            lib = (float(iv[c].iloc[0, 0]), float(iv[c].iloc[0, 1]))
            mine = interval_rule(r1[np.isfinite(r1)], point, c)
            assert max(abs(lib[0]-mine[0]), abs(lib[1]-mine[1])) < 1e-6 * (1+abs(point)), (lib, mine)
            for name, r in (("S", r1), ("O", r0)):
                r = np.sort(r[np.isfinite(r)]); n = r.size
                lo, hi = interval_rule(r, point, c)
                a, b, k = SK.required_span(n, c)
                if a < 1 or b > n: continue
                lob, hib = point + r[a-1], point + r[b-1]
                _, pl = SK.landed(lo - point, r); _, ph = SK.landed(hi - point, r)
                ac = lo <= y <= hi; bc = lob <= y <= hib
                rec[(name, c)] = (float(bc) - float(ac), (k - (ph - pl)) / (n + 1), float(ac), (ph - pl)/(n+1))
        out.append(rec)
    return out
if __name__ == "__main__":
    kept, tot, meta = SR.eligible_pool()
    N = int(sys.argv[1]) if len(sys.argv) > 1 else len(kept); step = len(kept)//N
    pool = [kept[i*step] for i in range(N)]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(cell, [(s, 0) for s in pool], chunksize=4))
    for name in "SO":
        for c in SK.LEVELS:
            rows = []
            for ser in res:
                v = [r[(name, c)] for r in ser if (name, c) in r]
                if v: rows.append(np.mean(v, axis=0))
            R = np.array(rows); m = R.mean(0); se = R[:, 0].std(ddof=1)/math.sqrt(len(R))
            print(f"frame={name} level={c:.2f} series={len(R)} delta={m[0]:+.4f} se={se:.4f} pred_delta={m[1]:+.4f} gap_se={(m[0]-m[1])/se:+.2f} a_cov={m[2]:.4f} pred_a={m[3]:.4f}")

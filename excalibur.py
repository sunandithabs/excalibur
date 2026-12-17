"""EXCALIBUR baseline rebuild (step A). Usage:
python excalibur.py data/ambient_dyno_drive_basic_long.log [more files]
Loads candump .log or CSV (cols: time/timestamp, id/can_id). Prints Table II style output.
"""
import re, sys
import numpy as np, pandas as pd

IDS = [0x125, 0x354, 0x193]
ALPHA, Z, CAL_S, DRIFT, EARLY = 0.1, 3.0, 30.0, 0.005, 200
BUDGETS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
LOG = re.compile(r"\(([\d.]+)\)\s+\S+\s+([0-9A-Fa-f]+)#")


def load(path):
    if path.endswith(".csv"):
        d = pd.read_csv(path)
        c = {k.lower(): k for k in d.columns}
        t = c.get("time") or c.get("timestamp")
        i = c.get("id") or c.get("can_id") or c.get("arbitration_id")
        ids = d[i]
        ids = ids.map(lambda v: int(v, 16) if isinstance(v, str) else int(v))
        return pd.DataFrame({"t": d[t].astype(float), "id": ids})
    rows = []
    for ln in open(path):
        m = LOG.search(ln)
        if m:
            rows.append((float(m[1]), int(m[2], 16)))
    return pd.DataFrame(rows, columns=["t", "id"])


def split(df, cid):
    t = df.loc[df.id == cid, "t"].to_numpy()
    t = t - t[0]
    dt = np.diff(t)
    k = np.searchsorted(t[1:], CAL_S)
    return dt[:k], dt[k:k + EARLY]


def poison(cal, budget):
    n = len(cal)
    k = int(round(budget * n))
    out = cal.copy()
    if k:
        out[np.linspace(0, n - 1, k).astype(int)] += DRIFT
    return out


def fit(cal, robust):
    if robust:
        m = np.median(cal)
        return m, 1.4826 * np.median(np.abs(cal - m))
    return cal.mean(), cal.std()


def run(cal, early, robust=False, alpha=ALPHA, z=Z, cap=3.0):
    mu, sd = fit(cal, robust)
    if robust:
        z = 5.0
    m, flags = mu, 0
    for x in early:
        flagged = abs(x - m) / sd > z
        flags += flagged
        step = alpha * (x - m)
        if robust:
            step = np.clip(step, -cap * sd * alpha, cap * sd * alpha)
        m += step
    return mu, flags


def table2(df):
    for cid in IDS:
        if (df.id == cid).sum() < 10:
            continue
        cal, early = split(df, cid)
        mu0, f0 = run(cal, early)
        print(f"\nID {cid:#x}: cal={len(cal)} frames, clean mu={mu0:.6f}, clean early flags={f0}/{len(early)}")
        print("budget  shift      flags  robust_flags")
        for b in BUDGETS:
            p = poison(cal, b)
            mu, f = run(p, early)
            _, fr = run(p, early, robust=True)
            print(f"{b:<7} {mu - mu0:.6f}  {f:<5}  {fr}")


if __name__ == "__main__":
    table2(pd.concat([load(p) for p in sys.argv[1:]]).sort_values("t"))

"""Does a hedge chosen by minimising the W-Norm beat one chosen by least squares?

Step 2 of the MBS hedging test (run build.py first).

For each coupon pool, every month t from the (L+1)-th on, hedge ratios on par
Treasuries of 2, 5 and 10 years (plus a constant for carry) are fitted on the
previous L months of excess returns and applied to month t. The residual
e_t = pool_t - c - h . hedges_t is the out-of-sample hedge error.

Strategies
  none       c only (the pool's average carry over the window)
  model      DV01 hedge with the 5-year from the pool's model effective duration
  ols        min ||e||_2 over the window
  ewls       least squares with weights q^(age of the observation), same q
  wnorm      min ||e||_W(q, kappa_*(q)) over the window

Each strategy is scored on its out-of-sample residuals: RMSE, max drawdown of
the cumulative residual, and the W-Norm itself (which favours the wnorm hedge
by construction, so it is reported but not used as the verdict). A
Diebold-Mariano test on the monthly squared error, averaged over the pools,
compares wnorm with ols and with ewls.

    python exp/mbs/hedge_test.py [--quarter 2000Q1]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

HERE = Path(__file__).parent
HEDGES = ["h2", "h5", "h10"]


def kappa_star(q: float) -> float:
    return 0.5 if q <= 1 / math.sqrt(2) else q * math.sqrt(1 - q * q)


def w_norm_sq(e: np.ndarray, q: float, k: float) -> float:
    m = cross = energy = 0.0
    for z in np.abs(e):
        energy += z * z
        cross += z * m
        m = z if z > q * m else q * m
    return energy + 2 * k * cross


def fit(y: np.ndarray, X: np.ndarray, how: str, q: float) -> np.ndarray:
    X1 = np.column_stack([np.ones(len(y)), X])
    if how == "none":
        return np.r_[y.mean(), np.zeros(X.shape[1])]
    if how == "ols":
        return np.linalg.lstsq(X1, y, rcond=None)[0]
    w = q ** np.arange(len(y))[::-1]
    if how == "ewls":
        sw = np.sqrt(w)
        return np.linalg.lstsq(X1 * sw[:, None], y * sw, rcond=None)[0]
    if how == "wnorm":
        k = kappa_star(q)
        b0 = np.linalg.lstsq(X1, y, rcond=None)[0]
        scale = 1e4  # work in basis points so the optimiser's tolerances mean something
        f = lambda b: w_norm_sq((y - X1 @ b) * scale, q, k)
        r = minimize(f, b0, method="Powell", options={"xtol": 1e-8, "ftol": 1e-10, "maxiter": 20000})
        assert r.fun <= f(b0) + 1e-9
        return r.x
    raise ValueError(how)


def max_drawdown(e: np.ndarray) -> float:
    c = np.cumsum(e)
    return float(np.max(np.maximum.accumulate(np.r_[0.0, c])[1:] - c))


def run(d: pd.DataFrame, L: int, q: float) -> pd.DataFrame:
    rows = []
    for coupon, g in d.groupby("coupon"):
        g = g.reset_index(drop=True)
        y, X = g["pool"].to_numpy(), g[HEDGES].to_numpy()
        for t in range(L, len(g)):
            ys, Xs = y[t - L:t], X[t - L:t]
            row = dict(coupon=coupon, date=g.date[t])
            for how in ("none", "ols", "ewls", "wnorm"):
                b = fit(ys, Xs, how, q)
                row[how] = y[t] - b[0] - X[t] @ b[1:]
            h = g.eff_dur[t] / g.dur5[t]          # model DV01 ratio, fixed at t-1
            carry = (ys - h * Xs[:, 1]).mean()
            row["model"] = y[t] - carry - h * X[t, 1]
            rows.append(row)
    return pd.DataFrame(rows)


STRATS = ["none", "model", "ols", "ewls", "wnorm"]


def score(r: pd.DataFrame, q: float) -> None:
    k = kappa_star(q)
    print(f"  {'pool':>5s} {'n':>4s}  " + "  ".join(f"{s:>17s}" for s in STRATS))
    print(f"  {'':>5s} {'':>4s}  " + "  ".join(f"{'rmse  mdd    W':>17s}" for _ in STRATS))
    for coupon, g in list(r.groupby("coupon")) + [("all", r)]:
        cells = []
        for s in STRATS:
            e = g[s].to_numpy() * 1e4
            # W-Norm per pool, then summed in squares, so pools are not chained
            wn = math.sqrt(sum(w_norm_sq(gg[s].to_numpy() * 1e4, q, k)
                               for _, gg in g.groupby("coupon")))
            mdd = max(max_drawdown(gg[s].to_numpy() * 1e4) for _, gg in g.groupby("coupon"))
            cells.append(f"{np.sqrt(np.mean(e**2)):5.1f} {mdd:5.0f} {wn:5.0f}")
        print(f"  {str(coupon):>5s} {len(g):4d}  " + "  ".join(f"{c:>17s}" for c in cells))
    # One loss per month, averaged over the pools: pools of the same month are
    # correlated, so stacking them would overstate the t-statistics.
    def dm_t(rival: str) -> float:      # > 0 when the wnorm hedge is better
        loss = (r[rival] ** 2 - r["wnorm"] ** 2).groupby(r["date"]).mean().sort_index()
        return sm.OLS(loss.to_numpy(), np.ones(len(loss))).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}).tvalues[0]

    print(f"  Diebold-Mariano (squared error), wnorm vs ols: t={dm_t('ols'):+.2f};  "
          f"wnorm vs ewls: t={dm_t('ewls'):+.2f}   (positive = wnorm better)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarter", default="2000Q1")
    a = ap.parse_args()
    d = pd.read_csv(HERE / "out" / f"returns_{a.quarter}.csv", parse_dates=["date"])
    print(f"{a.quarter}: {d.coupon.nunique()} pools, {len(d)} pool-months. "
          "Out-of-sample residuals in bp per month; rmse, max drawdown of the cumulative "
          "residual (bp), W-Norm of the residual sequence.\n")
    for L in (24, 36):
        for q in (0.5, 0.7, 0.85):
            print(f"window L={L} months, q={q} (half-life {-1 / math.log2(q):.1f} months), "
                  f"kappa={kappa_star(q):.3f}")
            r = run(d, L, q)
            score(r, q)
            print()
            if L == 36 and q == 0.85:
                r.to_csv(HERE / "out" / f"residuals_{a.quarter}.csv", index=False)


if __name__ == "__main__":
    main()

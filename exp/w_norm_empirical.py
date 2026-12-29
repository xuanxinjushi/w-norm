"""Exploratory evaluation of the W-Norm on U.S. mortgage and Treasury data (FRED).

Data from FRED, in exp/data/ (run python exp/get_data.py first):
  - MORTGAGE30US: Freddie Mac PMMS 30-year fixed mortgage rate (weekly survey,
    released on Thursdays; Fridays in the early years).
  - DGS10: 10-year Treasury constant-maturity yield (daily).
  - WGS10YR: weekly average of DGS10 (used only in the robustness check).

The basis is MORTGAGE30US minus DGS10 on the PMMS date itself (or the last
Treasury business day before it). Differencing a weekly *average* of yields, as
in WGS10YR, would add an artificial MA(1) component to the weekly changes.

Series (basis points):  dr_t = change in the mortgage rate,
                        ds_t = change in the mortgage-Treasury basis.

What the script reports (everything in Section 6.2 of the paper):
  1. The ratio ||x||_W / ||x||_2 on 52-week windows against an i.i.d. Gaussian null.
  2. The time-order gap (||x||_W - ||x_rev||_W) / ||x||_2 and its extreme windows.
  3. Table 2: in-sample OLS on non-overlapping 4-week targets, with Newey-West
     (HAC) t-statistics, against l2/l_inf, HAR, EWMA and energy-centroid baselines.
  4. Robustness: the four 4-week offsets, a (q, T) grid, the sample that ends
     before the PMMS methodology change of November 2022, and WGS10YR alignment.
  5. A walk-forward out-of-sample test (expanding window from 1990).
  6. The figure exp/w_norm_empirical.{png,pdf} and the CSV of all windows.

Run from the repository root:  python exp/w_norm_empirical.py
Requires numpy, pandas, statsmodels, matplotlib.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent

T = 52            # trailing window, weeks
Q = 0.85          # memory discount; half-life -1/log2(q) = 4.27 weeks
H = 4             # forecast horizon, weeks
HAC_LAGS = 4
PMMS_BREAK = pd.Timestamp("2022-11-17")  # first PMMS release under the new methodology
OOS_START = pd.Timestamp("1990-01-01")


def kappa_star(q: float) -> float:
    return 0.5 if q <= 1.0 / math.sqrt(2.0) else q * math.sqrt(1.0 - q * q)


def w_norm_and_l2(x: np.ndarray, q: float, kappa: float) -> tuple[float, float]:
    """Algorithm 1 of the paper; also returns ||x||_2."""
    m = cross = energy = 0.0
    for z in np.abs(x):
        energy += z * z
        cross += z * m
        m = z if z > q * m else q * m
    return math.sqrt(energy + 2.0 * kappa * cross), math.sqrt(energy)


def load_weekly(treasury: str = "daily") -> pd.DataFrame:
    mtg = pd.read_csv(DATA_DIR / "MORTGAGE30US.csv", parse_dates=["observation_date"])
    mtg["MORTGAGE30US"] = pd.to_numeric(mtg["MORTGAGE30US"], errors="coerce")
    mtg = mtg.dropna().sort_values("observation_date")
    if treasury == "daily":
        ust = pd.read_csv(DATA_DIR / "DGS10.csv", parse_dates=["observation_date"])
        col = "DGS10"
        direction = "backward"   # yield on the PMMS date, or the last business day before it
    else:
        ust = pd.read_csv(DATA_DIR / "WGS10YR.csv", parse_dates=["observation_date"])
        col = "WGS10YR"
        direction = "nearest"
    ust[col] = pd.to_numeric(ust[col], errors="coerce")
    ust = ust.dropna().sort_values("observation_date")
    df = pd.merge_asof(mtg, ust, on="observation_date", direction=direction,
                       tolerance=pd.Timedelta("4D")).dropna()
    df["spread"] = df["MORTGAGE30US"] - df[col]
    df["dr_bps"] = df["MORTGAGE30US"].diff() * 100.0
    df["ds_bps"] = df["spread"].diff() * 100.0
    return df.dropna().reset_index(drop=True)


def window_features(s: np.ndarray, dates: pd.Series, q: float, win: int) -> pd.DataFrame:
    """One row per forecast origin: trailing-window statistics and the next-H-week target."""
    k = kappa_star(q)
    w_ewma = q ** np.arange(win)[::-1]          # EWMA with the same memory q
    idx = np.arange(win)
    rows = []
    for end in range(win - 1, len(s) - H):
        x = s[end - win + 1:end + 1]
        fut = s[end + 1:end + 1 + H]
        W, L2 = w_norm_and_l2(x, q, k)
        if L2 == 0.0:
            continue
        Wr, _ = w_norm_and_l2(x[::-1], q, k)
        e = x * x
        rows.append(dict(
            date=dates.iloc[end],
            y=math.log1p(np.linalg.norm(fut)),
            l2=math.log1p(L2),
            linf=math.log1p(np.abs(x).max()),
            l2_1=math.log1p(abs(x[-1])),
            l2_4=math.log1p(np.linalg.norm(x[-4:])),
            l2_13=math.log1p(np.linalg.norm(x[-13:])),
            ewma=math.log1p(math.sqrt((w_ewma * e).sum() / w_ewma.sum())),
            centroid=(idx * e).sum() / e.sum() / (win - 1),
            ratio=W / L2,
            gap=(W - Wr) / L2,
            W=W, L2=L2,
        ))
    return pd.DataFrame(rows)


def fit(d: pd.DataFrame, cols: list[str]):
    X = sm.add_constant(d[cols])
    ols = sm.OLS(d["y"], X).fit()
    hac = sm.OLS(d["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    return ols, hac


BASE = ["l2", "linf"]
HAR = ["l2", "linf", "l2_1", "l2_4", "l2_13"]
SPECS = [
    # label, regressors; the last regressor is the "added term" whose t is reported
    ("Base: l2 + linf", BASE),
    ("Base + W/L2", BASE + ["ratio"]),
    ("Base + 4wk l2", BASE + ["l2_4"]),
    ("Base + 4wk l2 + W/L2", BASE + ["l2_4", "ratio"]),
    ("Base + 4wk l2 + gap", BASE + ["l2_4", "gap"]),
    ("HAR (1,4,13,52 wk) + linf", HAR),
    ("HAR + gap", HAR + ["gap"]),
    ("Base + EWMA(q)", BASE + ["ewma"]),
    ("Base + EWMA(q) + gap", BASE + ["ewma", "gap"]),
    ("Base + 4wk l2 + centroid", BASE + ["l2_4", "centroid"]),
    ("Base + 4wk l2 + centroid + gap", BASE + ["l2_4", "centroid", "gap"]),
    ("HAR + EWMA(q) + centroid", HAR + ["ewma", "centroid"]),
    ("HAR + EWMA(q) + centroid + gap", HAR + ["ewma", "centroid", "gap"]),
]
ADDED = {"Base: l2 + linf", "Base + 4wk l2", "HAR (1,4,13,52 wk) + linf", "Base + EWMA(q)",
         "HAR + EWMA(q) + centroid"}  # baselines: no added-term t reported


def print_table(d: pd.DataFrame) -> None:
    print(f"  {'specification':34s} {'R2':>7s} {'beta':>8s} {'t_OLS':>7s} {'t_HAC':>7s}")
    for label, cols in SPECS:
        ols, hac = fit(d, cols)
        if label in ADDED:
            print(f"  {label:34s} {ols.rsquared:7.4f}")
        else:
            c = cols[-1]
            print(f"  {label:34s} {ols.rsquared:7.4f} {ols.params[c]:+8.3f} "
                  f"{ols.tvalues[c]:+7.2f} {hac.tvalues[c]:+7.2f}")


def gap_t(d: pd.DataFrame, base: list[str]) -> tuple[float, float]:
    _, hac = fit(d, base + ["gap"])
    ols0, _ = fit(d, base)
    ols1, _ = fit(d, base + ["gap"])
    return hac.tvalues["gap"], ols1.rsquared - ols0.rsquared


def walk_forward(r: pd.DataFrame, base: list[str]) -> None:
    """Expanding-window forecasts on non-overlapping origins from OOS_START.

    A model used at origin i is fitted only on origins whose 4-week target ended
    at or before origin i (rows up to i - 1 in the non-overlapping sample)."""
    d = r.iloc[0::H].reset_index(drop=True)
    first = int((d["date"] >= OOS_START).idxmax())
    err0, err1, errm = [], [], []
    for i in range(first, len(d)):
        tr = d.iloc[:i]
        for cols, sink in ((base, err0), (base + ["gap"], err1)):
            m = sm.OLS(tr["y"], sm.add_constant(tr[cols])).fit()
            x = np.r_[1.0, d.loc[i, cols].to_numpy(dtype=float)]
            sink.append(d.loc[i, "y"] - float(x @ m.params.to_numpy()))
        errm.append(d.loc[i, "y"] - tr["y"].mean())
    e0, e1, em = map(np.asarray, (err0, err1, errm))
    loss = e0 ** 2 - e1 ** 2
    dm = sm.OLS(loss, np.ones_like(loss)).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    print(f"  {len(loss)} forecasts from {d.loc[first, 'date'].date()}:")
    print(f"    OOS R2 vs historical mean: baseline {1 - (e0**2).sum() / (em**2).sum():.4f}, "
          f"baseline + gap {1 - (e1**2).sum() / (em**2).sum():.4f}")
    print(f"    MSE ratio (baseline + gap) / baseline = {(e1**2).mean() / (e0**2).mean():.4f};"
          f"  Diebold-Mariano t (HAC) = {dm.tvalues[0]:+.2f}")


def main() -> None:
    df = load_weekly("daily")
    s = df["ds_bps"].to_numpy()
    k = kappa_star(Q)
    print(f"Weekly sample (PMMS dates, DGS10 on the same day): "
          f"{df['observation_date'].min().date()} to {df['observation_date'].max().date()} "
          f"(n={len(df)} weekly changes)")
    print(f"T={T}, q={Q} (half-life {-1 / math.log2(Q):.2f} wk), kappa=kappa_*(q)={k:.6f}, "
          f"upper bound sqrt(1+kappa*Lambda)={math.sqrt(2):.4f}\n")

    r = window_features(s, df["observation_date"], Q, T)
    dr = window_features(df["dr_bps"].to_numpy(), df["observation_date"], Q, T)
    assert ((r.ratio >= 1 - 1e-12) & (r.ratio <= math.sqrt(2) + 1e-12)).all()  # code check

    rng = np.random.default_rng(42)
    null = np.array([np.divide(*w_norm_and_l2(rng.normal(size=T), Q, k)) for _ in range(len(r))])
    print("=== 1. Ratio ||x||_W / ||x||_2 on all overlapping windows ===")
    for name, a in [("basis changes ds", r.ratio), ("mortgage-rate changes dr", dr.ratio),
                    ("i.i.d. N(0,1) null", null)]:
        a = np.asarray(a)
        print(f"  {name:26s} n={len(a)}  mean={a.mean():.4f}  median={np.median(a):.4f}  "
              f"min={a.min():.4f}  max={a.max():.4f}")

    print("\n=== 2. Time-order gap (W(x) - W(x_rev)) / ||x||_2, basis changes ===")
    g = r.gap
    print(f"  mean={g.mean():+.4f}  std={g.std():.4f}  min={g.min():+.4f} "
          f"(end {r.date[g.idxmin()].date()})  max={g.max():+.4f} (end {r.date[g.idxmax()].date()})")
    for qq in [0.5, 1 / math.sqrt(2), 0.8, 0.9, 0.95]:
        rq = window_features(s, df["observation_date"], qq, T)
        print(f"  q={qq:.4f}  kappa*={kappa_star(qq):.4f}  mean ratio={rq.ratio.mean():.4f}  "
              f"max |gap|={rq.gap.abs().max():.4f}")
    print(f"  corr(gap, energy centroid) = {np.corrcoef(r.gap, r.centroid)[0, 1]:+.3f}")

    d0 = r.iloc[0::H].reset_index(drop=True)
    print(f"\n=== 3. Table 2: non-overlapping {H}-week targets, offset 0 (n={len(d0)}); "
          f"Newey-West HAC with {HAC_LAGS} lags ===")
    print_table(d0)

    print("\n=== 4. Robustness of the gap coefficient (t_HAC, incremental R2) ===")
    print("  offsets of the non-overlapping sample:")
    for off in range(H):
        d = r.iloc[off::H].reset_index(drop=True)
        t1, dr1 = gap_t(d, BASE + ["l2_4"])
        t2, dr2 = gap_t(d, HAR)
        t3, dr3 = gap_t(d, HAR + ["ewma", "centroid"])
        print(f"    offset {off} (n={len(d)}): over base+4wk t={t1:+.2f} dR2={dr1:.4f} | over HAR "
              f"t={t2:+.2f} dR2={dr2:.4f} | over HAR+EWMA+centroid t={t3:+.2f} dR2={dr3:.4f}")
    print("  (q, T) grid, offset 0, over HAR + EWMA(q) + centroid:")
    for TT in (26, 52, 104):
        cells = []
        for qq in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
            d = window_features(s, df["observation_date"], qq, TT).iloc[0::H]
            t, dR = gap_t(d.reset_index(drop=True), HAR + ["ewma", "centroid"])
            cells.append(f"q={qq:.2f}: {t:+.2f}")
        print(f"    T={TT:3d}  " + "  ".join(cells))
    pre = d0[d0.date + pd.Timedelta(weeks=H) < PMMS_BREAK].reset_index(drop=True)
    t1, _ = gap_t(pre, BASE + ["l2_4"])
    t3, dr3 = gap_t(pre, HAR + ["ewma", "centroid"])
    print(f"  targets ending before the PMMS methodology change ({PMMS_BREAK.date()}), n={len(pre)}: "
          f"over base+4wk t={t1:+.2f} | over HAR+EWMA+centroid t={t3:+.2f} dR2={dr3:.4f}")
    dfw = load_weekly("weekly")
    rw = window_features(dfw["ds_bps"].to_numpy(), dfw["observation_date"], Q, T).iloc[0::H]
    t1, dr1 = gap_t(rw.reset_index(drop=True), BASE + ["l2_4"])
    t3, dr3 = gap_t(rw.reset_index(drop=True), HAR + ["ewma", "centroid"])
    print(f"  basis with the weekly-average WGS10YR instead (n={len(rw)}): over base+4wk t={t1:+.2f} "
          f"dR2={dr1:.4f} | over HAR+EWMA+centroid t={t3:+.2f} dR2={dr3:.4f}")

    print("\n=== 5. Walk-forward out-of-sample test (expanding window) ===")
    print("  baseline HAR + EWMA(q) + centroid:")
    walk_forward(r, HAR + ["ewma", "centroid"])
    print("  baseline base + 4wk l2:")
    walk_forward(r, BASE + ["l2_4"])

    out = r.drop(columns=["y"]).assign(ratio_dr=dr.ratio.to_numpy()[:len(r)])
    out.to_csv(OUT_DIR / "w_norm_empirical_windows.csv", index=False)

    # --- Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.suptitle(f"W-Norm on weekly FRED mortgage-Treasury basis changes "
                 f"(1971-2026; T={T}, q={Q}, κ=κ*={k:.3f})",
                 fontsize=12.5, fontweight="bold", y=0.98)
    up = math.sqrt(2.0)

    ax = axes[0, 0]
    bins = np.linspace(1.05, up + 0.01, 45)
    ax.hist(null, bins=bins, density=True, alpha=0.45, color="#94a3b8", label="i.i.d. N(0,1) null")
    ax.hist(r.ratio, bins=bins, density=True, alpha=0.65, color="#2563eb", label="Basis changes")
    ax.hist(dr.ratio, bins=bins, density=True, alpha=0.45, color="#ea580c", label="Mortgage-rate changes")
    ax.axvline(up, color="#dc2626", ls="--", lw=1.8, label=f"Upper bound √2 ≈ {up:.3f}")
    ax.set_title("A. Ratio ||x||_W / ||x||_2")
    ax.set_xlabel("||x||_W / ||x||_2")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(r.date, r.ratio, lw=0.85, color="#1d4ed8", alpha=0.85)
    ax.axhline(up, color="#dc2626", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(r.ratio.mean(), color="#475569", ls=":", lw=1.2, label=f"mean={r.ratio.mean():.3f}")
    ax.set_title("B. Rolling 52-week ratio (basis changes)")
    ax.set_ylabel("||x||_W / ||x||_2")
    ax.set_ylim(1.05, 1.44)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(r.date, r.gap, lw=0.8, color="#0f766e", alpha=0.9)
    ax.axhline(0.0, color="#334155", lw=1.0)
    ax.fill_between(r.date, r.gap, 0, where=(r.gap > 0), color="#0f766e", alpha=0.2)
    ax.fill_between(r.date, r.gap, 0, where=(r.gap < 0), color="#b91c1c", alpha=0.2)
    ax.set_title("C. Time-order gap (W(x) − W(x_rev)) / ||x||_2")
    ax.set_ylabel("Normalized gap")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    end_dt = r.date[r.gap.idxmax()]
    sub = df[df["observation_date"] <= end_dt].tail(T)
    ax.bar(sub["observation_date"], np.abs(sub["ds_bps"]), width=5, color="#2563eb", alpha=0.75,
           label="|Δs| (bp)")
    m_vals, peak = [], 0.0
    for z in np.abs(sub["ds_bps"].to_numpy()):
        m_vals.append(peak)
        peak = max(z, Q * peak)
    ax.plot(sub["observation_date"], m_vals, color="#dc2626", lw=2.0, label="Causal memory m_{t-1}")
    ax.set_title(f"D. Window with the largest positive gap (end {end_dt.date()})")
    ax.set_ylabel("bp")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"w_norm_empirical.{ext}", dpi=180)
    plt.close(fig)
    print(f"\nSaved {OUT_DIR / 'w_norm_empirical.png'}, .pdf and w_norm_empirical_windows.csv")


if __name__ == "__main__":
    main()

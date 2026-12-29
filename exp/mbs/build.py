"""Monthly hedge P&L of Fannie Mae coupon pools, from the public loan-level tape.

Step 1 of the MBS hedging test (step 2 is hedge_test.py).

Pools. Every 30-year fixed-rate loan in one acquisition quarter of Fannie Mae's
Single-Family Loan Performance data is put in a coupon bucket by note rate
(7.5 = [7.25, 7.75), and so on). Each bucket is followed month by month as a
pass-through: its balance, the interest at net coupon (WAC - 50 bp), and the
principal actually returned (scheduled, curtailments, voluntary payoffs and
credit terminations; an agency investor receives all of them at par).

Marks. Each month-end the remaining pool is marked with mortgagekit's
RefiSCurve (the book's teaching S-curve, which has no burnout) on that month's
Treasury zero curve, bootstrapped from FRED par yields, plus a constant spread
chosen so that the pool is worth par in its first month. The prepayment model
is wrong on purpose in a known way: with no burnout it keeps expecting fast
speeds after the borrowers who could refinance have gone. That is the kind of
path-dependent error the W-Norm was designed to weigh.

Returns (per month, excess of the 3-month bill):
  pool     (interest + principal + mark_t * balance_t) / (mark_{t-1} * balance_{t-1}) - 1
  hedges   par Treasuries of 2, 5 and 10 years, bought at month t-1 and
           revalued at month t
  model DV01 of the pool (effective duration under the same model), for the
  model-based hedge.

Output: out/returns_<quarter>.csv, one row per pool-month. The tape itself and
anything derived from it stay out of git (Fannie Mae's terms of use).

    python exp/mbs/build.py                      # the 200 MB 2000Q1 prefix
    python exp/mbs/build.py --tape /data/2001Q1.csv --quarter 2001Q1

Needs mortgagekit (pip install mortgagekit), numpy, pandas.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from mortgagekit.cashflows import MortgagePool, pool_cashflows
from mortgagekit.curve import Curve, bootstrap_par_curve
from mortgagekit.mortgage import mortgage_payment
from mortgagekit.prepayment import RefiSCurve
from mortgagekit.pricing import price_cashflows

HERE = Path(__file__).parent
DATA = HERE / "data"
FRED = HERE.parent / "data"
OUT = HERE / "out"
DEFAULT_TAPE = Path.home() / ".cache" / "mortgagekit" / "fannie_2000Q1_prefix.csv"

# Field positions in the pipe-delimited tape (a leading delimiter makes field 0
# empty); verified against records of the file itself.
F = dict(id=1, period=2, rate=7, orig_upb=9, cur_upb=11, term=12, age=15, product=34,
         zb_code=43, removal_upb=45)
SERVICING = 0.005            # WAC minus net coupon
BUCKETS = [7.5, 8.0, 8.5]    # coupon buckets with enough loans in 2000Q1
MIN_LOANS = 150              # stop following a pool below this many loans
TENORS = {"DGS3MO": 0.25, "DGS1": 1, "DGS2": 2, "DGS5": 5, "DGS10": 10, "DGS20": 20, "DGS30": 30}
HEDGES = (2, 5, 10)


# ---------------------------------------------------------------- tape -> pools
def scheduled_balance(upb: float, rate: float, term: int, age: int) -> float:
    """Balance after `age` scheduled payments (the tape masks UPB in the first months)."""
    r = rate / 1200.0
    if r == 0:
        return upb * (1 - age / term)
    g = (1 + r) ** term
    return upb * (g - (1 + r) ** age) / (g - 1)


def load_tape(path: Path) -> pd.DataFrame:
    cols = list(F.values())
    df = pd.read_csv(path, sep="|", header=None, usecols=cols, dtype=str, on_bad_lines="skip")
    df.columns = list(F.keys())
    df = df[(df.term == "360") & (df["product"] == "FRM")].copy()
    last = df.id.iloc[-1]                   # a prefix cuts its last loan mid-history
    df = df[df.id != last]
    df["date"] = pd.to_datetime(df.period.str[2:] + "-" + df.period.str[:2] + "-01")
    for c in ("rate", "orig_upb", "cur_upb", "removal_upb"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["age"] = pd.to_numeric(df.age, errors="coerce").fillna(0).astype(int)
    sched = [scheduled_balance(u, r, 360, a) for u, r, a in zip(df.orig_upb, df.rate, df.age)]
    df["bal"] = np.where(df.cur_upb > 0, df.cur_upb, sched)
    ended = df.zb_code.notna()
    df.loc[ended, "bal"] = 0.0
    return df


def build_pools(df: pd.DataFrame) -> dict[float, pd.DataFrame]:
    first = df.groupby("id").date.min()
    start = first.max()                     # every loan of the quarter is in the pool
    df = df[df.date >= start]
    rate0 = df.groupby("id").rate.first()
    pools = {}
    for c in BUCKETS:
        ids = rate0.index[(rate0 >= c - 0.25) & (rate0 < c + 0.25)]
        d = df[df.id.isin(ids)]
        g = d.groupby("date")
        m = pd.DataFrame({
            "balance": g.bal.sum(),
            "removed": g.removal_upb.sum(),
            "loans": g.apply(lambda x: int((x.bal > 0).sum()), include_groups=False),
            "wac": g.apply(lambda x: np.average(x.rate, weights=x.bal) if x.bal.sum() > 0 else np.nan,
                           include_groups=False) / 100.0,
            "age": g.apply(lambda x: np.average(x.age, weights=x.bal) if x.bal.sum() > 0 else np.nan,
                           include_groups=False),
        })
        m = m[m.loans >= MIN_LOANS]
        m["principal"] = (m.balance.shift(1) - m.balance)    # everything returned, at par
        pools[c] = m
    return pools


# ------------------------------------------------------------- market data
def month_end(series: str, folder: Path) -> pd.Series:
    s = pd.read_csv(folder / f"{series}.csv", parse_dates=["observation_date"])
    s[series] = pd.to_numeric(s[series], errors="coerce")
    s = s.dropna().set_index("observation_date")[series]
    s = s.resample("MS").last()                 # last quote of the month, dated to its first day
    return s / 100.0


def market() -> pd.DataFrame:
    cols = {k: month_end(k, DATA if k != "DGS10" else FRED) for k in TENORS}
    cols["MORTGAGE30US"] = month_end("MORTGAGE30US", FRED)
    return pd.DataFrame(cols)


def zero_curve(row: pd.Series) -> Curve:
    quotes = [(t, row[k]) for k, t in TENORS.items() if pd.notna(row[k])]
    return bootstrap_par_curve(quotes)


def par_bond_value(curve: Curve, coupon: float, maturity: float) -> float:
    """Dirty value per 1 face of a semiannual bond with `maturity` years left."""
    n = math.ceil(maturity * 2 - 1e-9)
    times = [maturity - 0.5 * i for i in range(n)][::-1]
    v = sum(coupon / 2 * curve.discount_factor(t) for t in times if t > 1e-9)
    return v + curve.discount_factor(maturity)


# -------------------------------------------------------------- valuation
def mark(curve: Curve, wac: float, age: int, mortgage_rate: float, spread: float,
         shift: float = 0.0) -> float:
    """Model value per 1 of balance; `shift` moves curve and mortgage rate together."""
    pool = MortgagePool(balance=1.0, wac=wac, wam=360 - age, net_coupon=wac - SERVICING, age=age)
    model = RefiSCurve(wac=wac, mortgage_rate=mortgage_rate)
    flows = pool_cashflows(pool, model, rate_shift=shift)
    return price_cashflows(flows, curve.shifted(shift * 1e4), spread)


def solve_spread(curve, wac, age, mrate) -> float:
    lo, hi = -0.05, 0.10
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mark(curve, wac, age, mrate, mid) > 1.0 else (lo, mid)
    return (lo + hi) / 2


def returns(pool: pd.DataFrame, mkt: pd.DataFrame, coupon: float) -> pd.DataFrame:
    pool = pool.join(mkt, how="inner")
    curves = {d: zero_curve(r) for d, r in pool.iterrows()}
    d0 = pool.index[0]
    spread = solve_spread(curves[d0], pool.wac.iloc[0], int(round(pool.age.iloc[0])),
                          pool.MORTGAGE30US.iloc[0])
    rows = []
    prev = None
    for d, r in pool.iterrows():
        cv = curves[d]
        wac, age, mr = r.wac, int(round(r.age)), r.MORTGAGE30US
        v = mark(cv, wac, age, mr, spread)
        up, dn = mark(cv, wac, age, mr, spread, 0.0025), mark(cv, wac, age, mr, spread, -0.0025)
        eff_dur = (dn - up) / (2 * v * 0.0025)
        if prev is not None:
            p = prev
            interest = p["balance"] * (p["wac"] - SERVICING) / 12
            pool_ret = (interest + r.principal + v * r.balance) / (p["mark"] * p["balance"]) - 1
            rf = p["DGS3MO"] / 12
            row = dict(date=d, coupon=coupon, pool=pool_ret - rf, balance=r.balance, loans=r.loans,
                       wac=wac, age=age, mark=v, eff_dur=p["eff_dur"],
                       cpr=1 - (1 - r.principal / p["balance"]) ** 12,
                       model_cpr=RefiSCurve(wac=p["wac"], mortgage_rate=p["MORTGAGE30US"]).cpr(age),
                       mortgage_rate=mr, spread=spread)
            for n in HEDGES:
                y0 = p[f"DGS{n}"]
                row[f"h{n}"] = par_bond_value(cv, y0, n - 1 / 12) - 1 - rf
                # duration of the hedge bond at t-1, for the model DV01 hedge
                row[f"dur{n}"] = p[f"dur{n}"]
            rows.append(row)
        prev = dict(balance=r.balance, wac=wac, mark=v, eff_dur=eff_dur, MORTGAGE30US=mr,
                    DGS3MO=r.DGS3MO, **{f"DGS{n}": r[f"DGS{n}"] for n in HEDGES},
                    **{f"dur{n}": (par_bond_value(cv.shifted(-25), r[f"DGS{n}"], n)
                                   - par_bond_value(cv.shifted(25), r[f"DGS{n}"], n)) / 0.005
                       for n in HEDGES})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tape", type=Path, default=DEFAULT_TAPE)
    ap.add_argument("--quarter", default="2000Q1")
    a = ap.parse_args()
    df = load_tape(a.tape)
    pools = build_pools(df)
    mkt = market()
    out = pd.concat([returns(p, mkt, c) for c, p in pools.items()], ignore_index=True)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"returns_{a.quarter}.csv"
    out.to_csv(path, index=False)
    for c, g in out.groupby("coupon"):
        print(f"coupon {c}: {g.date.min().date()} to {g.date.max().date()} ({len(g)} months), "
              f"loans {int(g.loans.iloc[0])} -> {int(g.loans.iloc[-1])}, spread {g.spread.iloc[0]*1e4:.0f} bp, "
              f"pool excess return sd {g.pool.std()*1e4:.0f} bp/month, mean CPR {g.cpr.mean():.1%} "
              f"(model {g.model_cpr.mean():.1%})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

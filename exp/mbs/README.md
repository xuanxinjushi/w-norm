# MBS hedging test on Fannie Mae's public loan-level data

Does a hedge chosen by minimising the W-Norm of the hedge error beat one chosen
by least squares? This folder builds hedge errors for agency pass-through
pools from public data and compares the two out of sample.

```bash
python exp/mbs/build.py        # tape -> coupon pools -> monthly excess returns
python exp/mbs/hedge_test.py   # rolling hedges: none, model DV01, OLS, EWLS, W-Norm
```

Both scripts need `mortgagekit` (the companion library of *Mortgage Markets
in the Age of AI*, `pip install mortgagekit`), numpy, pandas,
scipy and statsmodels.

## Data

* **Loans:** Fannie Mae Single-Family Loan Performance data. By default,
  `build.py` reads the 200 MB prefix of the 2000Q1 acquisition file that
  `mortgagekit.tape` caches under `~/.cache/mortgagekit/`.
  * For a real test, download whole quarters from Fannie Mae's Data Dynamics
    site (free registration). Then run
    `build.py --tape <file> --quarter <YYYYQn>` for each quarter, and
    `hedge_test.py --quarter <YYYYQn>`.
  * The tape and everything derived from it (`out/`) stay out of git, under
    Fannie Mae's terms of use.
* **Rates:** FRED month-end Treasury par yields (`data/DGS*.csv`, plus
  `../data/DGS10.csv`) and the PMMS 30-year rate (`../data/MORTGAGE30US.csv`).

## What the numbers are

* **Pools:** 30-year fixed-rate loans of one acquisition quarter, bucketed by
  note rate (7.5, 8.0, 8.5). Each bucket is followed as a pass-through:
  * interest is paid at WAC − 50 bp;
  * all principal is returned at par, credit terminations included.
* **Marks:** mortgagekit's `RefiSCurve` on the bootstrapped Treasury curve,
  plus a constant spread that sets the first month to par.
  * The model has no burnout. That error is deliberate: it makes the hedge
    error path-dependent, which is the case the W-Norm was designed for.
* **Hedge error:** the pool's excess return minus a constant, minus hedge
  ratios times the excess returns of 2-, 5- and 10-year par Treasuries.
  * The hedge is fitted on the previous L months and applied to the next
    month.

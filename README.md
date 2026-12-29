# The W-Norm: code and data

Companion code for *The W-Norm: A Causal Peak-Memory Norm with a Sharp
Admissibility Boundary* by Fuheng Wu.

For a sequence $x$ with running memory $m_t=\max(|x_t|,\,q\,m_{t-1})$, $m_0=0$,

$$\|x\|_{\mathsf W(q,\kappa)}^2=\sum_t |x_t|^2+2\kappa\sum_{t\ge2}|x_t|\,m_{t-1}.$$

This is a norm on $\ell^2$ if and only if $0\le\kappa\le\kappa_*(q)$, where
$\kappa_*(q)=1/2$ for $q\le1/\sqrt2$ and $\kappa_*(q)=q\sqrt{1-q^2}$ for $q>1/\sqrt2$.

## Run

```bash
pip install -r requirements.txt
python w_norm_verify.py          # numerical checks of the theorems (not a proof)
python exp/get_data.py           # mortgage rate from FRED
python exp/w_norm_empirical.py   # Section 6.2: Table 2 and Figure 2
```

The hedging test of Section 6.3 (Table 3) needs a loan file from Fannie Mae;
see [exp/mbs/README.md](exp/mbs/README.md).

## Data

- **Treasury yields** (`DGS*.csv`, `WGS10YR.csv`): Board of Governors of the
  Federal Reserve System, H.15, retrieved from FRED, Federal Reserve Bank of St. Louis.
- **Mortgage rate** (`MORTGAGE30US`): Freddie Mac, Primary Mortgage Market
  Survey. Downloaded by `exp/get_data.py`, not included here.
- **Loans:** Fannie Mae Single-Family Loan Performance Data. Not included;
  Fannie Mae's terms of use apply.

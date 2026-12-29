"""Download the Freddie Mac 30-year mortgage rate from FRED into exp/data/.

The Primary Mortgage Market Survey is Freddie Mac's, so the series is not
redistributed here. The end date is the one used in the paper. No API key is needed.

    python exp/get_data.py
"""
from pathlib import Path
from urllib.request import urlopen

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=MORTGAGE30US&coed=2026-12-17"
out = Path(__file__).parent / "data" / "MORTGAGE30US.csv"
with urlopen(URL, timeout=60) as r:
    out.write_bytes(r.read())
print("Saved", out)

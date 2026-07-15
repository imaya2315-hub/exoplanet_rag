"""
fetch_data.py
--------------
Pulls exoplanet records from the NASA Exoplanet Archive's Table Access
Protocol (TAP) service, with graceful degradation to a bundled offline
sample if the network call fails (no internet, rate-limited, archive
down, etc).

Live query hits the `pscomppars` (Planetary Systems Composite Parameters)
table -- one settled row per confirmed planet, which is the right table
for this kind of lookup (vs. `ps`, which has one row per *reference*).

Run directly to (re)build data/exoplanets.csv:
    python src/fetch_data.py
"""

import csv
import io
import os
import sys
import urllib.parse
import urllib.request

TAP_BASE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

COLUMNS = [
    "pl_name", "hostname", "disc_year", "discoverymethod", "disc_facility",
    "pl_rade", "pl_bmasse", "pl_orbper", "st_spectype", "st_teff", "sy_dist",
]

ADQL_QUERY = f"select {','.join(COLUMNS)} from pscomppars"

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(THIS_DIR), "data")
SAMPLE_CSV = os.path.join(DATA_DIR, "exoplanets_sample.csv")
LIVE_CSV = os.path.join(DATA_DIR, "exoplanets.csv")


def fetch_live(timeout=20):
    """Attempt to pull the full confirmed-planet table from the archive.

    Returns the raw CSV text on success, or raises on any failure so the
    caller can fall back to the bundled sample.
    """
    params = {"query": ADQL_QUERY, "format": "csv"}
    url = TAP_BASE + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "exoplanet-rag/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    # Sanity check: TAP returns an error message body (not real CSV) on failure
    reader = csv.reader(io.StringIO(raw))
    header = next(reader)
    if "pl_name" not in header:
        raise ValueError(f"Unexpected response from TAP service: {raw[:200]}")
    return raw


def load_dataset():
    """Returns a list of dicts, one per planet. Tries live data first,
    falls back to the bundled offline sample (curated from published,
    real exoplanet parameters) if the archive can't be reached.
    """
    try:
        raw = fetch_live()
        with open(LIVE_CSV, "w", encoding="utf-8") as f:
            f.write(raw)
        source_path = LIVE_CSV
        source = "live NASA Exoplanet Archive TAP query"
    except Exception as exc:
        print(f"[fetch_data] Live TAP query unavailable ({exc}); "
              f"falling back to bundled offline sample.", file=sys.stderr)
        source_path = SAMPLE_CSV
        source = "bundled offline sample (data/exoplanets_sample.csv)"

    with open(source_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print(f"[fetch_data] Loaded {len(rows)} planets from {source}.", file=sys.stderr)
    return rows


if __name__ == "__main__":
    records = load_dataset()
    print(f"Loaded {len(records)} planet records.")
    if records:
        print("Example record:", records[0])

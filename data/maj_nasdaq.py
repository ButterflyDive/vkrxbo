"""Refresh data/companies.csv with the current NASDAQ-100 constituents."""

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

URL = "https://en.wikipedia.org/wiki/NASDAQ-100"
OUT = Path(__file__).resolve().parent / "companies.csv"
REQUIRED = {"Ticker", "Company"}


def _pick_constituents_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Return the constituents table by its columns."""
    for df in tables:
        cols = {str(c).strip() for c in df.columns}
        if REQUIRED.issubset(cols):
            return df
    raise ValueError(f"No table on {URL} exposes the columns {sorted(REQUIRED)}.")


def fetch_nasdaq_companies() -> pd.DataFrame:
    """Download the constituents table and write data/companies.csv."""
    response = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()

    df = _pick_constituents_table(pd.read_html(StringIO(response.text)))
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"ICB Industry": "Industry", "ICB Sector": "Sector"})

    for col in ("Industry", "Sector"):
        if col not in df.columns:
            df[col] = pd.NA

    df = df[["Ticker", "Company", "Industry", "Sector"]].dropna(subset=["Ticker"])
    df["Ticker"] = df["Ticker"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates(subset=["Ticker"]).reset_index(drop=True)

    df.to_csv(OUT, sep=";", index=False)
    print(f"{OUT} updated — {len(df)} constituents.")
    return df


if __name__ == "__main__":
    fetch_nasdaq_companies()

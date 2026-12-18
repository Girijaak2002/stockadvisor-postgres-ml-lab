"""Shape approved historical CSV exports into two date-ordered lab batches."""
import argparse
from pathlib import Path

import pandas as pd

from generate import FIELDS


def read_normalised_dates(path, columns):
    rows = pd.read_csv(path, usecols=columns, dtype={"symbol":"string"})
    rows["trade_date"] = pd.to_datetime(rows["trade_date"], format="%Y-%m-%d", errors="raise")
    if rows["trade_date"].isna().any():
        raise ValueError(f"{path}: dates cannot be blank.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=Path, required=True, help="CSV: symbol,trade_date,open,high,low,close,volume")
    parser.add_argument("--benchmark", type=Path, required=True, help="CSV: trade_date,benchmark_close")
    parser.add_argument("--universe", type=Path, required=True, help="CSV: symbol,sector")
    parser.add_argument("--start", required=True, help="First eligible session, YYYY-MM-DD")
    parser.add_argument("--train-sessions", type=int, default=1000)
    parser.add_argument("--score-sessions", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("data/approved"))
    args = parser.parse_args()
    if min(args.train_sessions, args.score_sessions) <= 0:
        parser.error("Both session counts must be positive.")
    try:
        bars = read_normalised_dates(args.bars,["symbol","trade_date","open","high","low","close","volume"])
        index = read_normalised_dates(args.benchmark,["trade_date","benchmark_close"])
        index = index[index["trade_date"] >= pd.Timestamp(args.start)].sort_values("trade_date")
        index = index.head(args.train_sessions + args.score_sessions)
        if len(index) < args.train_sessions + args.score_sessions or index["trade_date"].duplicated().any():
            raise ValueError("Provide enough distinct benchmark sessions from the chosen start date.")
        universe = pd.read_csv(args.universe,usecols=["symbol","sector"],dtype={"symbol":"string"})
        for data in (bars, universe):
            data["symbol"] = data["symbol"].str.strip().str.upper()
        if universe.empty or universe["symbol"].fillna("").eq("").any() or universe["symbol"].duplicated().any():
            raise ValueError("The universe must list distinct, nonempty symbols.")
        selected = bars.merge(index,on="trade_date",validate="many_to_one").merge(universe,on="symbol",validate="many_to_one")
        keys = ["trade_date","symbol"]
        expected = len(index) * len(universe)
        if selected.duplicated(keys).any() or len(selected) != expected:
            raise ValueError(f"Expected {expected:,} unique date-symbol bars, received {len(selected):,}. Investigate missing sessions and duplicates in the approved export.")
        selected = selected.sort_values(keys)
        split_date = index.iloc[args.train_sessions]["trade_date"]
        args.out.mkdir(parents=True, exist_ok=True)
        for name, rows in [("train",selected[selected["trade_date"] < split_date]),
                           ("score",selected[selected["trade_date"] >= split_date])]:
            path = args.out / (name + ".csv")
            rows[list(FIELDS)].to_csv(path,index=False,date_format="%Y-%m-%d")
            print(f"{path}: {len(rows):,} rows, {rows['trade_date'].min().date()} to {rows['trade_date'].max().date()}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1,f"Collection error: {error}\n")


if __name__ == "__main__":
    main()

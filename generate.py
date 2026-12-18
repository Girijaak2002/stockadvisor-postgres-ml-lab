"""Generate two non-overlapping synthetic OHLCV batches and a matching benchmark."""
import argparse
import csv
import json
from datetime import date, timedelta
from pathlib import Path
from random import Random

FIELDS = ("symbol", "trade_date", "sector", "open", "high", "low", "close", "volume", "benchmark_close")
SECTORS = ("Technology", "Finance", "Healthcare", "Industrials", "Consumer")


def generate_rows(symbols, sessions, seed):
    rng = Random(seed)
    last_price = [50 + rng.random() * 150 for _ in range(symbols)]
    drift = [rng.uniform(-0.00015, 0.0006) for _ in range(symbols)]
    beta = [rng.uniform(0.55, 1.45) for _ in range(symbols)]
    benchmark = 10_000.0
    day = date(2016, 1, 4)
    for _ in range(sessions):
        while day.weekday() > 4:
            day += timedelta(days=1)
        market = rng.gauss(0.00025, 0.008)
        benchmark *= 1 + market
        sector_moves = [rng.gauss(0, 0.0035) for _ in SECTORS]
        rows = []
        for i, prev in enumerate(last_price):
            sector_index = i % len(SECTORS)
            open_price = prev * (1 + rng.gauss(0, 0.003))
            daily_return = drift[i] + beta[i] * market + sector_moves[sector_index] + rng.gauss(0, 0.009)
            close = prev * (1 + daily_return)
            high = max(open_price, close) * (1 + rng.uniform(0.001, 0.018))
            low = min(open_price, close) * (1 - rng.uniform(0.001, 0.018))
            last_price[i] = close
            rows.append(dict(zip(FIELDS, (
                f"DEMO{i + 1:03d}", day.isoformat(), SECTORS[sector_index],
                round(open_price, 4), round(high, 4), round(low, 4), round(close, 4),
                rng.randint(70000, 2_500_000), round(benchmark, 4),
            ))))
        yield rows
        day += timedelta(days=1)


def write_batch(path, rows, fmt):
    with path.open("w", encoding="utf-8", newline="") as target:
        if fmt == "csv":
            writer = csv.DictWriter(target, FIELDS)
            writer.writeheader()
            for session in rows:
                writer.writerows(session)
        else:
            for session in rows:
                for row in session:
                    target.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", type=int, default=100)
    parser.add_argument("--train-sessions", type=int, default=1000)
    parser.add_argument("--score-sessions", type=int, default=1000)
    parser.add_argument("--score-format", choices=("csv", "jsonl"), default="jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    if min(args.symbols, args.train_sessions, args.score_sessions) < 1:
        parser.error("Symbols and session counts must be positive.")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = generate_rows(args.symbols, args.train_sessions + args.score_sessions, args.seed)
    from itertools import islice
    train_file = args.out / "train.csv"
    score_file = args.out / f"score.{args.score_format}"
    write_batch(train_file, islice(rows, args.train_sessions), "csv")
    write_batch(score_file, rows, args.score_format)
    print(f"{train_file}: {args.symbols * args.train_sessions:,} rows")
    print(f"{score_file}: {args.symbols * args.score_sessions:,} later rows")


if __name__ == "__main__":
    main()

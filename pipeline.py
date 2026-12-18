"""Load, prepare, train and score the StockAdvisor local PostgreSQL lab."""
import argparse
import csv
import hashlib
from getpass import getpass
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pandas as pd
import psycopg2
from psycopg2 import sql

from generate import FIELDS
from model import HORIZONS, FEATURES, LABELS, ENDS, build_features, evaluate, fit_ridge, predict, rmse, split_windows, summaries

LOCK_ID = 342100
FEATURE_COLS = ("batch", "symbol", "trade_date", *FEATURES, *LABELS, *ENDS)
PRICE_FIELDS = ("open", "high", "low", "close", "volume", "benchmark_close")
CLEAN_FIELDS = ("batch", "symbol", "trade_date", "sector", *PRICE_FIELDS)
PRED_FIELDS = ("model_version", "as_of_date", "horizon", "symbol", "sector", "predicted_excess_return", "rank", "risk_band")


def connect():
    options = dict(
        host=os.environ.get("PGHOST", "localhost"),
        port=os.environ.get("PGPORT", "5432"),
        dbname=os.environ.get("PGDATABASE", "stockadvisor_lab"),
        connect_timeout=5,
    )
    try:
        return psycopg2.connect(**options)
    except psycopg2.OperationalError as error:
        if not sys.stdin.isatty() or "no password supplied" not in str(error):
            raise
        return psycopg2.connect(**options, password=getpass("PostgreSQL password: "))


def frame(cursor, query, params=()):
    cursor.execute(query, params)
    columns = [column.name for column in cursor.description]
    return pd.DataFrame.from_records(cursor.fetchall(), columns=columns)


def copy_rows(cursor, schema, table, columns, rows):
    statement = sql.SQL("COPY {}.{} ({}) FROM STDIN WITH (FORMAT CSV)").format(
        sql.Identifier(schema), sql.Identifier(table),
        sql.SQL(",").join(map(sql.Identifier, columns)),
    )
    with TemporaryFile(mode="w+", encoding="utf-8", newline="") as buffer:
        writer = csv.writer(buffer)
        count = 0
        for row in rows:
            writer.writerow(cell(value) for value in row)
            count += 1
        buffer.seek(0)
        cursor.copy_expert(statement.as_string(cursor), buffer)
    return count


def cell(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    return value


def input_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(source)
            names = reader.fieldnames or []
            if not set(FIELDS).issubset(names) or len(names) != len(set(names)):
                raise ValueError(f"CSV needs unique headers including: {', '.join(FIELDS)}")
            yield from reader
        elif path.suffix.lower() in {".jsonl", ".ndjson"}:
            for line in source:
                if line.strip():
                    yield json.loads(line)
        elif path.suffix.lower() == ".json":
            records = json.load(source)
            if not isinstance(records, list):
                raise ValueError("A .json file must contain an array of objects. Use .jsonl for one object per line.")
            yield from records
        else:
            raise ValueError("Use .csv, .jsonl, .ndjson or .json.")


def raw_rows(path, batch):
    for i, row in enumerate(input_rows(path), 1):
        if not isinstance(row, dict) or None in row:
            raise ValueError(f"Invalid record shape at row {i}. Check CSV delimiters or JSON object structure.")
        yield batch, i, *(str(row[key]) if row.get(key) is not None else None for key in FIELDS)


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load(cursor, args):
    digest = checksum(args.file)
    cursor.execute('SELECT sha256, row_count FROM "Raw".batches WHERE batch = %s', (args.batch,))
    existing = cursor.fetchone()
    if existing:
        if existing == (digest, args.expected_rows):
            print(f"{args.batch}: already loaded {existing[1]:,} matching rows.")
            return
        raise ValueError(f"{args.batch} already contains another file. Use a separate lab database for a different dataset.")
    cursor.execute('INSERT INTO "Raw".batches(batch,filename,sha256,row_count) VALUES (%s,%s,%s,%s)',
                   (args.batch,args.file.name,digest,args.expected_rows))
    count = copy_rows(cursor, "Raw", "bars", ("batch", "line_no", *FIELDS), raw_rows(args.file,args.batch))
    if count != args.expected_rows or checksum(args.file) != digest:
        raise ValueError(f"Expected {args.expected_rows:,}, read {count:,}, or the file changed during loading. Transaction rolled back.")
    print(f"{args.batch}: {count:,} rows loaded into \"Raw\".bars.")


def inspect_raw(cursor, args):
    raw = frame(cursor, 'SELECT * FROM "Raw".bars WHERE batch = %s ORDER BY line_no', (args.batch,))
    if raw.empty:
        raise ValueError(f"Load the {args.batch} batch first.")
    print(f"{len(raw):,} rows and {len(raw.columns)} columns")
    print(raw[["symbol", "trade_date", "close", "volume"]].head().to_string(index=False))
    print("Missing or blank values by source column")
    print(raw[list(FIELDS)].apply(lambda column: column.fillna("").str.strip().eq("").sum()).to_string())
    print("Repeated source keys:", raw.duplicated(["symbol", "trade_date"]).sum())


def clean(raw):
    bars = raw.copy()
    bars["symbol"] = bars["symbol"].astype("string").str.strip().str.upper()
    bars["sector"] = bars["sector"].astype("string").str.strip().replace("", pd.NA).fillna("Unknown")
    bars["trade_date"] = pd.to_datetime(bars["trade_date"], format="%Y-%m-%d", errors="coerce")
    for column in PRICE_FIELDS:
        bars[column] = pd.to_numeric(bars[column], errors="coerce").astype(float)
    symbol_ok = bars["symbol"].str.fullmatch(r"[A-Z0-9^][A-Z0-9.^&_-]{0,29}").fillna(False)
    key_ok = symbol_ok & bars["trade_date"].notna()
    numeric = np.isfinite(bars[list(PRICE_FIELDS)]).all(axis=1)
    positive = bars[["open","high","low","close","benchmark_close"]].gt(0).all(axis=1)
    volume = bars["volume"].ge(0) & bars["volume"].lt(2**63) & bars["volume"].eq(bars["volume"].round())
    bounds = bars["low"].le(bars[["open","close"]].min(axis=1)) & bars["high"].ge(bars[["open","close"]].max(axis=1))
    duplicate = bars.duplicated(["symbol","trade_date"], keep=False) & key_ok
    candidate = key_ok & numeric & positive & volume & bounds & ~duplicate
    conflicts = bars.loc[candidate].groupby("trade_date")["benchmark_close"].nunique()
    conflict_dates = conflicts[conflicts.gt(1)].index
    checks = pd.DataFrame({"bad_key":~key_ok,"invalid_ohlcv_or_benchmark":~(numeric & positive & volume & bounds),
                           "duplicate_key":duplicate,"conflicting_benchmark":bars["trade_date"].isin(conflict_dates)})
    bad = checks.any(axis=1)
    rejected = raw.loc[bad, ["batch","line_no"]].copy()
    rejected["reason"] = checks.loc[bad].apply(lambda row: ", ".join(row.index[row]), axis=1) if bad.any() else pd.Series(dtype=str)
    accepted = bars.loc[~bad,list(CLEAN_FIELDS)].copy()
    if not accepted.empty:
        accepted["volume"] = accepted["volume"].astype("int64")
    return accepted, rejected


def prepared_bars(cursor, batch):
    data = frame(cursor,"SELECT * FROM cleaned.bars WHERE batch = %s", (batch,))
    data["trade_date"] = pd.to_datetime(data["trade_date"])
    return data


def prepare(cursor, args):
    raw = frame(cursor, 'SELECT * FROM "Raw".bars WHERE batch = %s ORDER BY line_no', (args.batch,))
    if raw.empty:
        raise ValueError(f"Load the {args.batch} batch first.")
    bars,rejected = clean(raw)
    if len(bars) + len(rejected) != len(raw) or bars.empty:
        raise ValueError("Cleaning produced no usable rows or the counts did not reconcile.")
    context = bars
    if args.batch == "score":
        history = prepared_bars(cursor, "train")
        if history.empty or bars["trade_date"].min() <= history["trade_date"].max():
            raise ValueError("Prepare training first. Every scoring date must be later than all training dates.")
        context = pd.concat([history[list(CLEAN_FIELDS)],bars], ignore_index=True)
    features = build_features(context,args.batch)
    if len(features) != len(bars):
        raise ValueError("Feature rows no longer match cleaned bars.")
    cursor.execute("DELETE FROM cleaned.features WHERE batch = %s", (args.batch,))
    cursor.execute("DELETE FROM cleaned.bars WHERE batch = %s", (args.batch,))
    cursor.execute("DELETE FROM cleaned.rejections WHERE batch = %s", (args.batch,))
    copy_rows(cursor,"cleaned","bars",CLEAN_FIELDS,bars.itertuples(index=False,name=None))
    copy_rows(cursor,"cleaned","features",FEATURE_COLS,features.itertuples(index=False,name=None))
    copy_rows(cursor,"cleaned","rejections",("batch","line_no","reason"),rejected.itertuples(index=False,name=None))
    ready = len(features.dropna(subset=list(FEATURES)))
    print(f"{args.batch}: {len(raw):,} raw = {len(bars):,} clean + {len(rejected):,} rejected. {ready:,} feature-ready rows.")


def info(cursor):
    cursor.execute("SELECT current_database(), current_user, inet_server_port(), version()")
    row = cursor.fetchone()
    print(f"Connected to {row[0]} as {row[1]} via {f'TCP port {row[2]}' if row[2] else 'Unix socket'}.")
    print(row[3])


def training_sha(cursor):
    cursor.execute('SELECT sha256 FROM "Raw".batches WHERE batch = %s', ("train",))
    row = cursor.fetchone()
    if not row:
        raise ValueError("Load training data first.")
    return row[0]


def get_features(cursor,batch):
    data = frame(cursor,"SELECT * FROM cleaned.features WHERE batch = %s ORDER BY trade_date, symbol", (batch,))
    if data.empty:
        raise ValueError(f"Prepare {batch} data first.")
    for key in ("trade_date", *ENDS):
        data[key] = pd.to_datetime(data[key])
    return data


def print_analysis(cursor,args):
    data = get_features(cursor,args.batch)
    if args.batch == "train":
        data, _, _ = split_windows(data,args.horizon)
        print(f"Training-window feature analysis for {args.horizon}.")
    else:
        print("Scoring feature diagnostics. Do not tune the frozen model from this output.")
    report = summaries(data)
    print("Rows:",len(data))
    print("Missing / unusable features:",report["missing"])
    print(pd.DataFrame(report["statistics"]).round(4).to_string())
    print("Spearman feature correlations")
    print(pd.DataFrame(report["feature_rank_correlation"]).round(3).to_string())


def window_summary(data):
    return {"first":data["trade_date"].min().date().isoformat(),
            "last":data["trade_date"].max().date().isoformat(),"rows":len(data)}


def train(cursor,args):
    data = get_features(cursor,"train")
    bundle = {"format":1,"features":list(FEATURES),"horizons":HORIZONS,"train_sha":training_sha(cursor),
              "last_train_input_date":data["trade_date"].max().date().isoformat(),"models":{}}
    for name in HORIZONS:
        label = f"y_{name}"
        dev,validation,locked = split_windows(data,name)
        candidates = [fit_ridge(dev,label,alpha) for alpha in (1.0,10.0,100.0,1000.0)]
        errors = [rmse(validation[label],predict(validation,model)) for model in candidates]
        winner = candidates[int(np.argmin(errors))]
        bundle["models"][name] = {**winner,
            "split":{key:window_summary(part) for key,part in (("train",dev),("validation",validation),("test",locked))},
            "validation_rmse":{str(model["alpha"]):score for model,score in zip(candidates,errors)},
            "locked_test":evaluate(locked,label,predict(locked,winner))}
    digest = hashlib.sha256(json.dumps(bundle,sort_keys=True,allow_nan=False).encode()).hexdigest()[:12]
    bundle["model_version"] = f"lab-ridge-{digest}"
    args.model.parent.mkdir(parents=True,exist_ok=True)
    temp = args.model.with_suffix(args.model.suffix + ".tmp")
    temp.write_text(json.dumps(bundle,indent=2,allow_nan=False) + "\n",encoding="utf-8")
    temp.replace(args.model)
    for name,m in bundle["models"].items():
        print(f"{name}: alpha={m['alpha']}, locked-test metrics {m['locked_test']}")
    print(f"Frozen artifact: {args.model} ({bundle['model_version']})")


def score(cursor,args):
    bundle = json.loads(args.model.read_text(encoding="utf-8"))
    if bundle["format"] != 1 or bundle["features"] != list(FEATURES) or bundle["horizons"] != HORIZONS:
        raise ValueError("The saved model contract does not match this feature pipeline.")
    if bundle["train_sha"] != training_sha(cursor):
        raise ValueError("The artifact belongs to a different training file.")
    features = get_features(cursor,"score")
    ready = features.dropna(subset=list(FEATURES)).copy()
    if ready.empty or ready["trade_date"].min() <= pd.Timestamp(bundle["last_train_input_date"]):
        raise ValueError("Scoring requires feature-ready rows strictly after the training input dates.")
    sectors = prepared_bars(cursor,"score")[["symbol","trade_date","sector"]]
    ready = ready.merge(sectors,on=["symbol","trade_date"],validate="one_to_one")
    risk_percentile = ready.groupby("trade_date")["vol_20"].rank(pct=True)
    ready["risk_band"] = np.select([risk_percentile <= 1/3,risk_percentile <= 2/3],["Low","Medium"],default="High")
    version = bundle["model_version"]
    cursor.execute("DELETE FROM cleaned.predictions WHERE model_version = %s",(version,))
    total = 0
    for name in HORIZONS:
        model = bundle["models"][name]
        result = ready.assign(predicted_excess_return=predict(ready,model))
        result = result.sort_values(["trade_date","predicted_excess_return","symbol"],ascending=[True,False,True])
        result["rank"] = result.groupby("trade_date").cumcount()+1
        result = result.rename(columns={"trade_date":"as_of_date"}).assign(model_version=version,horizon=name)
        total += copy_rows(cursor,"cleaned","predictions",PRED_FIELDS,result[list(PRED_FIELDS)].itertuples(index=False,name=None))
    print(f"{len(features):,} scoring rows, {len(ready):,} usable, {len(features)-len(ready):,} skipped.")
    print(f"{total:,} predictions for {version} across {len(HORIZONS)} horizons in cleaned.predictions.")


def profile(cursor,args):
    version = json.loads(args.model.read_text(encoding="utf-8"))["model_version"]
    cursor.execute("""
        SELECT as_of_date, horizon, symbol, sector, risk_band, rank,
               round((100 * predicted_excess_return)::numeric, 2) AS predicted_excess_pp
        FROM cleaned.predictions
        WHERE model_version = %s AND horizon = %s
          AND as_of_date = (SELECT max(as_of_date) FROM cleaned.predictions
                            WHERE model_version = %s AND horizon = %s)
          AND (%s IS NULL OR lower(sector) = lower(%s))
          AND risk_band = ANY(%s)
        ORDER BY rank LIMIT %s
    """,(version,args.horizon,version,args.horizon,args.sector,args.sector,
         {"conservative":["Low"],"moderate":["Low","Medium"],"aggressive":["Low","Medium","High"]}[args.risk],args.top))
    results = cursor.fetchall()
    print(f"{version} | {args.horizon} ({HORIZONS[args.horizon]} trading sessions) | {args.risk}")
    if results:
        print(pd.DataFrame(results,columns=[c.name for c in cursor.description]).to_string(index=False))
    else:
        print("No eligible rows. Check scoring, horizon, sector and risk filters.")
    print("Synthetic research estimates in percentage points versus the benchmark. Educational example.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    commands.add_parser("check-db")
    ingest = commands.add_parser("load")
    ingest.add_argument("batch",choices=["train","score"])
    ingest.add_argument("file",type=Path)
    ingest.add_argument("--expected-rows",type=int,default=100000)
    for name in ("inspect-raw","prepare","analyze"):
        command = commands.add_parser(name)
        command.add_argument("batch",choices=["train","score"])
        if name == "analyze":
            command.add_argument("--horizon",choices=HORIZONS,default="short")
    for name in ("train","score","profile"):
        command = commands.add_parser(name)
        command.add_argument("--model",type=Path,default=Path("artifacts/model.json"))
        if name == "profile":
            command.add_argument("--horizon",choices=HORIZONS,default="short")
            command.add_argument("--risk",choices=["conservative","moderate","aggressive"],default="moderate")
            command.add_argument("--sector")
            command.add_argument("--top",type=int,default=10)
    args = parser.parse_args()
    if getattr(args,"expected_rows",1) < 1 or not 1 <= getattr(args,"top",10) <= 100:
        parser.error("Expected rows must be positive and --top must be between 1 and 100.")
    try:
        connection = connect()
        try:
            with connection, connection.cursor() as cursor:
                if args.command != "check-db":
                    cursor.execute("SELECT pg_advisory_xact_lock(%s)",(LOCK_ID,))
                if args.command == "check-db":
                    info(cursor)
                elif args.command == "analyze":
                    print_analysis(cursor,args)
                else:
                    {"load":load,"inspect-raw":inspect_raw,"prepare":prepare,"train":train,"score":score,"profile":profile}[args.command](cursor,args)
        finally:
            connection.close()
    except (OSError, ValueError, KeyError, psycopg2.Error) as error:
        parser.exit(1,f"Lab error: {error}\n")


if __name__ == "__main__":
    main()

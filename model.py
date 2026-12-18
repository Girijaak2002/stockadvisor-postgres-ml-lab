"""Point-in-time stock features and a small, inspectable Ridge model."""
import numpy as np
import pandas as pd

HORIZONS = {"short": 20, "mid": 126, "long": 252}
FEATURES = ("ret_5", "ret_20", "rel_ret_20", "vol_20", "close_sma_60", "volume_ratio_20")
LABELS = tuple(f"y_{name}" for name in HORIZONS)
ENDS = tuple(f"end_{name}" for name in HORIZONS)


def build_features(bars, batch):
    # Lab calendar comes from the observed benchmark series. An approved real
    # dataset should supply its official session calendar separately.
    benchmark = bars.groupby("trade_date", sort=True)["benchmark_close"].first()
    calendar = benchmark.index
    market_20 = benchmark.pct_change(20, fill_method=None)
    label_ends = {name:pd.Series(calendar, index=calendar).shift(-n) for name, n in HORIZONS.items()}
    market_future = {name:benchmark.shift(-n) / benchmark.shift(-1) - 1 for name, n in HORIZONS.items()}
    groups = []
    for symbol, group in bars.groupby("symbol"):
        indexed = group.set_index("trade_date").sort_index()
        close = indexed["close"].reindex(calendar)
        volume = indexed["volume"].reindex(calendar)
        ret_20 = close.pct_change(20, fill_method=None)
        result = pd.DataFrame({
            "ret_5":close.pct_change(5, fill_method=None),
            "ret_20":ret_20,
            "rel_ret_20":ret_20 - market_20,
            "vol_20":close.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252),
            "close_sma_60":close / close.rolling(60).mean() - 1,
            "volume_ratio_20":volume / volume.rolling(20).mean().replace(0, np.nan),
        }, index=calendar)
        # A 60-session price window with a missing bar is ineligible.
        result[list(FEATURES)] = result[list(FEATURES)].where(close.rolling(60).count().eq(60), axis=0)
        for name, n in HORIZONS.items():
            if batch == "train":
                result[f"y_{name}"] = close.shift(-n) / close.shift(-1) - 1 - market_future[name]
                result[f"end_{name}"] = label_ends[name]
            else:
                result[f"y_{name}"] = np.nan
                result[f"end_{name}"] = pd.NaT
        target_dates = indexed.index[indexed["batch"].eq(batch)]
        result = result.loc[target_dates]
        if not result.empty:
            groups.append(result.assign(batch=batch, symbol=symbol).reset_index())
    columns = ["batch", "symbol", "trade_date", *FEATURES, *LABELS, *ENDS]
    return pd.concat(groups, ignore_index=True)[columns].replace([np.inf, -np.inf], np.nan)


def split_windows(frame, name):
    horizon = HORIZONS[name]
    eligible = frame.dropna(subset=[*FEATURES, f"y_{name}", f"end_{name}"])
    dates = pd.Index(eligible["trade_date"].unique()).sort_values()
    usable = len(dates) - 2 * horizon
    if usable < 60:
        raise ValueError(f"{name}: insufficient labelled sessions for two {horizon}-session gaps. Generate a longer training history.")
    n_train = int(usable * 0.60)
    n_validation = int(usable * 0.20)
    start_validation = n_train + horizon
    stop_validation = start_validation + n_validation
    train = eligible[eligible["trade_date"].isin(dates[:n_train])]
    validation = eligible[eligible["trade_date"].isin(dates[start_validation:stop_validation])]
    locked = eligible[eligible["trade_date"].isin(dates[stop_validation + horizon:])]
    if train[f"end_{name}"].max() >= validation["trade_date"].min() or validation[f"end_{name}"].max() >= locked["trade_date"].min():
        raise ValueError("The forward label windows cross a split boundary.")
    return train, validation, locked


def fit_ridge(train, label, alpha):
    x = train[list(FEATURES)].to_numpy(float)
    y = train[label].to_numpy(float)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - mean) / scale
    center = float(y.mean())
    coefficients = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - center))
    return {"alpha":alpha, "mean":mean.tolist(), "scale":scale.tolist(),
            "weights":coefficients.tolist(), "intercept":center}


def predict(frame, model):
    matrix = frame[list(FEATURES)].to_numpy(float)
    return ((matrix - model["mean"]) / model["scale"]) @ model["weights"] + model["intercept"]


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - predicted) ** 2)))


def evaluate(locked, label, predicted):
    rows = locked[["trade_date", "symbol", label]].assign(pred=predicted)
    rank_correlation, precision = [], []
    for _, day in rows.groupby("trade_date"):
        predicted_rank = day["pred"].rank()
        actual_rank = day[label].rank()
        if len(day) > 1 and predicted_rank.nunique() > 1 and actual_rank.nunique() > 1:
            rank_correlation.append(float(predicted_rank.corr(actual_rank)))
        top_actual = day.sort_values([label, "symbol"], ascending=[False, True]).head(int(np.ceil(len(day) * .20)))
        picks = day.sort_values(["pred", "symbol"], ascending=[False, True]).head(10)
        precision.append(float(picks["symbol"].isin(top_actual["symbol"]).mean()))
    return {"rmse":rmse(rows[label], predicted), "zero_excess_baseline_rmse":rmse(rows[label], 0.0),
            "mean_daily_rank_ic":float(np.mean(rank_correlation)) if rank_correlation else None,
            "mean_daily_precision_at_10":float(np.mean(precision)), "rows":len(rows)}


def summaries(frame):
    return {
        "missing":{key:int(value) for key,value in frame[list(FEATURES)].isna().sum().items()},
        "statistics":frame[list(FEATURES)].describe().to_dict(),
        "feature_rank_correlation":frame[list(FEATURES)].corr(method="spearman").to_dict(),
    }

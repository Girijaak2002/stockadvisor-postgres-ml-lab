-- Run inside stockadvisor_lab. Quoted "Raw" is case-sensitive.
BEGIN;

CREATE SCHEMA IF NOT EXISTS "Raw";
CREATE SCHEMA IF NOT EXISTS cleaned;

CREATE TABLE IF NOT EXISTS "Raw".batches (
    batch text PRIMARY KEY CHECK (batch IN ('train', 'score')),
    filename text NOT NULL,
    sha256 text NOT NULL,
    row_count integer NOT NULL CHECK (row_count > 0),
    loaded_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS "Raw".bars (
    batch text NOT NULL REFERENCES "Raw".batches,
    line_no integer NOT NULL,
    symbol text, trade_date text, sector text,
    open text, high text, low text, close text, volume text, benchmark_close text,
    PRIMARY KEY (batch, line_no)
);

CREATE TABLE IF NOT EXISTS cleaned.bars (
    batch text NOT NULL REFERENCES "Raw".batches,
    symbol text NOT NULL,
    trade_date date NOT NULL,
    sector text NOT NULL,
    open double precision NOT NULL, high double precision NOT NULL,
    low double precision NOT NULL, close double precision NOT NULL,
    volume bigint NOT NULL, benchmark_close double precision NOT NULL,
    PRIMARY KEY (batch, symbol, trade_date)
);
CREATE INDEX IF NOT EXISTS cleaned_bars_batch_date ON cleaned.bars(batch, trade_date);

CREATE TABLE IF NOT EXISTS cleaned.rejections (
    batch text NOT NULL,
    line_no integer NOT NULL,
    reason text NOT NULL,
    PRIMARY KEY (batch, line_no),
    FOREIGN KEY (batch, line_no) REFERENCES "Raw".bars
);

CREATE TABLE IF NOT EXISTS cleaned.features (
    batch text NOT NULL,
    symbol text NOT NULL,
    trade_date date NOT NULL,
    ret_5 double precision, ret_20 double precision,
    rel_ret_20 double precision, vol_20 double precision,
    close_sma_60 double precision, volume_ratio_20 double precision,
    y_short double precision, y_mid double precision, y_long double precision,
    end_short date, end_mid date, end_long date,
    PRIMARY KEY (batch, symbol, trade_date),
    FOREIGN KEY (batch, symbol, trade_date) REFERENCES cleaned.bars
);

CREATE TABLE IF NOT EXISTS cleaned.predictions (
    model_version text NOT NULL, as_of_date date NOT NULL,
    horizon text NOT NULL CHECK (horizon IN ('short', 'mid', 'long')),
    symbol text NOT NULL, sector text NOT NULL,
    predicted_excess_return double precision NOT NULL,
    rank integer NOT NULL CHECK (rank > 0),
    risk_band text NOT NULL CHECK (risk_band IN ('Low', 'Medium', 'High')),
    PRIMARY KEY (model_version, as_of_date, horizon, symbol)
);

COMMIT;

SELECT current_database(), current_user;
SELECT schema_name FROM information_schema.schemata
WHERE schema_name IN ('Raw', 'cleaned') ORDER BY schema_name;

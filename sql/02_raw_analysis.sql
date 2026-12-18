-- Read-only examples. In psql use \dt "Raw".* to see the landing tables.
-- SELECT + FROM + WHERE + ORDER BY + LIMIT.
SELECT batch, line_no, symbol, trade_date, close, volume
FROM "Raw".bars WHERE batch = 'train' ORDER BY line_no LIMIT 10;

-- GROUP BY + COUNT, MIN, MAX. ISO-shaped date text sorts lexically.
SELECT batch, count(*) AS records, count(DISTINCT symbol) AS symbols,
       min(trade_date) AS first_date_text, max(trade_date) AS last_date_text
FROM "Raw".bars GROUP BY batch ORDER BY batch;

-- HAVING filters groups after grouping.
SELECT batch, upper(btrim(symbol)) AS normalised_symbol, trade_date, count(*) AS repeats
FROM "Raw".bars GROUP BY 1, 2, 3 HAVING count(*) > 1
ORDER BY repeats DESC LIMIT 20;

-- FILTER counts subsets. This checks shape only. Python validates calendar dates and numeric values.
SELECT batch,
       count(*) FILTER (WHERE nullif(btrim(symbol), '') IS NULL) AS missing_symbol,
       count(*) FILTER (WHERE trade_date IS NULL OR trade_date !~ '^[0-9]{4}-[0-9]{2}-[0-9]{2}$') AS bad_date_shape,
       count(*) FILTER (WHERE nullif(btrim(close), '') IS NULL) AS missing_close
FROM "Raw".bars GROUP BY batch;

-- JOIN the file manifest to grouped records.
SELECT m.batch, m.filename, m.row_count AS expected, count(r.line_no) AS loaded
FROM "Raw".batches m LEFT JOIN "Raw".bars r ON m.batch = r.batch
GROUP BY m.batch, m.filename, m.row_count ORDER BY m.batch;

-- Window function. LAG shows the previous raw close within each stock.
SELECT trade_date, symbol, close,
       lag(close) OVER (PARTITION BY symbol ORDER BY trade_date, line_no) AS prior_close_text
FROM "Raw".bars WHERE batch = 'train' AND symbol = 'DEMO001'
ORDER BY trade_date, line_no LIMIT 12;

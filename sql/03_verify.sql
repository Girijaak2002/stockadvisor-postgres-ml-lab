SELECT m.batch, m.row_count AS raw_rows,
       (SELECT count(*) FROM cleaned.bars b WHERE b.batch = m.batch) AS clean_rows,
       (SELECT count(*) FROM cleaned.rejections r WHERE r.batch = m.batch) AS rejected_rows,
       (SELECT count(*) FROM cleaned.features f WHERE f.batch = m.batch) AS feature_rows
FROM "Raw".batches m ORDER BY m.batch;

SELECT batch, count(ret_20) AS return_20_ready, count(close_sma_60) AS sma_60_ready,
       count(y_short) AS short_labels, count(y_mid) AS mid_labels, count(y_long) AS long_labels
FROM cleaned.features GROUP BY batch ORDER BY batch;

SELECT model_version, horizon, count(*) AS predictions,
       min(as_of_date) AS first_date, max(as_of_date) AS last_date
FROM cleaned.predictions GROUP BY model_version,horizon ORDER BY model_version,horizon;

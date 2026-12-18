-- A scratch transaction. It does not modify Raw or cleaned tables.
BEGIN;
CREATE TEMP TABLE practice_quotes (symbol text PRIMARY KEY, close_price numeric);
INSERT INTO practice_quotes (symbol, close_price)
VALUES ('DEMO001', 100), ('DEMO002', 125);
SELECT * FROM practice_quotes ORDER BY symbol;
UPDATE practice_quotes SET close_price = 105 WHERE symbol = 'DEMO001';
DELETE FROM practice_quotes WHERE symbol = 'DEMO002';
SELECT * FROM practice_quotes;
ROLLBACK;

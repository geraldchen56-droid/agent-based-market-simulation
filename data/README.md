# Real index data

`sp500_daily.csv`: S&P 500 index daily closing level, 1 January 1990 to
31 December 2025 (9,067 trading days). Columns: `Date` (YYYY-MM-DD) and
`Adj Close`. For a price index without dividend adjustment the adjusted
close equals the close, which is what the file holds (rounded to two
decimals, as published).

Source: Yahoo Finance ticker `^GSPC` daily history, obtained from a public
mirror of that download. The series was checked against two further
independent copies of the same Yahoo history (1990 to 1999 and 2016 to
2025); the closes agree to the cent, every year has 248 to 254 trading
days, and well-known closes match (2 Jan 1990: 359.69; 24 Mar 2000:
1527.46; 13 Oct 2008: 1003.35; 16 Mar 2020: 2386.13).

Log returns are computed by `metrics.load_index_csv` as
`log(Adj Close_t / Adj Close_{t-1})`; the first day has no return.

To replace the file with your own download, keep the two column names and
the date format; `config.yaml` (`calibration.real_data`) holds the path and
the sample window.

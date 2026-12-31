# Which medicine forecast should a pharmacy trust?

*Personal portfolio project on public data. Not work for a client or employer.*

**Short answer: a model helps, but modestly.** Across eight medicine groups, the best forecast was wrong by 26% of sales on average, against 29% for a plain 8-week average. Used for ordering, a seasonal model met the same 98.5% of demand with about 5 to 7% less stock left on the shelf.

## Results

Forecasting four weeks ahead, 13 times, over the last year of data (to October 2019). Each forecast sees only earlier sales.

| Method | Average error (% of sales) |
| --- | --- |
| Last week repeated | 34% |
| Same weeks last year | 34% |
| 8-week average | 29% |
| Exponential smoothing | 28% |
| Prophet | 27% |
| ARIMA with a yearly cycle | 27% |
| Gradient boosting | 27% |
| **Average of three models** | **26%** |

![Methods](figures/methods.png)

The gain over the 8-week average is 2.8 points (95% interval: 0.6 to 5.2). The winner was picked after seeing these results, so expect a slightly smaller gain in real use.

**No single method wins everywhere.** ARIMA is best for allergy medicine, which peaks every spring (27% error, against 38% for the 8-week average). For anti-anxiety medicine, simple smoothing is as good as anything.

![Two different patterns](figures/sales.png)

## Does a better forecast mean better stock?

The script simulates a year of weekly orders that arrive one week later. Each method sets its safety margin from its own past errors.

![Stock trade-off](figures/stock.png)

To meet 98.5% of demand, the 8-week average left 1.33 weeks of stock on the shelf and the ARIMA model left 1.24 (1.26 with another library version). That is a small gain. A pharmacy with few products may not need a model at all.

## Limits

- One pharmacy, grouped medicines rather than single products.
- Sales are not the same as demand: if the shelf was empty, the missed sale is invisible.
- No prices, promotions or shelf-life in the data.

## Run it

1. Download `salesdaily.csv` from [Pharma sales data on Kaggle](https://www.kaggle.com/milanzdravkovic/pharma-sales-data) and put it in `data/`. It is not included here because it belongs to its author.
2. `pip install -r requirements.txt`
3. `python forecast.py` (about 4 minutes)

## Credits

Data: Milan Zdravkovic, Pharma sales data, Kaggle.

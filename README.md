# Freight rate prediction

Predicts the posted rate of a truckload from lane, distance, equipment, weight, date and
`market_index`.

## Run

Python 3.10+. Before running, place the two assessment files `train_test.csv` and `validation.csv`
in `data/` (they are not included in this repository).

```bash
python -m pip install -r requirements.txt
python validate.py      # forward-in-time back-test on data/train_test.csv  (~3 min)
python predict.py       # writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Files

| File | Purpose |
| --- | --- |
| `model.py` | Features and the `FreightModel` class |
| `validate.py` | Back-tests and model comparison, results in `reports/` |
| `predict.py` | Fits on all training data and writes the submission files |
| `score.py` | Scorer supplied with the assignment (unchanged) |
| `validation_predictions.csv` | Predictions for the 12,000 validation loads |
| `scorer_results/candidate_december.png` | December chart from the scorer |

## Model

`log(rate / distance) = market level + load effect`

- **Market level**: linear regression on a time trend, `market_index`, weekday, and a
  quarter-end ramp (separate for each equipment type). Linear so it extrapolates past the
  last training date.
- **Load effect**: LightGBM on distance, equipment, weight, pickup and delivery
  coordinates, straight-line distance and circuity. No city names, so unseen cities work.
- The two parts are fitted alternately; labels more than `exp(0.3)` away from the fit are
  dropped (about 1.4% of rows are corrupted).
- **`quote_signal` is not used.** It equals rate per mile in Jan-Mar, June and September,
  is inverted in Apr-May, July and October, and is noise in August and in the validation
  period.

## Validation

Train on January to month M, test on months M+1 and M+2, for M = April to August.

| Model | MAPE, all rows | MAPE, uncorrupted rows |
| --- | --- | --- |
| LightGBM on every column | 5.21% | 2.98% |
| LightGBM without `quote_signal` | 4.74% | 2.48% |
| This model | 3.77% | 1.48% |

A random 5-fold split scores the first model at 1.12% and would have picked it.

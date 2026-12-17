# Credit scorecard

A traditional bank-style application scorecard built from scratch: quantile binning, weight of evidence (WoE) and information value (IV), a logistic regression on the WoE values, conversion to points (base score 600 at 50:1 good:bad odds, 20 points to double the odds), and a population stability index (PSI) check for drift.

Scorecards are still the standard in retail credit because every bin's contribution to the score can be read and explained, which a regulator or credit committee will ask for.

## Data

Synthetic: 40,000 applications generated from a known logistic default mechanism (age, income, utilization, past delinquencies, tenure, employment type, with ~6% of incomes missing). Default rate is 7.8%. Nothing here is real customer data.

## Results

Test set (30% hold-out): **AUC 0.716, KS 0.352**. Scores range from about 470 to 630.

Information value by variable (rule of thumb: 0.02-0.1 weak, 0.1-0.3 medium):

| Variable      |    IV |
|---------------|------:|
| age           | 0.147 |
| utilization   | 0.112 |
| delinq        | 0.100 |
| income        | 0.071 |
| employment    | 0.062 |
| tenure_months | 0.055 |

An excerpt of the resulting scorecard (full table printed by `run.py`):

| Feature     | Bin           | WoE    | Points |
|-------------|---------------|-------:|-------:|
| utilization | <= 0.168      |  0.509 |    108 |
| utilization | > 0.562       | -0.513 |     77 |
| delinq      | 0             |  0.207 |     99 |
| delinq      | 3+            | -1.281 |     54 |
| employment  | unemployed    | -0.681 |     72 |

**Monitoring.** PSI between the training scores and a second sample from the same population is 0.001. Against a deliberately drifted sample (higher utilization, more delinquencies) it is 0.194, which falls in the usual "moderate shift, investigate" range of 0.1-0.25.

![bad rate by band](figures/bad_rate_by_band.png)

## Layout

```
src/data.py         application generator (with optional drift)
src/scorecard.py    Binner (WoE/IV), Scorecard (fit, score, points table), psi
run.py              fits the scorecard and prints the report
tests/              ranking power, points-to-double-odds, PSI sanity
```

## Run

```
pip install -r requirements.txt
python run.py
pytest
```

## Limitations

AUC is modest because the generator has substantial irreducible noise; with real bureau data one would expect different numbers. Bins are plain quantiles, not monotonic optimal binning, and there is no reject inference.

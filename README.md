# Which units should fill the inspection queue?

A semiconductor line can only afford to review a fraction of its units. If an engineer can inspect 10% of them, can a model trained on past sensor readings choose that 10% better than chance?

This project studies that question on the [SECOM](https://archive.ics.uci.edu/dataset/179/secom) data: 1,567 production units, 590 sensors, 104 failures (6.6%), July to October 2008.

## Main result: models lose much of their advantage when they must rank future units

![Failures caught by a 10% queue in real time order and in a matched control](figures/secom_matched_control.png)

Models were trained on earlier units and ranked later ones. The control repeats this after shuffling the sensor readings across time, separately among failures and among passes. Every training set, tuning fold and test block keeps its size and failure count, so only the link between sensor readings and time changes.

- **Time order costs about a third of the catch.** Averaged over five models, a 10% queue catches 17% of failures in real time order and 26% in the control. An unranked queue would catch about 10%.
- **The drop is unlikely to be chance.** The real order did worse than all 19 shuffles (one-sided p = 0.05, the smallest value 19 shuffles can give). This comparison was fixed before the run. The other two tuning rules give the same answer.
- **Single models are less clear.** All five fall below their control average, but on its own only k-nearest neighbors is below every shuffle.

### How many failures does each budget catch?

![Failures caught against inspection budget for each model](figures/secom_budget_curve.png)

| Budget | Unranked | Time order, mean of five models (95% interval) | Matched control |
|---|---|---|---|
| 5% | 4% | 10% (5–14%) | 15% |
| 10% | 10% | 17% (11–23%) | 26% |
| 20% | 20% | 31% (24–38%) | 44% |
| 30% | 30% | 40% (32–48%) | 57% |

Some ranking ability survives: the five-model average stays above an unranked queue. Single-model intervals are wide, and k-nearest neighbors does no better than chance.

### When is a model worth using?

![Net gain from using each model against the cost of a missed failure](figures/secom_cost_model.png)

Suppose missing a failure costs as much as some number of inspections. In these blocks, inspecting nothing is the best model-free choice below a cost of about 21 inspections, and inspecting everything is best above it. Each model's budget is chosen on earlier blocks only.

- Random forest helps when a missed failure costs about 11 to 24 inspections, and the decision tree from about 15 to 24. Their best gain is about 110 inspections per 1,000 units, which is worth only four failures in this test.
- Outside that range, no model beats the simple choice. Logistic regression and k-nearest neighbors never do.

The practical reading: on this data a model helps only near the break-even cost, and the evidence for the size of that gain is thin.

### Earlier comparison with random splits

[`src/temporal.py`](src/temporal.py) first compared time order with ordinary random splits, using three tuning rules ([figure](figures/secom_time_order.png)). Random splits caught 24–25% of failures on average and time order 11–17%. Those two arms also differed in tuning folds and in test failures (61 against 39), which is why the matched control was added.

### How it was evaluated

- **Walk-forward blocks:** the first 40% of units are the starting history. The rest is cut into six consecutive blocks. For each block, models are tuned and fit on every earlier unit, then rank the block. Tuning also uses time-ordered folds.
- **Models:** logistic regression, k-nearest neighbors, decision tree, random forest, gradient boosting. Preprocessing is fit inside each training fold.
- **Tuning:** the results above tune for the share of failures in the top 10%. Accuracy and average precision were also run.
- **Intervals:** bootstrap over the tested units within each block, with the fitted models held fixed. They do not cover variation from retraining.

### Limitations

- Only 39 failures fall in the test blocks, 2 to 14 per block, so one failure moves recall by 2.6 points.
- This is one three-month dataset. The control shows that time order matters here, not which process change is responsible.
- The permutation p-value is approximate, because each block is shuffled separately. Its floor of 0.05 comes from using 19 shuffles.
- The cost model assumes every inspection finds the failure and that all misses cost the same. The baseline it compares against was changed after seeing the first results, to one that is harder on the models.

## Origin: class study

The project began as a COGS 118A final project at UC San Diego (Fall 2026), comparing five classifiers from Caruana and Niculescu-Mizil (ICML 2006) on SECOM, Adult and Letter. The submitted version is commit [`ddae572`](https://github.com/ZhuoxiChen09/secom-inspection-prioritization/tree/ddae5724fc4ebd5e2e0b1ed172b6404477f19ec7), and its report is [`report/report.pdf`](report/report.pdf).

- Across 135 runs, boosting had the best mean test-accuracy rank (1.33), then random forest (2.11), k-NN (2.78), decision tree (3.11) and logistic regression (4.67).
- On SECOM every model was within 0.7 points of the 93.4% accuracy of passing every unit, so accuracy said little about inspection value.
- On random 50/50 splits, a 10% queue caught 19–30% of failures. The report listed the missing time order as a limitation; the results above are the follow-up.

The time-ordered extension was developed with help from Claude Code. The report has its own AI-use section.

## Repository layout

| Path | Contents |
|---|---|
| `src/matched.py` | Time-ordered evaluation against the matched control; saves per-unit scores |
| `src/budget.py` | Permutation test, budget curves, cost model and their figures |
| `src/temporal.py`, `src/temporal_figure.py` | Walk-forward code and the earlier comparison with random splits |
| `src/data.py` | Downloads and loads the datasets |
| `src/experiment.py`, `src/analysis.py` | Class study: experiment, figures and tables |
| `tests/` | No look-ahead, label-preserving shuffle, queues, baselines, cost model, k-NN scorer |
| `results/matched_*`, `budget_curve.csv`, `cost_model.csv` | Per-unit scores and the results above |
| `results/temporal_*.csv` | Earlier comparison, per block and summarized |
| `results/` (other files) | Class study results |
| `report/` | Class report |

## How to reproduce

```bash
pip install -r requirements.txt
pytest tests
python src/matched.py           # about 50 minutes on 4 CPU cores
python src/budget.py            # seconds; rebuilds results and figures from saved scores

python src/temporal.py          # earlier comparison, about 50 minutes
python src/temporal_figure.py   # its figure, from saved results
```

The class study is `python src/experiment.py` (about an hour), then `python src/analysis.py`, which can also run alone from the saved results. Raw data is downloaded automatically into `data/raw/`.

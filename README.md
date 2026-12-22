# Which units should fill the inspection queue?

A semiconductor line can only afford to review a fraction of its units. If an engineer can inspect 10% of them, can a model trained on past sensor readings choose that 10% better than chance?

This project studies that question on the [SECOM](https://archive.ics.uci.edu/dataset/179/secom) data: 1,567 production units, 590 sensors, 104 failures (6.6%), July to October 2008.

## Main result: the models' advantage is much smaller in time order than on random splits

![Failures caught by a 10% queue under random and time-ordered evaluation](figures/secom_time_order.png)

- **On random splits, ranking looks useful.** Averaged over the five models, a 10% queue catches 24–25% of failures, against about 10% for an unranked queue.
- **In time order, most of that disappears.** When models train only on earlier units and rank later ones, the average falls to 11–17%. All 15 combinations of model and tuning rule do worse than on random splits, and 13 of 15 fall within the 95% range of an unranked queue.
- **The best time-ordered result is suggestive, not proven.** Random forest and gradient boosting, tuned for failures caught, each catch 9 of 39 failures (23%); an unranked queue would catch 3.7 on average. Nine or more has a 0.8% chance for one unranked queue, but these are the best 2 of 15 combinations, and a Bonferroni correction raises that to about 12%.
- **Tuning for the queue may help, but only slightly.** In time order, mean recall is 17% when tuned for failures caught, 14% for accuracy and 11% for average precision. These gaps are one or two failures per model.

The failure rate itself moves a lot, from 22% of units in July (63 units) to 3% in September, which is consistent with a process that changes over time.

### How it was evaluated

- **Time order (walk-forward):** the first 40% of units are the starting history. The rest is cut into six consecutive blocks. For each block, models are tuned and fit on every earlier unit, then rank the block; its top 10% (15 units) is the queue. Tuning also uses time-ordered folds.
- **Random control:** the same training and test sizes drawn at random with stratification, five repeats per block, tuned with stratified folds.
- **Models:** logistic regression, k-nearest neighbors, decision tree, random forest, gradient boosting. Preprocessing is fit inside each training fold.
- **Tuning rules:** validation accuracy, average precision, or share of failures in the top 10%.

### Limitations

- Only 39 failures fall in the time-ordered test blocks, 2 to 14 per block, so one failure moves recall by 2.6 points.
- There is one time-ordered pass over one three-month dataset. It cannot show what causes the gap to random splits.
- The two arms also differ in how tuning folds are drawn and in the test failure rate (39 against 61 failures), because each follows its own protocol. The gap is therefore not a measure of the effect of random splitting alone.

## Origin: class study

The project began as a COGS 118A final project at UC San Diego (Fall 2026), comparing five classifiers from Caruana and Niculescu-Mizil (ICML 2006) on SECOM, Adult and Letter. The submitted version is commit [`ddae572`](https://github.com/ZhuoxiChen09/secom-inspection-prioritization/tree/ddae5724fc4ebd5e2e0b1ed172b6404477f19ec7), and its report is [`report/report.pdf`](report/report.pdf).

- Across 135 runs, boosting had the best mean test-accuracy rank (1.33), then random forest (2.11), k-NN (2.78), decision tree (3.11) and logistic regression (4.67).
- On SECOM every model was within 0.7 points of the 93.4% accuracy of passing every unit, so accuracy said little about inspection value.
- On random 50/50 splits, a 10% queue caught 19–30% of failures. The report listed the missing time order as a limitation; the result above is the follow-up.

The time-ordered extension was developed with help from Claude Code. The report has its own AI-use section.

## Repository layout

| Path | Contents |
|---|---|
| `src/temporal.py` | Time-ordered SECOM evaluation, random control and three tuning rules |
| `src/temporal_figure.py` | The figure above |
| `src/data.py` | Downloads and loads the datasets |
| `src/experiment.py`, `src/analysis.py` | Class study: experiment, figures and tables |
| `tests/` | No look-ahead, queue selection, random baseline, k-NN scorer |
| `results/temporal_*.csv` | Time-ordered results per block and summarized |
| `results/` (other files) | Class study results |
| `report/` | Class report |

## How to reproduce

```bash
pip install -r requirements.txt
pytest tests
python src/temporal.py          # about 50 minutes on 4 CPU cores
python src/temporal_figure.py   # rebuilds the figure from saved results
```

The class study is `python src/experiment.py` (about an hour), then `python src/analysis.py`, which can also run alone from the saved results. Raw data is downloaded automatically into `data/raw/`.

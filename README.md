# Prioritizing semiconductor inspections

**UC San Diego · COGS 118A · Fall 2026**  
**Status:** Experiments complete (135 runs on SECOM, Adult and Letter). Report: [`report/report.pdf`](report/report.pdf).

If an engineer can review only 10% of production units, which classifier puts the most failed units into that queue? The 10% budget is an assumption for this study. The [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) provides manufacturing measurements, timestamps, and historical pass/fail outcomes for 1,567 units.

## What I will measure

Each model assigns a failure score to every held-out unit. I will rank units by score, select the top 10%, and count how many actual failures appear there. For example, if 20 units failed and 8 appear in the queue, the model catches 40% of failures. This is an illustration. Random review at the same budget would catch about 10% on average.

## How this fits the course

- **Core comparison.** Compare logistic regression, k-nearest neighbors, and random forest on SECOM and two additional UCI binary classification datasets (to be selected). Use 20/80, 50/50, and 80/20 train/test splits with three trials each. Tune by cross-validation inside each training split and report selected settings and train, validation, and test accuracy.
- **SECOM extension.** Use the same held-out rows for all three models. Plot the fraction of failures caught against the fraction of units reviewed. At the 10% budget, report units reviewed, failures caught, failures missed, and false alarms. Compare with random review.
- **Deliverable.** A reproducible Python experiment, a results table, an inspection-budget figure, and an individual report following the [project brief](https://sites.google.com/view/ucsdcogs118afall2026/homework-assignments/final-project). Document AI assistance and distinguish measured results from assumptions.

## Experiments drawn from the lectures

### Does the accuracy winner also catch the most failures?

Weeks 3 and 6 cover decision theory, precision, recall, and error metrics. For each SECOM test split, evaluate the same fitted models in two ways. First rank them by accuracy using their usual class predictions. Then rank them by the fraction of actual failures captured when the engineer can inspect 10% of units. Report both rankings side by side, allowing ties. An always-pass classifier is an accuracy baseline. A random inspection queue is the ranking baseline.

Fix the queue length at the whole number of units obtained by rounding 10% of the test size down. Break equal risk scores with a seeded, label-independent shuffle shared across models; this matters especially for k-NN. Report failures caught out of all failures (recall) and failures caught out of units inspected (precision). Show the numerator and denominator for every trial. The primary budget stays at 10% even if another point on the inspection curve looks better.

### What does model complexity change?

Weeks 6–10 give three ways to learn from the same sensor vector. Regularized logistic regression learns a linear score, k-NN estimates risk from nearby training examples, and random forest combines many decision trees. Tune the following inside the existing training folds. Keep the same stratified folds across models, fit preprocessing within each fold, and select settings by mean validation accuracy. Save both training and validation scores for every candidate.

| Classifier | Starting settings | Question the results can answer |
|---|---|---|
| L2 logistic regression | C = 0.01, 0.1, 1, 10 | Does stronger regularization improve validation accuracy on the sensor data? |
| k-nearest neighbors | k = 1, 3, 7, 15, 31, with uniform votes and scaled inputs | Does a larger neighborhood reduce the gap between training and validation accuracy? |
| Random forest | Minimum samples per leaf = 1, 5, 15, with 200 trees and square-root feature sampling fixed | Do larger leaves improve validation accuracy or erase useful distinctions? |

For one diagnostic figure, use SECOM's 80/20 partition and plot inner-fold training and validation accuracy against k, averaged over the three trials. Discuss whether the curves support the overfitting explanation. Use the saved outer-test predictions only for the final comparison. For each dataset and training fraction, also show the three-trial mean test accuracy by classifier so the course comparisons remain visible.

### Does averaging trees help at the inspection cutoff?

As a focused extension of the December 1 and 3 lectures, fit one additional unpruned decision tree on each of the three SECOM 80/20 training splits. Compare it with the forest candidate that also uses a minimum leaf size of one. Match the split criterion and feature sampling, fix the seeds, and evaluate both on the same test rows. Report the paired change in failures caught at the 10% budget for each trial. This compares a single randomized tree with a bootstrap forest; it does not isolate the separate effects of bootstrapping and averaging. Run these three extra tree fits after the 81 core evaluations.

[Course calendar and class notes](https://sites.google.com/view/ucsdcogs118afall2026/calendar-notes)

## Start here

1. Download SECOM and pair the measurement rows with the labels in their original order. Confirm that −1 means pass and +1 means fail. Count each class, missing measurements, and constant columns.
2. Run one stratified 80/20 pilot with a fixed seed. Compare an always-pass baseline with logistic regression. Fit imputation and scaling on training folds only.
3. Produce one table row with test size, number of failures, review budget, failures caught, and failures missed. Verify the counts by hand before expanding to the full comparison.

## Repository layout and how to reproduce

| Path | Contents |
|---|---|
| `src/data.py` | Downloads and loads SECOM, Adult and Letter (A–M vs N–Z) as binary problems |
| `src/experiment.py` | 5 classifiers × 3 datasets × 20/80, 50/50, 80/20 splits × 3 trials, 5-fold CV on shared folds |
| `src/analysis.py` | Figures (`figures/`), LaTeX tables (`report/tables/`) and the SECOM 10% inspection study |
| `tests/test_knn.py` | Checks the fast k-NN cross-validation scorer against scikit-learn |
| `results/` | Per-candidate CV scores, per-run results, SECOM test scores and inspection counts |
| `report/` | NeurIPS-style LaTeX report and compiled PDF |

```bash
pip install -r requirements.txt
cd src && python experiment.py && python analysis.py
cd ../report && pdflatex report.tex && pdflatex report.tex
```

The full experiment takes about an hour on 4 CPU cores. Raw data is downloaded automatically into `data/raw/`.

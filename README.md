# Prioritizing semiconductor inspections

**UC San Diego · COGS 118A · Fall 2026**  
**Status:** Project plan. Experiments are pending.

If an engineer can review only 10% of production units, which classifier puts the most failed units into that queue? The 10% budget is an assumption for this study. The [UCI SECOM dataset](https://archive.ics.uci.edu/dataset/179/secom) provides manufacturing measurements, timestamps, and historical pass/fail outcomes for 1,567 units.

## What I will measure

Each model assigns a failure score to every held-out unit. I will rank units by score, select the top 10%, and count how many actual failures appear there. For example, if 20 units failed and 8 appear in the queue, the model catches 40% of failures. This is an illustration. Random review at the same budget would catch about 10% on average.

## How this fits the course

- **Core comparison.** Compare logistic regression, k-nearest neighbors, and random forest on SECOM and two additional UCI binary classification datasets (to be selected). Use 20/80, 50/50, and 80/20 train/test splits with three trials each. Tune by cross-validation inside each training split and report selected settings and train, validation, and test accuracy.
- **SECOM extension.** Use the same held-out rows for all three models. Plot the fraction of failures caught against the fraction of units reviewed. At the 10% budget, report units reviewed, failures caught, failures missed, and false alarms. Compare with random review.
- **Deliverable.** A reproducible Python experiment, a results table, an inspection-budget figure, and an individual report following the [project brief](https://sites.google.com/view/ucsdcogs118afall2026/homework-assignments/final-project). Document AI assistance and distinguish measured results from assumptions.

## Start here

1. Download SECOM and pair the measurement rows with the labels in their original order. Confirm that −1 means pass and +1 means fail. Count each class, missing measurements, and constant columns.
2. Run one stratified 80/20 pilot with a fixed seed. Compare an always-pass baseline with logistic regression. Fit imputation and scaling on training folds only.
3. Produce one table row with test size, number of failures, review budget, failures caught, and failures missed. Verify the counts by hand before expanding to the full comparison.

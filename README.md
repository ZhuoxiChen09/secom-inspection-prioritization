# Which classifier fills the inspection queue?

**UC San Diego · COGS 118A · Fall 2026**  
**Report:** [`report/report.pdf`](report/report.pdf)

An empirical comparison of five classifiers from Caruana and Niculescu-Mizil (ICML 2006) on three UCI datasets, with an inspection-budget study on the [SECOM](https://archive.ics.uci.edu/dataset/179/secom) semiconductor manufacturing data.

## What was done

- **Classifiers:** logistic regression, k-nearest neighbors, decision tree, random forest, gradient-boosted trees.
- **Datasets:** SECOM (1,567 units, 590 sensors, 6.6% failures), Adult (income > $50K) and Letter (A–M vs. N–Z).
- **Protocol:** 20/80, 50/50 and 80/20 train/test splits, three trials each, hyperparameters chosen by 5-fold cross-validation inside every training split (shared folds, preprocessing fit per fold). This gives 135 outer runs and 9,495 cross-validation scores. Train, validation and test accuracy and test ROC AUC are reported for every run.
- **SECOM inspection study:** if an engineer can review only 10% of test units, how many failures does each model's ranking put in that queue? Each model is compared with a random queue of the same length, and the accuracy ranking is compared with the queue ranking.

## Main results

- Mean test-accuracy rank over the nine dataset-and-split cells: boosting 1.33, random forest 2.11, k-NN 2.78, decision tree 3.11, logistic regression 4.67. Only boosting and random forest swap places compared with the original paper.
- On SECOM every model is within 0.7 points of the 93.4% accuracy of passing every unit. At the 50/50 split, a 10% review queue catches 19–30% of failures against about 10% for random review. Logistic regression is last on accuracy at 20/80 but catches the most failures there.

## Repository layout

| Path | Contents |
|---|---|
| `src/data.py` | Downloads and loads SECOM, Adult and Letter (A–M vs N–Z) as binary problems |
| `src/experiment.py` | 5 classifiers × 3 datasets × 3 splits × 3 trials, 5-fold CV on shared folds |
| `src/analysis.py` | Figures (`figures/`), LaTeX tables (`report/tables/`) and the SECOM 10% inspection study |
| `tests/test_knn.py` | Checks the fast k-NN cross-validation scorer against scikit-learn |
| `results/` | Per-candidate CV scores, per-run results, SECOM test scores and inspection counts |
| `report/` | NeurIPS-style LaTeX report and compiled PDF |

## How to reproduce

```bash
pip install -r requirements.txt
pytest tests
cd src && python experiment.py && python analysis.py
cd ../report && pdflatex report.tex && pdflatex report.tex
```

The full experiment takes about an hour on 4 CPU cores. Raw data is downloaded automatically into `data/raw/`. `analysis.py` alone rebuilds every figure and table from the saved `results/` without re-running the experiment.

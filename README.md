# Customer Churn Prediction: Replicating a Too-Good-To-Be-True Result

A published study reported **F1 = 0.99** for Random Forest + SMOTEENN on bank churn data. Re-running it without data leakage, across 10 random seeds, gives **F1 = 0.573 ± 0.008**. The gap comes from resampling the data *before* the train/test split, so synthetic copies of training rows end up in the test set.

Data Mining course project, M.Sc. Data Science, Hochschule Fulda. Paper: [`report/replication_paper.pdf`](report/replication_paper.pdf) · extended RF + XGBoost version: [`report/extended_rf_xgboost_paper.pdf`](report/extended_rf_xgboost_paper.pdf)

![Metrics with 95% confidence intervals over 10 seeds](visualizations/19_confidence_intervals.png)

## Data

[Bank Customer Churn dataset](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset) (Kaggle), 10,000 customers, 20.37% churn. Included as `data/bank_churn.csv`.

## Method

- **Leak-free pipeline:** stratified 80/20 split *first*; SMOTE / SMOTEENN applied to the training set only.
- **Models:** Random Forest and XGBoost, tuned with GridSearchCV; tuned parameters stored in the script for fast reruns.
- **Three data conditions:** original (imbalanced), SMOTE, SMOTEENN.
- **Robustness:** 10 random seeds; mean, standard deviation and 95% confidence intervals per metric; chi-square tests in EDA.

## Results (mean over 10 seeds, test set)

| Model + data | F1 | Recall | Precision | Accuracy |
| --- | --- | --- | --- | --- |
| Random Forest, original | 0.580 | 0.460 | 0.785 | 0.863 |
| Random Forest, SMOTE | **0.605** | 0.632 | 0.582 | 0.831 |
| Random Forest, SMOTEENN | 0.573 | **0.674** | 0.499 | 0.794 |
| XGBoost, original | 0.600 | 0.490 | 0.774 | 0.866 |
| XGBoost, SMOTE | 0.587 | 0.599 | 0.577 | 0.827 |
| XGBoost, SMOTEENN | 0.558 | 0.649 | 0.490 | 0.789 |
| *Original paper, RF + SMOTEENN* | *0.990* | | | *0.997* |

**Takeaways**

- SMOTEENN is a **recall-for-precision trade**: it catches 67% of churners instead of 46%, but half its alerts are false. Useful when missing a churner costs more than a retention offer.
- No resampling setting gets anywhere near F1 0.99; realistic churn models in the literature sit at 85–92% accuracy.
- Always resample after splitting, and report variance across seeds, not one lucky split.

## Run it

```bash
pip install -r requirements.txt
python src/churn_analysis.py        # ~12 min on a laptop; writes results/ and visualizations/
```

To redo the grid search instead of using the stored parameters, call `main(use_precalculated_params=False)` at the bottom of the script (much slower).

## Repository layout

```
data/            bank_churn.csv
src/             churn_analysis.py (EDA, resampling, tuning, multi-seed evaluation, plots)
results/         per-seed metrics, seed summary with 95% CIs, stability ranking
visualizations/  EDA, per-model, multi-seed figures (seed_* folders are git-ignored)
report/          paper (PDF + LaTeX source)
```

## Tech stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn · SciPy · Matplotlib · Seaborn

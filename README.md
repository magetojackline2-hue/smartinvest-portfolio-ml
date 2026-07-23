# Unlocking Business Potential for SmartInvest Portfolio Companies

Machine learning case studies for two companies in a private equity portfolio: **SmartBuild** (manufacturing) and **EU-Park** (theme park operations). Built as a team project; my role was **Data Engineer** — see [My Contribution](#my-contribution) below for exactly what's mine.

## Problem

SmartInvest wanted to know whether machine learning could improve outcomes across two very different portfolio companies:
- **SmartBuild**: can product defects be predicted *before* a production run starts, using only raw material and machine-setting data — avoiding costly rejects?
- **EU-Park**: can operational data (queue times, menu purchases, season-pass uptake) be turned into concrete revenue and staffing decisions?

## Data

- **SmartBuild**: `Production_Log_01.csv` + `Machine_Settings_Log_01.csv`, 10,000 records / 22 features, joined on `configuration_log_ID`.
- **EU-Park**: three separate datasets — ~700,000 queue/weather records (2023–2024, two attractions), 1,000 restaurant transaction rows across 30 menu items, and 10,000 customer records for season-pass propensity.

## Method

**SmartBuild — proactive error classification**
- Dropped all post-production quality columns (`weight`, `Quality`, `reflectionScore`, etc.) to prevent data leakage — the model only sees information available *before* the machine runs.
- One-hot encoded categorical features; treated missing `error_type` (6,635 rows) as `'no_error'` rather than dropping them, since NaN corresponded to error-free cycles.
- Removed 20 rows with a corrupted `width` sentinel value (1e10), refining the set to 9,980 rows.
- Compared **Random Forest** vs **XGBoost** classifiers.

**EU-Park — three separate models**
1. *Queue-time forecasting*: XGBoost Regressor on ~700K rows, with weather + calendar features (hour, day of week, month, holiday flag), tuned via GridSearchCV (5-fold).
2. *Menu-purchase profiling*: K-Means (k=4) on a customer-item matrix, validated with Silhouette Score and Davies-Bouldin Index, then PCA for 2D visualization.
3. *Season-pass propensity*: XGBoost multi-class classifier (Gold / Silver / None), explained with SHAP + permutation importance.

## Results

| Model | Metric | Result |
|---|---|---|
| SmartBuild — Random Forest (chosen) | Accuracy / ROC-AUC | 93% / 0.93 |
| SmartBuild — XGBoost | Accuracy / ROC-AUC | 100% / 1.00 |
| EU-Park — Queue-time (XGBoost Regressor) | MAE / RMSE / R² | 8.56 min / 10.83 min / 0.53 |
| EU-Park — Season-pass (XGBoost multi-class) | Accuracy | 84.25% |
| EU-Park — Menu clustering (K-Means, k=4) | Silhouette / Davies-Bouldin | 0.26 / 1.505 |

**A note on the SmartBuild model choice, since it looks counterintuitive:** XGBoost scored a *perfect* 100% accuracy and AUC=1.00, which is a red flag for overfitting or leakage rather than a genuine win — a real-world classifier essentially never separates classes perfectly. Random Forest's 93% is more credible, more interpretable, and was chosen for exactly that reason. If republishing this, the honest next step is to check XGBoost for remaining leakage rather than presenting 100% as the headline number.

The queue-time R² of 0.53 is reported as-is — the model explains just over half the variance, most likely because it lacks visibility into overall park-wide crowd levels. That's a real limitation, not a rounding issue, and it's flagged here rather than glossed over.

## Key Business Insights

- **SmartBuild**: Discarding flagged raw material costs ~10 EUR vs. ~150 EUR for a finished defective unit — proactive prediction converts a large loss into a small one. `ionizationclass` and `FluxCompensation` are the dominant predictive features.
- **EU-Park**: Hour of day, day of week, and month drive queue times more than weather. Previously-owned passes and club membership are the strongest predictors of a Gold-pass purchase — a natural target for renewal campaigns. Four distinct menu segments (Healthy Gold Set, Social Snack Combo, Family Classic Combo, Coffee & Treats Set) can anchor targeted bundle promotions.

## My Contribution

I worked as **Data Engineer** on this team (with Sujeevana Lekkala and Bernadetta Dewi). My focus was the data preparation and pipeline work: cleaning and joining the SmartBuild logs, handling the missing `error_type` values and the corrupted `width` outliers, and building the feature/target split that prevented data leakage. *(Adjust this paragraph to match exactly which pieces were yours before publishing — I've drafted it from what's inferable from the deck; you know the real division of labor.)*

## Repo Structure

```
notebooks/    - analysis notebooks (add your .ipynb files here)
docs/         - original presentation slides (PDF)
requirements.txt
```

## Limitations & Next Steps

- SmartBuild's XGBoost result (100%/1.00 AUC) needs a leakage audit before being trusted.
- Queue-time model (R²=0.53) would benefit from park-wide attendance data, not just two attractions.
- Menu clustering shows visible segment overlap (Silhouette=0.26) — two of the four clusters aren't cleanly separated.

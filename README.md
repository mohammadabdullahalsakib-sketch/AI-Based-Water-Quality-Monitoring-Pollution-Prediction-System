# AI-Based Water Quality Monitoring, Pollution Prediction and Explainable Analysis System

Streamlit dashboard for Dhaka-area rivers and canals, built on the **five proposal parameters**:
Temperature, pH, Conductivity (EC), Dissolved Oxygen (DO) and Turbidity.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first start trains the models (a few seconds in Fast Mode) and caches them in `model_artifacts.joblib`.
The cache is rebuilt automatically when the CSV or the scikit-learn version changes.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI (6 tabs) |
| `preprocess.py` | Cleaning, guideline limits, labels, quality score, features, anomaly detection, leakage-free preprocessing |
| `model_engine.py` | Training / evaluation, caching, monthly forecasting |
| `REACH_Dhaka_5param.csv` | Dataset (1,495 samples, 58 stations, Jan 2017 - Jul 2021) |
| `build_dataset.py` | Rebuilds the CSV from the original REACH Excel file |

## Data

Source: *Water quality in the Dhaka river system, Bangladesh, January 2017 to July 2021* (REACH programme data,
Oxford University Research Archive): https://ora.ox.ac.uk/objects/uuid:e25ed23f-637d-4545-8c8d-af4edf52cb7f

* All five parameters are present for every one of the 1,495 rows. Nothing is imputed or altered
  (only river-name spacing / capitalisation is tidied).
* The archive page states a ShareAlike licence (CC BY-SA); keep the attribution and licence if you redistribute
  the CSV. Check the exact terms on the archive page.
* COD, nitrate, phosphate and rainfall are not used: the original has COD for only ~13% of rows, and the
  Mendeley version of this data filled the gaps with the median (COD = 70 for ~87% of rows).
* Sampling is periodic lab/field sampling (about monthly per station), not a continuous sensor stream, so
  forecasting is monthly. The IoT tab replays/perturbs real rows as a *simulation*.

## Labels (important)

The raw data has **no labels**. `preprocess.assign_quality_class` creates them from guideline limits:

| Parameter | Limit | "Severe" |
|---|---|---|
| pH | 6.5 - 8.5 | < 5.5 or > 9.5 |
| Temperature | 20 - 30 °C | > 35 °C |
| Turbidity | <= 10 NTU | > 100 NTU |
| Conductivity | <= 1000 µS/cm | > 2000 µS/cm |
| DO | >= 5 mg/L | < 2 mg/L |

* **Hazardous:** a severe value AND at least 3 limits exceeded.
* **Polluted:** at least 2 limits exceeded, or any severe value.
* **Normal:** at most 1 limit exceeded and nothing severe.

Result: Normal 123, Polluted 964, Hazardous 408 rows.

**These limits are project choices.** Turbidity 10 NTU and Temperature 20-30 °C match the DPHE drinking-water
standard; the others are common WHO-style / hypoxia values. Check them against the official Environment
Conservation Rules table before calling them "the DoE standard" in the report.
A strict "all five within limits" rule would leave only 31 Normal rows (2%), which is why the tiered rule is used.

## Evaluation notes for the report

* Test split (299 rows): 24 Normal / 193 Polluted / 82 Hazardous; majority-class baseline accuracy is 64.5%.
* Labels are computed from the same five parameters, so high scores (up to ~99% accuracy) mean the models learned
  the labelling rules. This is not independent evidence that they predict pollution.
* Robustness checks run on Random Forest: station-grouped 5-fold CV: accuracy 0.987, macro-F1 0.980;
  time split (train before Jul 2020, test after): accuracy 0.960, macro-F1 0.944.
* The MLP is the weakest model (macro-F1 about 0.86); tree models do better on this small tabular dataset.
* The gauge shows a limit-based **Quality Score** (100 = all parameters within limits). Its colour bands agree with
  the class labels for about 78% of rows, so the classifier verdict is the authoritative result.
* The test set is small; report macro-F1 / macro-recall and the confusion matrix, not accuracy alone.

## Tabs

1. Real-time prediction, quality-score gauge, limit-based advisory, multi-model consensus
2. IoT live-stream simulator
3. Monthly forecast of the quality score and parameters (80% interval)
4. Explainable AI (SHAP)
5. Model benchmark: accuracy, macro precision/recall/F1, ROC-AUC, confusion matrix, majority baseline
6. EDA, station map, Isolation Forest + guideline-limit alerts

## Deploy (Streamlit Community Cloud)

Push this folder to GitHub (`.gitignore` excludes caches), then choose the repo and `app.py` on share.streamlit.io.

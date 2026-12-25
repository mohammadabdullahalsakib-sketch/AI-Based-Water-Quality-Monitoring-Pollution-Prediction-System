import hashlib
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import Ridge
from preprocess import (
    WaterPreprocessor,
    clean_raw_dataframe,
    TARGET_COL,
    CLASS_NAMES,
    FORECAST_COLS,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


class OversampledMLP(BaseEstimator, ClassifierMixin):
    """MLP that balances the classes by oversampling the minority classes.

    MLPClassifier has no class_weight, so on this 91%-Hazardous data it learns to
    predict "Hazardous" for everything. Oversampling happens inside fit(), i.e. on
    training data only, so the test set is never touched.
    """

    def __init__(self, hidden_layer_sizes=(64, 32), max_iter=300, alpha=0.01, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        target = counts.max()
        rng = np.random.RandomState(self.random_state)
        idx = []
        for c in classes:
            ci = np.where(y == c)[0]
            idx.append(ci if len(ci) == target else rng.choice(ci, size=target, replace=True))
        idx = rng.permutation(np.concatenate(idx))
        self.model_ = MLPClassifier(
            hidden_layer_sizes=self.hidden_layer_sizes, max_iter=self.max_iter,
            alpha=self.alpha, random_state=self.random_state,
        ).fit(X[idx], y[idx])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.model_.predict(np.asarray(X))


def data_fingerprint(df_raw: pd.DataFrame) -> str:
    """Hash of the raw data, used to detect a stale cached model."""
    return hashlib.md5(pd.util.hash_pandas_object(df_raw, index=True).values.tobytes()).hexdigest()


def get_base_models(random_state: int = 42) -> dict:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_split=4,
            class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, max_depth=14, class_weight="balanced",
            random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, max_depth=4, random_state=random_state
        ),
        "MLP Neural Net": OversampledMLP(
            hidden_layer_sizes=(64, 32), max_iter=300, alpha=0.01, random_state=random_state
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=180, learning_rate=0.08, max_depth=5,
            subsample=0.85, colsample_bytree=0.85,
            eval_metric="mlogloss", random_state=random_state, n_jobs=-1
        )
    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=180, learning_rate=0.08, num_leaves=31,
            class_weight="balanced", random_state=random_state, verbose=-1, n_jobs=-1
        )
    return models


def train_and_evaluate_pipeline(
    df_raw: pd.DataFrame, fast_mode: bool = True, artifact_path: str | None = "model_artifacts.joblib"
) -> dict:
    """Train all models. If artifact_path is None nothing is written to disk."""
    df = clean_raw_dataframe(df_raw)
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df[TARGET_COL], random_state=42
    )

    preprocessor = WaterPreprocessor(n_neighbors=5)
    X_train = preprocessor.fit_transform(train_df)
    y_train = train_df[TARGET_COL].values

    X_test = preprocessor.transform(test_df)
    y_test = test_df[TARGET_COL].values

    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    base_models = get_base_models(random_state=42)
    trained_models = {}

    param_grids = {
        "Random Forest": {
            "n_estimators": [150, 250, 350],
            "max_depth": [8, 12, 16, None],
            "min_samples_leaf": [1, 2, 4],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 180],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        },
    }

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    for name, model in base_models.items():
        if not fast_mode and name in param_grids:
            search = RandomizedSearchCV(
                model, param_distributions=param_grids[name],
                n_iter=6, scoring="f1_macro", cv=cv, random_state=42, n_jobs=-1
            )
            search.fit(X_train, y_train)
            trained_models[name] = search.best_estimator_
        else:
            if name in ("Gradient Boosting", "XGBoost"):
                model.fit(X_train, y_train, sample_weight=sample_weights)
            else:
                model.fit(X_train, y_train)
            trained_models[name] = model

    ensemble_estimators = [
        (k, trained_models[k])
        for k in ["Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "LightGBM"]
        if k in trained_models
    ][:3]
    voting = VotingClassifier(estimators=ensemble_estimators, voting="soft")
    voting.fit(X_train, y_train)
    trained_models["Voting Ensemble"] = voting

    metrics_rows = []
    eval_details = {}
    classes_present = sorted(np.unique(y_test))

    for name, clf in trained_models.items():
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        try:
            if len(classes_present) > 2:
                roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
            else:
                roc_auc = roc_auc_score(y_test, y_prob[:, 1])
        except Exception:
            roc_auc = np.nan

        metrics_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Macro Precision": round(prec_macro, 4),
            "Macro Recall": round(rec_macro, 4),
            "Macro F1": round(f1_macro, 4),
            "Weighted F1": round(f1_weighted, 4),
            "ROC-AUC (OvR)": round(roc_auc, 4) if not np.isnan(roc_auc) else 0.0,
        })

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        report = classification_report(
            y_test, y_pred, labels=[0, 1, 2],
            target_names=[CLASS_NAMES[i] for i in [0, 1, 2]],
            output_dict=True, zero_division=0
        )
        eval_details[name] = {
            "y_pred": y_pred,
            "y_prob": y_prob,
            "confusion_matrix": cm,
            "classification_report": report,
        }

    metrics_df = pd.DataFrame(metrics_rows).sort_values("Macro F1", ascending=False).reset_index(drop=True)

    artifacts = {
        "preprocessor": preprocessor,
        "models": trained_models,
        "metrics_df": metrics_df,
        "eval_details": eval_details,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": preprocessor.feature_names,
        "clean_df": df,
        "meta": {"data_hash": data_fingerprint(df_raw), "sklearn": sklearn.__version__},
    }
    if artifact_path:
        joblib.dump(artifacts, artifact_path)
    return artifacts


def load_or_train(df_raw: pd.DataFrame, fast_mode: bool, artifact_path: str) -> dict:
    """Use the cached artifacts only if they match the current data and scikit-learn version."""
    if fast_mode and os.path.exists(artifact_path):
        try:
            cached = joblib.load(artifact_path)
            meta = cached.get("meta", {})
            if meta.get("data_hash") == data_fingerprint(df_raw) and meta.get("sklearn") == sklearn.__version__:
                return cached
        except Exception:
            pass
    return train_and_evaluate_pipeline(df_raw, fast_mode=fast_mode, artifact_path=artifact_path)


def forecast_river_wqi(df_clean: pd.DataFrame, river_name: str, horizon_steps: int = 6):
    sub = df_clean.copy()
    if river_name != "All Rivers" and "River" in sub.columns:
        sub = sub[sub["River"] == river_name].copy()

    sub = sub.dropna(subset=["Date", "Quality_Score"]).sort_values("Date")
    ts = (
        sub.set_index("Date")[FORECAST_COLS]
        .resample("MS")
        .mean()
        .interpolate(method="linear")
        .dropna()
    )

    if len(ts) < 6:
        ts = (
            df_clean.dropna(subset=["Date", "Quality_Score"])
            .sort_values("Date")
            .set_index("Date")[FORECAST_COLS]
            .resample("MS")
            .mean()
            .interpolate(method="linear")
            .dropna()
        )

    dates = ts.index
    t_idx = np.arange(len(ts))
    months = dates.month.values
    X_ts = np.column_stack([
        t_idx,
        np.sin(2 * np.pi * months / 12.0),
        np.cos(2 * np.pi * months / 12.0),
    ])

    future_dates = pd.date_range(dates[-1] + pd.offsets.MonthBegin(1), periods=horizon_steps, freq="MS")
    future_t = np.arange(len(ts), len(ts) + horizon_steps)
    future_m = future_dates.month.values
    X_fut = np.column_stack([
        future_t,
        np.sin(2 * np.pi * future_m / 12.0),
        np.cos(2 * np.pi * future_m / 12.0),
    ])

    forecast_dict = {"Date": future_dates}
    for col in FORECAST_COLS:
        y_col = ts[col].values
        reg = Ridge(alpha=1.5)
        reg.fit(X_ts, y_col)
        preds = reg.predict(X_fut)
        resid_std = np.std(y_col - reg.predict(X_ts))
        if col == "Quality_Score":
            preds = np.clip(preds, 0, 100)
        elif col == "pH":
            preds = np.clip(preds, 4.0, 10.0)
        else:
            preds = np.maximum(0.0, preds)

        forecast_dict[f"{col}_Forecast"] = np.round(preds, 2)
        forecast_dict[f"{col}_Lower"] = np.round(np.maximum(0.0, preds - 1.28 * resid_std), 2)
        forecast_dict[f"{col}_Upper"] = np.round(preds + 1.28 * resid_std, 2)

    hist_df = ts.reset_index()
    hist_df["Type"] = "Historical"
    fut_df = pd.DataFrame(forecast_dict)
    fut_df["Type"] = "Forecast"
    return hist_df, fut_df
"""Part D — Churn model, leakage check, 16-model CV, imbalance handling, and profit thresholding."""

import json
import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CAT_CANDIDATES = ["line", "contract"]
ALL_CANDIDATES = NUMERIC_CANDIDATES + CAT_CANDIDATES


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("outputs/subscriber_features.csv")

    # Fill empty ticket counts with 0 before anything else
    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    y = df["churned"].astype(int)
    X = pd.get_dummies(df[ALL_CANDIDATES], columns=CAT_CANDIDATES, drop_first=True).astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Task 1: Split and lazy baseline
    lazy_pred = np.zeros(len(y_test), dtype=int)
    split_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_pred)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_pred, zero_division=0)), 4),
    }

    # Task 2: Hunt for leakage (11 features: 9 numeric candidates + 2 leak columns)
    leak_df = df[NUMERIC_CANDIDATES + ["retention_offer_declined"]].copy()
    leak_df["avg_resolution_hours"] = leak_df["avg_resolution_hours"].fillna(leak_df["avg_resolution_hours"].median())
    leak_df["cancellation_reason"] = (df["cancellation_reason"].fillna("").str.strip() != "").astype(int)

    leak_rows = []
    for col in NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]:
        auc = float(roc_auc_score(y, leak_df[col]))
        dir_free_auc = max(auc, 1.0 - auc)
        leak_rows.append({
            "feature": col,
            "single_feature_auc": round(dir_free_auc, 4),
            "flagged": bool(dir_free_auc >= 0.90),
        })
    pd.DataFrame(leak_rows).to_csv("outputs/leakage_scan.csv", index=False)

    # Clean vs with_leaks logistic regression comparison
    X_with_leaks = X.copy()
    X_with_leaks["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_with_leaks["cancellation_reason_present"] = (df["cancellation_reason"].fillna("").str.strip() != "").astype(float)
    Xl_train, Xl_test, _, _ = train_test_split(
        X_with_leaks, y, test_size=0.2, random_state=42, stratify=y
    )

    leak_comp = []
    for variant, Xtr, Xte in [("clean", X_train, X_test), ("with_leaks", Xl_train, Xl_test)]:
        pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        )
        pipe.fit(Xtr, y_train)
        probs = pipe.predict_proba(Xte)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        others = np.delete(abs_coefs, max_idx)
        leak_comp.append({
            "variant": variant,
            "test_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "largest_abs_coefficient": round(float(abs_coefs[max_idx]), 4),
            "median_abs_other_coefficients": round(float(np.median(others)), 4),
        })
    pd.DataFrame(leak_comp).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3: Compare 16 models with 5-fold StratifiedKFold CV
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    models = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=42)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=42)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=42)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]

    comp_rows = []
    for name, mdl in models:
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mdl)
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=["f1", "roc_auc", "accuracy"], return_train_score=True
        )
        f1_mean = float(np.mean(res["test_f1"]))
        f1_std = float(np.std(res["test_f1"], ddof=1))
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        comp_rows.append({
            "model": name,
            "cv_f1_mean": round(f1_mean, 4),
            "cv_f1_std": round(f1_std, 4),
            "cv_auc_mean": round(auc_mean, 4),
            "cv_auc_std": round(auc_std, 4),
            "cv_auc_low": round(auc_mean - 2 * auc_std, 4),
            "cv_auc_high": round(auc_mean + 2 * auc_std, 4),
            "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
            "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
            "fit_seconds_mean": round(float(np.mean(res["fit_time"])), 4),
        })
    pd.DataFrame(comp_rows).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4: Handle imbalance three ways
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
    split_baseline["smote_train_rows"] = int(len(X_smote))
    split_baseline["smote_train_churners"] = int(y_smote.sum())
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split_baseline, f, indent=2)

    imb_rows = []
    lr_none = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_scaled, y_train)
    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_train_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=42).fit(X_smote, y_smote)

    for strategy, clf in [("none", lr_none), ("class_weight_balanced", lr_bal), ("smote", lr_smote)]:
        preds = clf.predict(X_test_scaled)
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        imb_rows.append({
            "strategy": strategy,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        })
    pd.DataFrame(imb_rows).to_csv("outputs/imbalance_comparison.csv", index=False)

    # Task 5: Choose threshold by money (plain LR on test rows)
    test_probs = lr_none.predict_proba(X_test_scaled)[:, 1]
    y_test_arr = y_test.to_numpy()
    thresh_rows = []
    for t in [round(0.10 + 0.05 * i, 2) for i in range(13)]:
        pred_t = (test_probs >= t).astype(int)
        tp = int(np.sum((pred_t == 1) & (y_test_arr == 1)))
        fp = int(np.sum((pred_t == 1) & (y_test_arr == 0)))
        fn = int(np.sum((pred_t == 0) & (y_test_arr == 1)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        net_val = tp * 0.35 * 4800 - (tp + fp) * 500
        thresh_rows.append({
            "threshold": t,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "net_value_inr": round(net_val, 2),
        })
    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv("outputs/threshold_table.csv", index=False)

    best_nv_row = thresh_df.loc[thresh_df["net_value_inr"].idxmax()]
    max_f1 = thresh_df["f1"].max()
    best_f1_row = thresh_df.loc[thresh_df["f1"] == max_f1].sort_values("threshold").iloc[0]

    chosen_t = float(best_nv_row["threshold"])
    chosen_out = {
        "threshold": chosen_t,
        "net_value_inr": float(best_nv_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen_out, f, indent=2)

    # Task 6: Coefficients and out-of-fold churn scores
    coef_df = pd.DataFrame({
        "feature": list(X.columns),
        "coefficient": [round(float(c), 4) for c in lr_none.coef_[0]],
    })
    coef_df.to_csv("outputs/lr_coefficients.csv", index=False)

    oof_pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    oof_probs = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_probs_rounded = np.round(oof_probs, 4)

    def assign_band(p):
        if p >= chosen_t:
            return "High"
        if p >= chosen_t / 2.0:
            return "Medium"
        return "Low"

    scores_df = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": oof_probs_rounded,
        "risk_band": [assign_band(p) for p in oof_probs_rounded],
    })
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    tmp = scores_df.copy()
    tmp["churned"] = y.to_numpy()
    rows_per_band = {b: int((tmp["risk_band"] == b).sum()) for b in ["High", "Medium", "Low"]}
    churn_rate_per_band = {
        b: round(float(tmp.loc[tmp["risk_band"] == b, "churned"].mean()), 4)
        for b in ["High", "Medium", "Low"]
    }
    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part D complete.")
    print("Chosen threshold:", json.dumps(chosen_out, indent=2))
    print("OOF summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
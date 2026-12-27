"""Part A — Tasks 3, 4, 5, 6: Audit, validate, clean, and measure imputation trade-offs."""

import hashlib
import json
import os
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

MISSING_TOKENS = {"", "NA", "null", "None"}
SUBSCRIBER_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]


def is_missing_str(series):
    return series.str.strip().isin(MISSING_TOKENS)


def run_audit(raw_df, valid_plans):
    """Run the 14 required raw-data audit checks in exact order."""
    exact_dups = int(raw_df.duplicated().sum())
    dedup_exact = raw_df.drop_duplicates(keep="first")
    key_dups_after_exact = int(dedup_exact.duplicated(subset=["subscriber_id"]).sum())

    tenure_num = pd.to_numeric(raw_df["tenure_months"], errors="coerce")
    charges_num = pd.to_numeric(raw_df["monthly_charges_inr"], errors="coerce")
    billed_num = pd.to_numeric(raw_df["total_billed_inr"], errors="coerce")

    tenure_in_range = tenure_num.notna() & (tenure_num >= 1) & (tenure_num <= 72)
    charges_pos = charges_num.notna() & (charges_num > 0)
    valid_for_billing = tenure_in_range & charges_pos & billed_num.notna()
    billing_mismatch = int((billed_num[valid_for_billing] != tenure_num[valid_for_billing] * charges_num[valid_for_billing]).sum())

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")
    plan_trimmed = raw_df["plan_id"].str.strip()
    unknown_plan = int((~plan_trimmed.isin(MISSING_TOKENS) & ~plan_trimmed.isin(valid_plans)).sum())

    checks = [
        ("rows", len(raw_df)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(is_missing_str(raw_df["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_str(raw_df["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_str(raw_df["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_str(raw_df["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw_df["contract"].nunique())),
        ("city_distinct_raw", int(raw_df["city"].nunique())),
        ("tenure_out_of_range", int((tenure_num.notna() & ((tenure_num < 1) | (tenure_num > 72))).sum())),
        ("monthly_charges_not_positive", int((charges_num.notna() & (charges_num <= 0)).sum())),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", int(parsed_dates.isna().sum())),
        ("unknown_plan_id", unknown_plan),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


def clean_subscribers(raw_df, valid_plans):
    """Pure cleaning pipeline operating on a copy of raw_df."""
    df = raw_df.copy()

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].map(lambda x: re.sub(r"\s+", " ", str(x).strip()))

    # 2. Turn "", NA, null, None into missing except cancellation_reason
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace({"": np.nan, "NA": np.nan, "null": np.nan, "None": np.nan})

    # 3. Standardize text fields
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else np.nan)
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # 4. Drop exact duplicates, then stale key duplicates (keep latest last_updated; tie -> later row)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dropped = before_exact - len(df)

    before_key = len(df)
    df = df.sort_values("last_updated", kind="mergesort").drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_dropped = before_key - len(df)

    # 5. Reject missing or unknown plan_id
    rejected = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = ~missing_plan_mask & ~df["plan_id"].isin(valid_plans)

    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected.append(("subscriber", sid, "unknown_plan_id"))

    df = df.loc[~(missing_plan_mask | unknown_plan_mask)].copy()

    # 6. Numeric conversion and range/sign invalidation
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(int)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Impute and add boolean flags
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. signup_date parsing
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch flag (only when neither tenure nor charges were imputed)
    eligible = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = False
    df.loc[eligible, "billing_mismatch"] = (
        df.loc[eligible, "total_billed_inr"]
        != df.loc[eligible, "tenure_months"] * df.loc[eligible, "monthly_charges_inr"]
    )

    # 10. Sort, cast integers, select exact 19 columns
    df["tenure_months"] = df["tenure_months"].round().astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].round().astype(int)
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    clean_df = df[SUBSCRIBER_COLS].copy()

    log_counts = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
    }
    return clean_df, rejected, log_counts


def run_validation_report(raw_df, clean_path):
    """Validate raw and clean subscriber records and write outputs/validation_report.csv."""
    rows = []
    clean_str_df = pd.read_csv(clean_path, dtype=str, keep_default_na=False)

    for stage, df in [("raw", raw_df), ("clean", clean_str_df)]:
        counts = Counter()
        rows_with_any = 0
        for rec in df.to_dict(orient="records"):
            v = validate_record(rec, SCHEMA)
            if v:
                rows_with_any += 1
                for pair in v:
                    counts[pair] += 1
        for (field, rule), cnt in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": cnt})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})

    pd.DataFrame(rows).to_csv("outputs/validation_report.csv", index=False)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_imputation_experiment(clean_df):
    """Compare global_mean, global_median, and plan_median MAE on 200 hidden charges."""
    valid_df = clean_df.loc[~clean_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    holdout_idx = set(rng.sample(range(len(valid_df)), 200))

    train_mask = ~valid_df.index.isin(holdout_idx)
    train_df = valid_df.loc[train_mask]
    test_df = valid_df.loc[~train_mask]

    y_true = test_df["monthly_charges_inr"].to_numpy()
    pred_mean = np.full(len(test_df), train_df["monthly_charges_inr"].mean())
    pred_median = np.full(len(test_df), train_df["monthly_charges_inr"].median())
    plan_med = train_df.groupby("plan_id")["monthly_charges_inr"].median().to_dict()
    pred_plan = test_df["plan_id"].map(plan_med).to_numpy()

    results = [
        ("global_mean", round(float(np.mean(np.abs(y_true - pred_mean))), 2)),
        ("global_median", round(float(np.mean(np.abs(y_true - pred_median))), 2)),
        ("plan_median", round(float(np.mean(np.abs(y_true - pred_plan))), 2)),
    ]
    pd.DataFrame(results, columns=["strategy", "mae_inr"]).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    valid_plans = set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])

    # Task 3: Audit
    run_audit(raw_df, valid_plans)

    # Task 5: Clean subscribers (Run 1)
    clean_subs_path = "data/clean/subscribers.csv"
    clean_subs, rejected_rows, log_counts = clean_subscribers(raw_df, valid_plans)
    clean_subs.to_csv(clean_subs_path, index=False)
    sha1 = sha256_file(clean_subs_path)

    # Repeatability check (Run 2)
    clean_subs_2, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_subs_2.to_csv(clean_subs_path, index=False)
    sha2 = sha256_file(clean_subs_path)

    # Task 4: Validation report
    run_validation_report(raw_df, clean_subs_path)

    # Clean tickets
    valid_sub_ids = set(clean_subs["subscriber_id"])
    tickets_raw, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(tickets_raw)
    orphan_t_mask = ~tickets_df["subscriber_id"].isin(valid_sub_ids)
    for tid in tickets_df.loc[orphan_t_mask, "ticket_id"]:
        rejected_rows.append(("ticket", tid, "orphan_subscriber"))
    clean_tickets = tickets_df.loc[~orphan_t_mask].copy()
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)

    # Clean monthly usage
    usage_df = pd.read_csv("data/monthly_usage.csv")
    orphan_u_mask = ~usage_df["subscriber_id"].isin(valid_sub_ids)
    for row in usage_df.loc[orphan_u_mask, ["subscriber_id", "month"]].itertuples(index=False):
        rejected_rows.append(("monthly_usage", f"{row.subscriber_id}|{row.month}", "orphan_subscriber"))
    clean_usage = usage_df.loc[~orphan_u_mask].copy()
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    # Rejected rows & clean log
    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    clean_log = {
        **log_counts,
        "subscribers_out": len(clean_subs),
        "tickets_out": len(clean_tickets),
        "usage_rows_out": len(clean_usage),
        "rejected_tickets": int(orphan_t_mask.sum()),
        "rejected_usage_rows": int(orphan_u_mask.sum()),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    # Task 6: Imputation experiment
    run_imputation_experiment(clean_subs)

    print("Part A clean complete:", json.dumps(clean_log, indent=2))


if __name__ == "__main__":
    main()
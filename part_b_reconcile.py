"""Part B — Task 4: Reconcile SQLite, pandas, and DuckDB outputs and benchmark engines.

Note on rounding tolerance: SQL rounds a half away from zero while pandas rounds it to the
even digit, so the two engines can differ by 0.01 on an exact half (e.g., S1861 in q08:
SQLite -15.63 vs pandas -15.62). We therefore compare numeric columns with abs(a - b) <= 0.01 + 1e-9.
"""

import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


def dataframes_match(df_sql, df_other, atol=0.01 + 1e-9):
    if list(df_sql.columns) != list(df_other.columns) or len(df_sql) != len(df_other):
        return False
    a = df_sql.reset_index(drop=True)
    b = df_other.reset_index(drop=True)
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
            if not np.allclose(a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float), atol=atol, rtol=0, equal_nan=True):
                return False
        else:
            if not (a[col].astype(str) == b[col].astype(str)).all():
                return False
    return True


def pandas_q02(plans, subs):
    merged = plans.merge(subs, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda s: 100.0 * s.sum() / len(s)),
        )
        .sort_values("plan_id")
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = out["churn_rate_pct"].round(2)
    return out


def pandas_q03(plans, subs):
    merged = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    return (
        merged.groupby(["plan_id", "plan_name"], as_index=False)["subscriber_id"]
        .count()
        .rename(columns={"subscriber_id": "subscribers"})
        .sort_values("plan_id")
    )


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subs):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    out = df.loc[df["row_num"] <= 3, [
        "city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
    ]]
    return out.sort_values(["city", "row_num"]).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    oct_df = df.loc[df["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = (100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]).round(2)
    return oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].sort_values("subscriber_id").reset_index(drop=True)


DUCKDB_Q07 = """
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subs
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC
"""

DUCKDB_Q08 = """
WITH usage_win AS (
    SELECT
        subscriber_id,
        month,
        data_gb AS usage_oct_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_raw
    FROM usage
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
    ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
FROM usage_win
WHERE month = '2026-10'
ORDER BY subscriber_id ASC
"""


def main():
    # Copy q09 output to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    duckdb.register("subs", subs)
    duckdb.register("usage", usage)
    # q01 unpaged row count
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    q01_count = con.execute(
        """SELECT COUNT(*) FROM subscribers
           WHERE city IN ('Delhi', 'Pune')
             AND monthly_charges_inr BETWEEN 600 AND 900
             AND name LIKE 'A%'"""
    ).fetchone()[0]
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{q01_count}\n")

    # Reconciliation
    checks = [
        ("q02_plan_summary", "pandas", pandas_q02(plans, subs)),
        ("q03_plan_leftjoin", "pandas", pandas_q03(plans, subs)),
        ("q05_set_operations", "pandas", pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", pandas_q07(subs)),
        ("q08_usage_trend", "pandas", pandas_q08(usage)),
        ("q07_top_per_city", "duckdb", duckdb.sql(DUCKDB_Q07).df()),
    ]
    rec_rows = []
    for qname, engine, df_other in checks:
        df_sql = pd.read_csv(f"outputs/sql_{qname}.csv")
        rec_rows.append({
            "query": qname,
            "engine": engine,
            "rows_sql": len(df_sql),
            "rows_other": len(df_other),
            "match": dataframes_match(df_sql, df_other),
        })
    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # Engine timing comparison for q07 and q08
    sql_text = open("queries.sql", encoding="utf-8").read()
    q_map = {}
    import re
    parts = re.split(r"^-- name: (\w+)\s*$", sql_text, flags=re.M)
    for name, sql in zip(parts[1::2], parts[2::2]):
        q_map[name] = sql.strip().rstrip(";")

    timings = []
    for engine, query, fn in [
        ("sqlite", "q07_top_per_city", lambda: pd.read_sql_query(q_map["q07_top_per_city"], con)),
        ("sqlite", "q08_usage_trend", lambda: pd.read_sql_query(q_map["q08_usage_trend"], con)),
        ("pandas", "q07_top_per_city", lambda: pandas_q07(subs)),
        ("pandas", "q08_usage_trend", lambda: pandas_q08(usage)),
        ("duckdb", "q07_top_per_city", lambda: duckdb.sql(DUCKDB_Q07).df()),
        ("duckdb", "q08_usage_trend", lambda: duckdb.sql(DUCKDB_Q08).df()),
    ]:
        t0 = time.perf_counter()
        fn()
        elapsed = round(time.perf_counter() - t0, 6)
        timings.append({"engine": engine, "query": query, "seconds": elapsed})

    con.close()
    pd.DataFrame(timings).to_csv("outputs/engine_comparison.csv", index=False)
    print(rec_df.to_string(index=False))


if __name__ == "__main__":
    main()
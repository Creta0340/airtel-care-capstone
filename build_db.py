"""Part B — Tasks 1 & 2: Build constrained SQLite DB and verify all constraints."""

import os
import sqlite3
import pandas as pd


DB_PATH = "data/care.db"


def get_connection():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_data(con):
    plans = pd.read_csv("data/plans.csv")
    con.executemany(
        "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
        plans[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]].itertuples(index=False, name=None),
    )

    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    sub_rows = []
    for r in subs.itertuples(index=False):
        sub_rows.append((
            r.subscriber_id,
            r.name,
            str(r.phone),
            r.city,
            r.plan_id,
            r.contract,
            int(r.tenure_months),
            float(r.monthly_charges_inr),
            int(r.support_calls_30d),
            1 if r.autopay == "Yes" else 0,
            r.signup_date if r.signup_date != "" else None,
            r.cancellation_reason if r.cancellation_reason != "" else None,
            int(r.retention_offer_declined),
            int(r.churned),
        ))
    con.executemany(
        """INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        sub_rows,
    )

    agents = pd.read_csv("data/agents.csv")
    con.executemany(
        "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
        agents[["agent_id", "agent_name", "city", "hours_before", "hours_after"]].itertuples(index=False, name=None),
    )

    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    ticket_rows = []
    for r in tickets.itertuples(index=False):
        ticket_rows.append((
            r.ticket_id,
            r.subscriber_id,
            r.created_at,
            r.category,
            r.channel,
            r.priority,
            r.city,
            r.agent_id,
            float(r.resolution_hours) if r.resolution_hours != "" else None,
            r.text,
        ))
    con.executemany(
        """INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel,
            priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ticket_rows,
    )

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    con.executemany(
        "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
        usage[["subscriber_id", "month", "data_gb"]].itertuples(index=False, name=None),
    )
    con.commit()


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    results = []

    tests = [
        (
            "fk_unknown_plan",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned
            ) VALUES ('S9991', 'Test User', '9000000001', 'Delhi', 'P99', 'month-to-month', 12, 499, 0, 1, 0, 0)""",
        ),
        (
            "pk_duplicate",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned
            ) VALUES ('S0001', 'Dup User', '9000000002', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "unique_phone",
            f"""INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned
            ) VALUES ('S9992', 'Phone Dup', '{existing_phone}', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "not_null_name",
            """INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract, tenure_months,
                monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned
            ) VALUES ('S9993', NULL, '9000000003', 'Delhi', 'P01', 'month-to-month', 12, 299, 0, 1, 0, 0)""",
        ),
        (
            "fk_unknown_subscriber",
            """INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 12.0, 'test')""",
        ),
    ]

    for name, sql in tests:
        try:
            con.execute("BEGIN")
            con.execute(sql)
            con.rollback()
            results.append((name, False, "no error raised"))
        except sqlite3.IntegrityError as exc:
            con.rollback()
            results.append((name, True, str(exc)))

    # Sixth test: defaults
    con.execute("BEGIN")
    con.execute(
        """INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, autopay, retention_offer_declined, churned
        ) VALUES ('S9994', 'Default User', '9000000004', 'Delhi', 'P01', 'month-to-month', 12, 299, 1, 0, 0)"""
    )
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9994'"
    ).fetchone()
    con.rollback()
    results.append(("defaults", False, f"country={country};support_calls_30d={calls}"))

    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv(
        "outputs/constraint_tests.csv", index=False
    )


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = get_connection()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    load_data(con)
    run_constraint_tests(con)

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    con.close()
    print("Database built:", counts)


if __name__ == "__main__":
    main()
"""Part E5: Priority queue comparing urgency-only vs risk-aware ordering."""

import json
import os
import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    accepted = ext.loc[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]

    df = (
        accepted.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
    )
    df["u_rank"] = df["urgency"].map(URGENCY_RANK)
    df["r_rank"] = df["risk_band"].map(RISK_RANK)

    q_urgency = df.sort_values(["u_rank", "created_at", "ticket_id"]).head(25)
    q_risk = df.sort_values(["u_rank", "r_rank", "created_at", "ticket_id"]).head(25)

    q_risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False
    )

    churn_map = dict(zip(features["subscriber_id"], features["churned"]))
    base_rate = float(features["churned"].mean())

    urg_subs = q_urgency["subscriber_id"].unique()
    risk_subs = q_risk["subscriber_id"].unique()
    urg_churn_rate = float(sum(churn_map[s] for s in urg_subs) / len(urg_subs))
    risk_churn_rate = float(sum(churn_map[s] for s in risk_subs) / len(risk_subs))

    eval_out = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": int(len(urg_subs)),
        "urgency_only_churn_rate": round(urg_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(risk_subs)),
        "risk_aware_churn_rate": round(risk_churn_rate, 4),
        "risk_aware_lift": round(risk_churn_rate / base_rate, 2),
        "urgency_only_low_band_tickets": int((q_urgency["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(eval_out, f, indent=2)

    print("E5 complete:", json.dumps(eval_out, indent=2))


if __name__ == "__main__":
    main()
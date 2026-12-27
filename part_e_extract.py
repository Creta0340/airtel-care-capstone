"""Part E1: Validated ticket extraction with retry feedback and trade-off measurement."""

import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CAT_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    feedback = ""
    total_prompt_chars = 0
    last_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}. Return raw JSON only."
            continue

        problems = check(parsed)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}."
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].tolist()
    clean_texts = [clean_for_prompt(t) for t in raw_texts]
    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in clean_texts)
    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    tradeoff_rows = []
    results_2 = None

    for max_att in [1, 2, 3]:
        rows = [
            extract(tid, txt, max_att)
            for tid, txt in zip(tickets["ticket_id"], clean_texts)
        ]
        res_df = pd.DataFrame(rows)
        accepted = int((res_df["status"] == "accepted").sum())
        rejected = int((res_df["status"] == "rejected").sum())
        mean_attempts = round(float(res_df["attempts"].sum()) / len(res_df), 4)
        prompt_chars = int(res_df["prompt_chars"].sum())
        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_attempts,
            "prompt_chars": prompt_chars,
        })
        if max_att == 2:
            results_2 = res_df

    pd.DataFrame(tradeoff_rows).to_csv("outputs/extraction_tradeoff.csv", index=False)
    results_2[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False
    )

    merged = results_2.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc = merged.loc[merged["status"] == "accepted"].copy()
    expected_issue = acc["category"].map(CAT_MAP)
    agreement = float((acc["issue_type"] == expected_issue).mean())
    quality = {
        "accepted": int(len(acc)),
        "issue_type_agreement": round(agreement, 4),
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("E1 complete:", tradeoff_rows)


if __name__ == "__main__":
    main()
"""Part A — Task 2: Ingest tickets from the paginated, rate-limited mock API."""

import json
import os
import time
import requests
from mock_api import MockTicketAPI


def _request_page(api, page, per_page, headers, sleep):
    """Fetch one page with retry handling for 429 and Timeout; fail fast on 400/401."""
    failures = 0
    rate_limited = 0
    timeouts = 0
    wait_seconds = 0
    calls = 0

    while True:
        calls += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            failures += 1
            timeouts += 1
            if failures >= 5:
                raise RuntimeError(f"Page {page} failed after {failures} consecutive timeouts")
            delay = 2 ** (failures - 1)
            sleep(delay)
            wait_seconds += delay
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP {resp.status_code}: request rejected without retry")

        if resp.status_code == 429:
            failures += 1
            rate_limited += 1
            if failures >= 5:
                raise RuntimeError(f"Page {page} failed after {failures} consecutive 429s")
            retry_after = resp.headers.get("Retry-After")
            delay = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
            sleep(delay)
            wait_seconds += delay
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP {resp.status_code} on page {page}")

        return resp.json(), calls, rate_limited, timeouts, wait_seconds


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all pages from the ticket API, deduplicate by ticket_id, and return (rows, stats)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    raw_rows = []
    pages_with_data = 0
    api_calls = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0

    page = 1
    while True:
        data, calls, rl, to, wait = _request_page(api, page, per_page, headers, sleep)
        api_calls += calls
        rate_limited_429 += rl
        timeouts += to
        simulated_wait_seconds += wait

        if not data:
            break

        pages_with_data += 1
        raw_rows.extend(data)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(raw_rows) - len(unique_rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Test 401 handling without header through the same error handler
    auth_api = MockTicketAPI()
    auth_failure_status = None
    try:
        _request_page(auth_api, page=1, per_page=50, headers={}, sleep=lambda s: None)
    except RuntimeError as exc:
        if "401" in str(exc):
            auth_failure_status = 401
    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_api.calls > 1

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
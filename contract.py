"""Part E1: Single extraction contract used for both prompt generation and strict validation."""

import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "description": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "description": "string or null"},
    "product": {"type": "str", "nullable": True, "description": "string or null"},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "description": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "description": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "description": "boolean"},
    "amount_inr": {
        "type": "number",
        "nullable": True,
        "description": "number or null (a boolean is not a number)",
    },
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_spec = {k: v["description"] for k, v in CONTRACT.items()}
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("JSON root must be an object")
    return obj


def check(result):
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key '{key}'")
            continue
        val = result[key]
        if val is None:
            if not spec["nullable"]:
                problems.append(f"'{key}' cannot be null")
            continue

        t = spec["type"]
        if t == "str" and not isinstance(val, str):
            problems.append(f"'{key}' must be a string")
            continue
        if t == "bool" and not isinstance(val, bool):
            problems.append(f"'{key}' must be a boolean")
            continue
        if t == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            problems.append(f"'{key}' must be a number")
            continue

        if "allowed" in spec and val not in spec["allowed"]:
            problems.append(f"'{key}' value '{val}' not in {spec['allowed']}")
    return problems
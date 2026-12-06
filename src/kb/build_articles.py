"""Генерация синтетической базы знаний по таксономии."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

UNANSWERABLE_SUBINTENTS = {"off_topic", "greeting", "acknowledgment"}

STEP_TEMPLATES: dict[str, list[str]] = {
    "network_quality": [
        "Ask the customer which areas and times they see dropped calls or weak signal.",
        "Confirm device model and whether Wi-Fi calling is enabled.",
        "Guide the customer to toggle Airplane Mode off and on, then retest voice calls.",
        "Check for known network maintenance in the customer's area using internal tools.",
        "If issues persist, create a network trouble ticket and share reference {TICKET_ID}.",
    ],
    "data_connectivity": [
        "Verify mobile data is enabled and the correct SIM is selected for data.",
        "Confirm APN settings match the standard profile {APN_NAME}.",
        "Ask the customer to restart the device and test speed in a different location.",
        "Check if data limit or throttle applies on plan {PLAN_NAME}.",
        "Escalate to tier-2 if APN reset does not restore connectivity.",
    ],
    "billing_dispute": [
        "Verify account identity before discussing charges.",
        "Pull itemized charges for the billing period in question.",
        "Compare charges against plan features and active add-ons.",
        "Initiate dispute review if charge category is unrecognized.",
        "Communicate expected review timeline {SLA_HOURS} without promising a refund amount.",
    ],
    "billing_inquiry": [
        "Confirm account and explain current balance and due date.",
        "Walk through payment options available on the account.",
        "Send a link to the self-service bill explanation portal.",
    ],
    "account_access": [
        "Follow identity verification policy before account changes.",
        "If PIN fails, offer alternate verification methods per policy.",
        "Reset access credentials only after successful verification.",
    ],
    "sim_card": [
        "Confirm SIM type (physical/eSIM) and activation status.",
        "For replacement, verify eligibility and shipping address on file.",
        "Guide activation steps for new SIM without sharing PUK unless verified.",
    ],
    "roaming": [
        "Confirm destination country and dates of travel.",
        "Check whether an international roaming add-on is active.",
        "Enable roaming features if eligible and explain roaming rates use placeholders only.",
        "Advise to disable data roaming if the customer wants to avoid charges abroad.",
    ],
    "plan_change": [
        "Review current plan features and customer usage patterns.",
        "Present eligible plan options using {PLAN_NAME} placeholders only.",
        "Confirm customer consent before applying plan changes.",
        "Send confirmation summary after change is processed.",
    ],
    "technical_support": [
        "Identify device model and OS version.",
        "Walk through restart and software update checks.",
        "Guide settings relevant to the reported symptom.",
        "Collect diagnostic logs if the issue continues after basic steps.",
    ],
    "service_cancellation": [
        "Acknowledge cancellation request and verify account holder.",
        "Document stated reasons without arguing; offer retention only per approved offers.",
        "Process cancellation if customer confirms after retention options.",
    ],
    "device_setup": [
        "Confirm new device type and whether number port is requested.",
        "Guide initial setup steps and voicemail configuration.",
        "Schedule port-in if applicable and share expected timeline {SLA_HOURS}.",
    ],
    "general_inquiry": [
        "Clarify whether the customer has a technical issue to troubleshoot.",
        "Route to appropriate queue if a substantive issue is identified.",
    ],
}


def build_article(intent: str, sub: str, idx: int) -> dict:
    steps_src = STEP_TEMPLATES.get(intent, STEP_TEMPLATES["general_inquiry"])
    steps = [
        {"step_id": f"s{i+1}", "text": t}
        for i, t in enumerate(steps_src)
    ]
    doc_id = f"KB-{idx:04d}"
    return {
        "doc_id": doc_id,
        "title": f"{intent}: {sub}".replace("_", " ").title(),
        "intent": intent,
        "sub_intent": sub,
        "symptoms": [
            f"Customer reports issue related to {sub.replace('_', ' ')}",
            f"User mentions {intent.replace('_', ' ')} concern",
            f"Help needed with {sub.replace('_', ' ')} scenario",
        ],
        "preconditions": {"device_type": "any", "os": "any", "roaming": "any", "plan_type": "any"},
        "steps": steps,
        "limitations": "Synthetic article; verify against live policy before customer-facing use.",
        "escalation": {"when": "Customer remains blocked after all steps", "queue": "tier2"},
        "forbidden": ["Do not promise specific refund amounts", "Do not quote exact prices"],
        "hard_negatives": [],
        "placeholders": ["{APN_NAME}", "{SLA_HOURS}", "{PLAN_NAME}", "{TICKET_ID}"],
        "version": 1,
        "source": "synthetic",
        "lang": "en",
        "generation": {"model": "template", "prompt_id": "kb_v1", "seed": 42},
        "review": {"status": "reviewed", "reviewer_id": "auto", "date": "2026-12-06"},
    }


def build_kb(out_path: Path, manifest_path: Path) -> int:
    tax = yaml.safe_load((ROOT / "configs" / "taxonomy.yaml").read_text(encoding="utf-8"))
    coverage = {"unanswerable_sub_intents": sorted(UNANSWERABLE_SUBINTENTS), "U": []}
    articles = []
    idx = 1
    for intent, meta in tax["intents"].items():
        subs = meta["sub_intents"]
        for sub in subs:
            if sub in UNANSWERABLE_SUBINTENTS:
                coverage["U"].append({"intent": intent, "sub_intent": sub})
                continue
            for variant in range(3):
                art = build_article(intent, sub, idx)
                art["symptoms"][0] = (
                    f"Variant {variant + 1}: customer needs help with "
                    f"{sub.replace('_', ' ')} under {intent.replace('_', ' ')}"
                )
                articles.append(art)
                idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for art in articles:
            f.write(json.dumps(art, ensure_ascii=False) + "\n")
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2)
    return len(articles)


if __name__ == "__main__":
    n = build_kb(ROOT / "kb" / "articles.jsonl", ROOT / "kb" / "coverage_manifest.json")
    print(f"Wrote {n} articles")
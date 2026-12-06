from src.routing.router import route


def test_high_urgency_escalates():
    r = route("billing_dispute", "unexpected_charge", "high", 0.9, text="emergency double charge")
    assert r.escalate
    assert r.priority == "P1"


def test_low_confidence_manual_triage():
    r = route("network_quality", "dropped_calls", "low", 0.2, text="calls drop")
    assert r.queue == "manual_triage"
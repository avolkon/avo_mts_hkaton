from src.models.ner import entities_to_bio, extract_entities_rules


def test_extract_device_entity():
    ents = extract_entities_rules("I have an iPhone 12 Pro")
    assert any(e["type"] == "DEVICE" for e in ents)


def test_entities_to_bio_produces_tags():
    text = "slow data since yesterday"
    pairs = entities_to_bio(text, extract_entities_rules(text))
    assert len(pairs) == len(text.split())
    assert all(len(t) == 2 for t in pairs)
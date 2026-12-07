from care import contextual_information
from engine import HealthLens, MODELS

def test_shoulder_context_bilingual():
    engine = HealthLens()
    for text in ("Me duele el hombro", "My shoulder hurts"):
        result = engine.analyze(text, MODELS[0])
        assert result["topic"] == "musculoskeletal"
        output = contextual_information(text, result)
        assert "paracetamol" in output
        assert "orthopedics" in output
        assert "003171" in output
        assert "not a personal treatment recommendation" in output

def test_warning_and_abstention_do_not_retrieve_drugs():
    for state in ("warning", "abstain"):
        output = contextual_information("Me duele el hombro", {"state": state})
        assert "paracetamol" not in output

def test_context_precaution_and_mismatch():
    result = {"state": "topic", "topic": "musculoskeletal"}
    for text in ("Me duele el hombro y tengo falta de aire", "Me duele el hombro y estoy embarazada", "Me duele el hombro tras una caída", "Me duele el hombro y tengo dolor de cabeza"):
        assert "paracetamol" not in contextual_information(text, result)
    assert "paracetamol" not in contextual_information("Me duele el hombro", {"state": "topic", "topic": "skin"})

def test_context_requires_explicit_anchor():
    result = {"state": "topic", "topic": "digestive"}
    assert "antiácidos" not in contextual_information("Tengo dolor de barriga", result)
    assert "antiácidos" in contextual_information("Tengo acidez", result)

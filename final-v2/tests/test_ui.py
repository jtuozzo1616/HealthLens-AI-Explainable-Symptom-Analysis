"""Smoke tests for the presentation layer."""
from app import build, clear_analysis, READY, CARE_READY, analyze_with_resources
from engine import MODELS

def test_ui_build_and_named_panels():
    demo = build()
    ids = {component.get("props", {}).get("elem_id") for component in demo.config["components"]}
    assert {"hl-hero", "hl-emergency", "hl-workspace", "hl-result", "hl-care", "hl-analyze", "hl-clear"}.issubset(ids)

def test_clear_resets_all_outputs():
    assert clear_analysis() == ("", READY, {}, CARE_READY)

def test_ui_keeps_warning_and_contextual_resources():
    _, warning, resources = analyze_with_resources("I cannot breathe", MODELS[0])
    assert warning["state"] == "warning"
    assert "911" in resources
    _, result, resources = analyze_with_resources("Me duele el hombro", MODELS[0])
    assert result["topic"] == "musculoskeletal"
    assert "paracetamol" in resources

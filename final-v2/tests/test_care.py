from care import care_information, SPECIALTIES, EMERGENCY_HTML, OTC_LIBRARY
from engine import TOPICS

def test_all_topics_have_specialty_examples():
    assert set(SPECIALTIES) == set(TOPICS)
    for topic in TOPICS:
        output = care_information({"state": "topic", "topic": topic})
        assert SPECIALTIES[topic] in output
        assert "not a referral" in output

def test_warning_overrides_specialty():
    output = care_information({"state": "warning", "topic": "skin"})
    assert "911" in output
    assert SPECIALTIES["skin"] not in output
    assert "No medication" in output

def test_abstention_has_no_specialty():
    for result in ({}, {"state": "abstain"}, {"state": "topic", "topic": "invalid"}):
        assert "No individualized guidance" in care_information(result)

def test_emergency_link_is_manual_and_us_specific():
    assert 'href="tel:911"' in EMERGENCY_HTML
    assert "United States" in EMERGENCY_HTML
    assert "does not dispatch" in EMERGENCY_HTML

def test_medication_library_is_independent():
    assert "not selected by the AI" in OTC_LIBRARY
    assert "Ask a pharmacist" in OTC_LIBRARY
    assert "Drug Facts" in OTC_LIBRARY

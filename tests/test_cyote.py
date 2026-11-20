import pytest

from src.cti.cyote import map_technique_name, parse_cyote


VOCABULARY = {
    "data destruction": "T1485",
    "scripting": "T1059",
    "valid accounts": "T1078",
    "unknown catalog name": "T9999",
}


def _techniques():
    return [
        {
            "CaseStudyTechniqueId": 1,
            "CaseStudyId": 7,
            "MITRE_TechniqueId": 9,
            "Technique_Name": "Data Destruction",
        },
        {
            "CaseStudyTechniqueId": 2,
            "CaseStudyId": 7,
            "MITRE_TechniqueId": 45,
            "Technique_Name": "Scripting",
        },
        {
            "CaseStudyTechniqueId": 3,
            "CaseStudyId": 7,
            "MITRE_TechniqueId": 99,
            "Technique_Name": "Unsupported ICS Name",
        },
    ]


def _timing():
    return [
        {
            "CaseStudyObservableTimingId": 1,
            "CaseStudyID": 7,
            "UTC_Time": "2020-01-02T00:00:00Z",
            "D_Notation": "D-2",
            "MITRE_TechniqueID": 9,
            "TimingOrder": 2,
        },
        {
            "CaseStudyObservableTimingId": 2,
            "CaseStudyID": 7,
            "UTC_Time": "2020-01-01T00:00:00Z",
            "D_Notation": "D-3",
            "MITRE_TechniqueID": 45,
            "TimingOrder": 1,
        },
        {
            "CaseStudyObservableTimingId": 3,
            "CaseStudyID": 7,
            "UTC_Time": "2020-01-03T00:00:00Z",
            "D_Notation": "D-1",
            "MITRE_TechniqueID": 99,
            "TimingOrder": 3,
        },
    ]


def test_parsing_orders_by_timing_order_and_filters_unknown():
    corpus = parse_cyote(_techniques(), _timing(), VOCABULARY)
    incident = corpus["incidents"][0]
    assert incident["incident_id"] == "CYOTE-7"
    assert incident["techniques"] == ["T1059", "T1485"]
    assert [r["timing_order"] for r in incident["ordering_evidence"]] == [1, 2, 3]
    assert incident["unmapped_technique_names"] == ["Unsupported ICS Name"]


def test_public_provenance_is_explicit_and_not_training():
    corpus = parse_cyote(_techniques(), _timing(), VOCABULARY)
    assert corpus["training_corpus"] is False
    assert corpus["provenance_class"] == "PUBLIC_INCIDENT_RECONSTRUCTION"
    provenance = corpus["incidents"][0]["provenance"]
    assert provenance["claims_raw_telemetry"] is False
    assert "not raw telemetry" in provenance["notes"]
    assert any("github.com/idaholab/Insights" in url for url in provenance["source_urls"])


def test_malformed_technique_record_rejected():
    bad = [{"CaseStudyId": 7, "MITRE_TechniqueId": 9}]
    with pytest.raises(ValueError, match="missing"):
        parse_cyote(bad, _timing(), VOCABULARY)


def test_malformed_timing_record_rejected():
    bad = [{"CaseStudyID": 7}]
    with pytest.raises(ValueError, match="missing"):
        parse_cyote(_techniques(), bad, VOCABULARY)


def test_alias_mapping_is_vocabulary_bound():
    assert map_technique_name("Scripting", VOCABULARY) == "T1059"
    assert map_technique_name("Valid Accounts", VOCABULARY) == "T1078"
    assert map_technique_name("Some Unknown ICS Name", VOCABULARY) is None

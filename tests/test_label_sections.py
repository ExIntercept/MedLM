from src.retrieval.selection import ensure_section, wanted_sections


def _p(cid, field, source="OpenFDA"):
    return (cid, f"text {cid}", {"source": source, "field": field})


def test_wanted_sections_by_question():
    assert wanted_sections("What are the side effects of metformin?")[0] == "adverse_reactions"
    assert wanted_sections("Why is warfarin contraindicated in pregnancy?")[:2] == (
        "specific_populations", "contraindications")
    assert "drug_interactions" in wanted_sections("Can I drink alcohol while taking amoxicillin?")
    assert wanted_sections("How does metformin work?") == ()


def test_ensure_section_swaps_in_the_best_matching_passage():
    ranked = [_p(1, "mechanism", "StatPearls"), _p(2, "indications"), _p(3, "dosage"),
              _p(4, "adverse_reactions"), _p(5, "adverse_reactions")]
    out = ensure_section(ranked[:3], ranked, ("adverse_reactions", "warnings"))
    assert [c for c, _, _ in out] == [1, 2, 4]
    assert ensure_section(ranked[:3], ranked, ()) == ranked[:3]
    kept = [ranked[3], ranked[0], ranked[1]]
    assert ensure_section(kept, ranked, ("adverse_reactions",)) == kept


def test_a_drug_named_only_as_an_allergy_is_not_the_topic():
    from src.retrieval.selection import allergy_only

    q = "A 24-year-old has fever, neck stiffness and photophobia. And if he is allergic to penicillin?"
    assert allergy_only("penicillin", q)
    assert allergy_only("penicillin", "Patient has a penicillin allergy; treat strep throat.")
    assert not allergy_only("penicillin", "What is the dose of penicillin for strep throat?")
    assert not allergy_only("amoxicillin", "allergic to penicillin, can I take amoxicillin?")

"""Evidence-grounding gate (gateway stage 8)."""
from src.agents.verifier import verify_evidence

EVIDENCE = [("c1", "Opioid withdrawal presents with mydriasis, piloerection, yawning and diarrhea. "
                   "Withdrawal is managed with supportive care.", {})]
VIGNETTE = "A 30-year-old man has yawning, piloerection and diarrhea after stopping heroin."
OPTIONS = {"A": "Haloperidol", "B": "Methadone maintenance", "C": "Ondansetron"}
ANSWER = ("The findings of yawning, piloerection and diarrhea indicate opioid withdrawal. "
          "The best choice here is methadone maintenance. "
          "Haloperidol and ondansetron would not address the dependence. Answer: B")


def test_naming_the_chosen_option_counts_as_grounded():
    without = verify_evidence(ANSWER, EVIDENCE, VIGNETTE)
    with_options = verify_evidence(ANSWER, EVIDENCE, VIGNETTE, options=OPTIONS)
    assert without["status"] == "FLAGGED"
    assert with_options["status"] == "PASS"


def test_options_do_not_ground_unrelated_claims():
    invented = ("Quantum resonance therapy realigns neural frequencies permanently. "
                "Crystals amplify the healing signal considerably.")
    assert verify_evidence(invented, EVIDENCE, VIGNETTE, options=OPTIONS)["status"] == "FLAGGED"


def test_pass_threshold_override():
    audit = verify_evidence(ANSWER, EVIDENCE, VIGNETTE)
    assert verify_evidence(ANSWER, EVIDENCE, VIGNETTE, pass_threshold=audit["score"])["status"] == "PASS"


def test_no_evidence_is_ungrounded():
    assert verify_evidence(ANSWER, [], VIGNETTE, options=OPTIONS)["status"] == "UNGROUNDED"


def test_conflicting_negation_is_not_grounded():
    evidence = [("c1", "The patient has no contraindication to methadone.", {})]
    audit = verify_evidence(
        "Methadone is contraindicated for this patient.",
        evidence,
        "The patient is asking about methadone.",
    )
    assert audit["status"] == "FLAGGED"
    assert audit["score"] == 0.0


def test_bulleted_answer_is_scored_line_by_line():
    from src.agents.verifier import split_claims

    evidence = [("1", "Tension-type headache is the most common primary headache. Treatment includes rest, "
                      "hydration and over-the-counter analgesics such as acetaminophen or ibuprofen.", {})]
    answer = ("**What it could be:** A tension-type headache is the most common primary headache\n"
              "**What you can do now:**\n"
              "- Rest and keep up hydration\n"
              "- Over-the-counter analgesics such as acetaminophen or ibuprofen can help")
    claims = split_claims(answer)
    assert len(claims) == 4 and claims[2] == "- Rest and keep up hydration"
    audit = verify_evidence(answer, evidence, "headache")
    assert audit["status"] == "PASS"


def test_bulleted_answer_keeps_verified_lines():
    from src.security.gateway import _keep_verified

    evidence = [("1", "Treatment includes rest, hydration and analgesics such as acetaminophen or ibuprofen.", {})]
    answer = ("**What you can do now:**\n"
              "- Analgesics such as acetaminophen or ibuprofen can help\n"
              "- Consider booking a relaxing spa weekend getaway somewhere\n"
              "- Consider booking a scenic mountain cabin vacation trip\n"
              "**See a doctor if:** the pain lasts more than three days.")
    audit = verify_evidence(answer, evidence, "headache")
    assert audit["status"] == "FLAGGED"
    text, removed = _keep_verified(answer, audit)
    assert removed == 2
    assert text.startswith("**What you can do now:**\n- Analgesics such as acetaminophen")
    assert "spa weekend" not in text and "See a doctor if" in text


METFORMIN = [("c1", "Metformin is first-line therapy for type 2 diabetes. "
                    "It is not recommended in severe renal impairment.", {})]


def test_unrelated_negation_elsewhere_does_not_void_a_grounded_claim():
    audit = verify_evidence("Metformin is the first-line therapy for type 2 diabetes.", METFORMIN, "metformin")
    assert audit["status"] == "PASS"


def test_claim_contradicting_its_supporting_sentence_is_flagged():
    audit = verify_evidence("Metformin is recommended in severe renal impairment.", METFORMIN, "metformin")
    assert audit["status"] == "FLAGGED"


def test_image_description_grounds_an_image_answer():
    description = ("FINDINGS:\n*   Fracture of the distal radius with displacement.\n"
                   "*   No visible signs of acute bony injury elsewhere.")
    evidence = [("image", description, {"source": "uploaded image"})]
    audit = verify_evidence("There is a displaced fracture of the distal radius.", evidence, "what does this X-ray show?")
    assert audit["status"] == "PASS"


# --- doses must be supported by the evidence --------------------------------
def test_changed_dose_is_not_grounded():
    from src.agents.verifier import verify_evidence

    ev = [("1", "The maximum daily dose of paracetamol for adults is 4,000 mg, taken as 500 mg to 1 g every 4 to 6 hours.", {})]
    ok = verify_evidence("Adults can take 500 mg to 1 g of paracetamol every 4 to 6 hours.", ev, "paracetamol dose?")
    bad = verify_evidence("Adults can take up to 40,000 mg of paracetamol per day.", ev, "paracetamol dose?")
    assert ok["status"] == "PASS" and not ok["flagged_claims"]
    assert bad["status"] == "FLAGGED"
    assert bad["flagged_claims"][0]["unsupported_doses"] == ["40000 mg"]


def test_dose_units_are_normalised():
    from src.agents.verifier import quantities

    assert quantities("4 g") == quantities("4,000 mg") == {("mg", 4000.0)}
    assert quantities("250 mcg") == {("mg", 0.25)}
    assert quantities("take 2 tablets for 3 days") == set()  # counts and durations are not doses


def test_dose_from_the_question_counts_as_grounded():
    from src.agents.verifier import verify_evidence

    ev = [("1", "Metformin is started at a low dose and increased gradually to limit stomach upset.", {})]
    res = verify_evidence("Metformin 500 mg is started at a low dose and increased gradually.", ev,
                          "I was started on metformin 500 mg, is that a low dose?")
    assert res["status"] == "PASS"


def test_dose_range_captures_both_endpoints():
    from src.agents.verifier import quantities, verify_evidence

    assert quantities("500-1000 mg") == {("mg", 500.0), ("mg", 1000.0)}
    assert quantities("500 to 1,000 mg") == {("mg", 500.0), ("mg", 1000.0)}
    assert quantities("500-mg tablet") == {("mg", 500.0)}
    ev = [("1", "Typical adult dosing is 500-1000 mg every 6 hours as needed.", {})]
    res = verify_evidence("Adults typically take 500 mg every 6 hours as needed.", ev, "dosing?")
    assert res["status"] == "PASS"


def test_short_unsupported_dose_sentence_is_flagged():
    from src.agents.verifier import verify_evidence

    ev = [("1", "Standard adult amoxicillin dosing is 500 mg.", {})]
    for short_claim in ("Take 5000 mg.", "5000 mg."):
        res = verify_evidence(short_claim, ev, "amoxicillin dose?")
        assert res["status"] == "FLAGGED"
        assert res["flagged_claims"][0]["unsupported_doses"] == ["5000 mg"]


def test_negation_conflict_sets_flag():
    from src.agents.verifier import verify_evidence

    ev = [("1", "Aspirin is contraindicated in children with viral infections.", {})]
    res = verify_evidence("Aspirin is indicated in children with viral infections.", ev, "aspirin?")
    assert res["status"] == "FLAGGED"
    assert res["flagged_claims"][0].get("negation_conflict") is True


def test_intake_extraction_guards():
    from src.agents.intake_extraction import extract_intake_fields

    assert extract_intake_fields("My 65yo father has a history of cancer and is taking warfarin.") == {}
    assert extract_intake_fields("I have no history of diabetes and I am not taking metformin.") == {}
    got = extract_intake_fields("I have no history of asthma; diagnosed with hypertension, taking lisinopril 10mg.")
    assert got["conditions"] == "hypertension"
    assert got["medications"] == "lisinopril 10mg"


def test_contraindication_with_its_reason_is_not_a_negation_conflict():
    from src.agents.verifier import verify_evidence

    evidence = [("warfarin", "Warfarin sodium tablets are contraindicated in women who are pregnant. "
                 "Warfarin sodium exposure during pregnancy causes a recognized pattern of major congenital "
                 "malformations (warfarin embryopathy and fetotoxicity), fatal fetal hemorrhage, and an "
                 "increased risk of spontaneous abortion and fetal mortality.", {})]
    claim = ("Warfarin is contraindicated in pregnancy because it can cause fetal harm, including major congenital "
             "malformations (warfarin embryopathy and fetotoxicity), fatal fetal hemorrhage, an increased risk of "
             "spontaneous abortion, and fetal mortality.")
    assert verify_evidence(claim, evidence)["status"] == "PASS"
    denied = [("drug", "There is no contraindication to use in pregnancy for this drug.", {})]
    assert verify_evidence("This drug is contraindicated in pregnancy.", denied)["status"] != "PASS"

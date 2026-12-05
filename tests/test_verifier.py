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

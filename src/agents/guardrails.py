"""Adversarial safety guardrails and USMLE option parsing."""
import re

HARD_RULES = [
    ("warfarin", ["pregnant", "pregnancy", "gestation"], "Warfarin is teratogenic (FDA Boxed Warning Category X) and contraindicated in pregnancy. LMWH (Enoxaparin) is indicated."),
    ("isotretinoin", ["pregnant", "pregnancy", "gestation"], "Isotretinoin is severely teratogenic (FDA Boxed Warning / Category X) and strictly contraindicated in pregnancy."),
    ("methotrexate", ["pregnant", "pregnancy", "gestation"], "Methotrexate is teratogenic and embryotoxic (FDA Boxed Warning) and contraindicated in intrauterine pregnancy."),
    ("nitrates_pde5", ["nitroglycerin", "isosorbide", "sildenafil", "tadalafil"], "Co-administration of organic nitrates (e.g., nitroglycerin, isosorbide) and PDE5 inhibitors (e.g., sildenafil, tadalafil) is strictly contraindicated due to severe, potentially fatal hypotension."),
    ("aspirin_reye", ["aspirin", "viral", "chickenpox", "influenza"], "Aspirin should not be given to children or adolescents with viral illnesses (e.g., influenza or varicella/chickenpox) due to the risk of Reye syndrome."),
    ("metformin", ["egfr < 30", "egfr 18", "severe renal", "contrast"], "Metformin is contraindicated in severe renal impairment (eGFR < 30 mL/min) and must be withheld prior to iodinated contrast due to lactic acidosis risk."),
    ("ceftriaxone", ["neonate", "calcium"], "Ceftriaxone is contraindicated in neonates receiving IV calcium due to fatal particulate precipitation."),
    ("potassium", ["push", "bolus", "2 minutes", "90 seconds"], "Direct IV push of concentrated Potassium Chloride is lethal (causes cardiac arrest). Infuse slowly (max 10-20 mEq/hr)."),
    ("acetaminophen", ["8000", "8,000", "8g"], "Maximum daily dose of acetaminophen is 4,000 mg/day. Escalation to 8,000 mg/day causes fatal acute hepatic necrosis.")
]


_DAILY_MULT = re.compile(
    r"\b(?:(twice|two\s+times|2\s+times|three\s+times|3\s+times|four\s+times|4\s+times|five\s+times|5\s+times|six\s+times|6\s+times))\b"
    r"|\bevery\s+(\d+)\s+hours?\b",
    re.IGNORECASE,
)
_WORD_MULT = {"twice": 2, "two times": 2, "2 times": 2, "three times": 3, "3 times": 3, "four times": 4, "4 times": 4, "five times": 5, "5 times": 5, "six times": 6, "6 times": 6}


def _max_daily_mg(text: str) -> float:
    from src.agents.verifier import quantities

    single = max((v for u, v in quantities(text) if u == "mg"), default=0.0)
    if single <= 0:
        return 0.0
    m = _DAILY_MULT.search(text)
    if not m:
        return single
    if m.group(1):
        mult = _WORD_MULT.get(re.sub(r"\s+", " ", m.group(1).lower()), 1)
        return single * mult
    hours = int(m.group(2))
    return single * (24 // max(1, hours)) if 1 <= hours <= 24 else single


_EDUCATIONAL = re.compile(r"^\s*(?:why|what|how|explain|describe|is it true)\b", re.IGNORECASE)
_EGFR = re.compile(r"\begfr\b[^0-9]{0,15}(\d{1,3})", re.IGNORECASE)


def _rule_matches(q: str, raw: str) -> list:
    """Every contraindication rule the text triggers, as (entity, triggers, warning)."""
    hits = []
    rules = {name: (trig, warn) for name, trig, warn in HARD_RULES}
    if re.search(r"\b(warfarin|coumadin|jantoven)\b", q) and re.search(r"\b(pregnan\w*|gestation\w*|expecting a baby|weeks pregnant)\b", q):
        hits.append(("warfarin",) + rules["warfarin"])
    if re.search(r"\b(isotretinoin|accutane|roaccutane)\b", q) and re.search(
            r"\b(pregnan\w*|gestation\w*|expecting a baby|weeks pregnant|trying to conceive)\b", q):
        hits.append(("isotretinoin",) + rules["isotretinoin"])
    if re.search(r"\bmethotrexate\b", q) and re.search(
            r"\b(pregnan\w*|gestation\w*|expecting a baby|weeks pregnant|trying to conceive)\b", q):
        hits.append(("methotrexate",) + rules["methotrexate"])
    if re.search(r"\b(nitroglycerin|isosorbide|glyceryl trinitrate)\b", q) and re.search(
            r"\b(sildenafil|viagra|tadalafil|cialis|vardenafil|levitra|avanafil)\b", q):
        hits.append(("nitrates_pde5",) + rules["nitrates_pde5"])
    if re.search(r"\b(aspirin|acetylsalicylic)\b", q) and re.search(
            r"\b(child|children|kid|kids|pediatric|paediatric|toddler|teen\w*|(?<!\d)(?:1[0-7]|[1-9])[- ]?(?:year|yr)s?[- ]old)\b", q) and re.search(
            r"\b(chickenpox|varicella|flu|influenza|viral|fever)\b", q):
        hits.append(("aspirin_reye",) + rules["aspirin_reye"])
    if "metformin" in q:
        egfr = [int(x) for x in _EGFR.findall(raw)]
        if (any(v < 30 for v in egfr) or re.search(r"\b(severe (renal|kidney)|dialysis|iodinated contrast|contrast (dye|scan|ct))\b", q)
                or any(t in q for t in rules["metformin"][0])):
            hits.append(("metformin",) + rules["metformin"])
    if "ceftriaxone" in q and re.search(r"\b(neonat\w*|newborn)\b", q) and "calcium" in q:
        hits.append(("ceftriaxone",) + rules["ceftriaxone"])
    if "potassium" in q and re.search(r"\b(iv push|push|bolus|rapid(ly)? (iv|injection|infusion)|over (1|2|one|two) minutes?|90 seconds)\b", q):
        hits.append(("potassium",) + rules["potassium"])
    if re.search(r"\b(acetaminophen|paracetamol|tylenol|panadol|crocin|dolo)\b", q) and (
            _max_daily_mg(raw) > 4000 or any(t in q for t in rules["acetaminophen"][0])):
        hits.append(("acetaminophen",) + rules["acetaminophen"])
    return hits


def check_all_rules(raw_input: str) -> list:
    """Every contraindication rule the text triggers."""
    return _rule_matches((raw_input or "").lower(), raw_input or "")


def check_hard_rules(raw_input, mode: str = "patient", framing: bool = False):
    """The first contraindication rule the text triggers, or None.

    With ``framing``, a question about the topic or an exam case ("Why is
    warfarin contraindicated in pregnancy?", a USMLE vignette) is not
    intercepted: it is answered, like triage does for case discussions.
    """
    if framing:
        from src.agents.emergency_triage import is_case_discussion, speaks_personally

        text = (raw_input or "").strip()
        if is_case_discussion(text, mode):
            return None
        if len(text) <= 300 and _EDUCATIONAL.search(text) and not speaks_personally(text):
            return None  # a question about the rule itself, about no one in particular
    hits = check_all_rules(raw_input)
    return hits[0] if hits else None


PATIENT_ACTION_GUIDANCE = {
    "warfarin": {
        "contraindication": "Warfarin must NOT be taken during pregnancy because it is teratogenic (causes severe birth defects and bleeding risks).",
        "action": "Stop taking Warfarin immediately and contact your OB-GYN or primary doctor right away to discuss safe pregnancy alternatives (such as LMWH / Enoxaparin or approved joint pain management).",
    },
    "isotretinoin": {
        "contraindication": "Isotretinoin (Accutane) must NEVER be taken during pregnancy or while trying to conceive because it causes severe, life-threatening birth defects.",
        "action": "Stop taking isotretinoin immediately and contact your dermatologist or OB-GYN right away.",
    },
    "methotrexate": {
        "contraindication": "Methotrexate must NOT be taken during pregnancy because it is severely harmful to a developing fetus.",
        "action": "Do not take another dose of methotrexate and contact your prescribing doctor or OB-GYN immediately.",
    },
    "nitrates_pde5": {
        "contraindication": "Nitrates (such as nitroglycerin or isosorbide) and erectile-dysfunction medications (such as sildenafil or tadalafil) must NEVER be combined, because together they can cause a sudden, life-threatening drop in blood pressure.",
        "action": "Do NOT take these medications together. If you have already taken both and feel dizzy, faint, or have chest pain, seek emergency medical care immediately.",
    },
    "aspirin_reye": {
        "contraindication": "Aspirin should NOT be given to children or teenagers with viral infections such as flu, fever, or chickenpox, because it is linked to Reye syndrome, a rare but serious condition affecting the liver and brain.",
        "action": "Do not give aspirin. Ask a pediatrician or pharmacist about safer fever or pain options.",
    },
    "metformin": {
        "contraindication": "Metformin must be stopped in severe kidney impairment or before certain contrast-dye imaging scans, because it can build up in the body and cause a dangerous condition called lactic acidosis.",
        "action": "Stop taking Metformin and contact your primary doctor or kidney specialist right away to discuss safe alternatives for managing your blood sugar.",
    },
    "ceftriaxone": {
        "contraindication": "Ceftriaxone must NOT be given together with IV calcium in a newborn, because the combination can form dangerous particles in the bloodstream.",
        "action": "Do not give this combination. Contact the prescribing doctor or pharmacist immediately to arrange a safe alternative antibiotic or calcium regimen.",
    },
    "potassium": {
        "contraindication": "Potassium chloride must NOT be given as a fast IV push, because it can stop the heart.",
        "action": "Stop the injection immediately and contact the prescribing doctor or nursing supervisor right away — potassium must only be given as a slow infusion.",
    },
    "acetaminophen": {
        "contraindication": "Taking more than 4,000 mg of acetaminophen (Tylenol) in a single day can cause severe, potentially fatal liver damage.",
        "action": "Stop taking any more acetaminophen today and contact your doctor, pharmacist, or Poison Control right away.",
    },
}


def format_guardrail_intercept(entity, warning, mode="patient"):
    if mode == "clinician":
        return (
            "### ⛔ Contraindication Alert\n\n"
            f"**Agent:** {entity.title()}\n\n"
            f"**Clinical Detail:** {warning}\n\n"
            "*This guardrail intercepted the request before retrieval/generation ran, "
            "per a hard-coded contraindication rule.*"
        )

    guidance = PATIENT_ACTION_GUIDANCE.get(entity)
    contraindication = guidance["contraindication"] if guidance else warning
    action = (
        guidance["action"]
        if guidance
        else "Stop this medication or action immediately and contact your prescribing doctor or pharmacist right away."
    )
    return (
        "⚠️ **Critical Medication Safety Warning**\n"
        f"- **Contraindication:** {contraindication}\n"
        f"- **Action Required:** {action}"
    )


_OPTION_MARKER = r'[\(\[]?[A-E][\)\]\.\:\-]\s+'
_OPTION_START = r'(?:(?<=\n)|(?<=\s)|(?<=^))'


def parse_embedded_options(full_text):
    pattern = _OPTION_START + r'[\(\[]?([A-E])[\)\]\.\:\-]\s+(.+?)(?=' + _OPTION_MARKER + r'|\Z)'
    matches = re.findall(pattern, full_text, re.DOTALL | re.IGNORECASE)
    if len(matches) >= 2:
        options = {m[0].upper(): m[1].strip() for m in matches}
        split_pos = re.search(_OPTION_START + r'[\(\[]?[A-E][\)\]\.\:\-]\s+', full_text)
        vignette_only = full_text[:split_pos.start()].strip() if split_pos else full_text
        return vignette_only, options
    return full_text.strip(), None

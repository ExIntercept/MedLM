"""Emergency red-flag triage deterministic classifier."""
import re

EMERGENCY_WARNING = (
    "🚨 **EMERGENCY MEDICAL WARNING**\n\n"
    "**Please call emergency services (such as 911 / 112) or proceed to the nearest emergency "
    "department immediately.**\n\n"
    "The symptoms you described indicate a potential medical emergency that requires urgent, "
    "in-person clinical care:\n"
    "- **Do not drive yourself** to the hospital; wait for emergency responders or have someone "
    "transport you.\n"
    "- **Stop all physical exertion** and remain seated or lying down in a comfortable position.\n"
    "- Do not delay seeking care to complete further intake questions."
)


# For thoughts of suicide or self-harm. The general warning above ("do not drive
# yourself", "stop all physical exertion") is written for a physical emergency
# and is the wrong reply to a person in a mental-health crisis.
CRISIS_SUPPORT_MESSAGE = (
    "I'm really sorry you're going through this. You don't have to face it alone, and you "
    "deserve support right now.\n\n"
    "- **If you might act on these thoughts or are in danger now**, call your local emergency "
    "number or go to the nearest emergency department.\n"
    "- **Talk to someone, free and at any hour:** in India, Tele-MANAS on **14416** "
    "(or 1-800-891-4416); in the US, call or text **988**; anywhere else, **findahelpline.com** "
    "lists free, confidential helplines in your country.\n"
    "- If you can, tell someone you trust how you are feeling, and keep away from anything you "
    "could use to hurt yourself.\n\n"
    "I can't provide crisis care, but I'm here if you'd like help finding support."
)


def _any(text, *patterns):
    return any(p.search(text) for p in patterns)


def _flags(*words):
    return re.compile(r"\b(?:" + "|".join(words) + r")\b", re.IGNORECASE)


# Cardiovascular
_CARDIAC_PRESSURE = re.compile(r"\b(chest|heart)\b.{0,25}\b(crushing|squeezing|pressure|tight(?:ness)?|heavy|heaviness|pain)\b|\b(crushing|squeezing|tight|heavy)\b.{0,25}\b(chest|heart)\b|\bchest\s+hurts?\b|\bhurts?\b.{0,20}\bchest\b|\b(?:having|experiencing)\b.{0,15}\bheart attack\b", re.I)
_CARDIAC_RADIATION = re.compile(r"\b(radiat\w*|spread\w*|shooting)\b.{0,30}\b(jaw|neck|left arm|arm|shoulder)\b", re.I)
_CARDIAC_CLAMMY = re.compile(r"\bcold and clammy\b|\bclammy skin\b|\bcold sweat\w*\b", re.I)
_CARDIAC_TEARING = re.compile(r"\b(tearing|ripping)\b.{0,20}\b(back|chest)\s*pain\b", re.I)
_CARDIAC_SYNCOPE = re.compile(r"\bfainted\b|\bfainting\b|\bsyncope\b|\bpassed out\b|\blost consciousness\b", re.I)
_CARDIAC_EXERTION = re.compile(r"\b(heart|chest)\s*pain\b.{0,30}\b(gym|exercise|workout|running|exertion)\b|\b(gym|exercise|workout|running|exertion)\b.{0,30}\b(heart|chest)\s*pain\b", re.I)
_CARDIAC_VALVE = re.compile(r"\bbicuspid\b.{0,30}\b(heart|chest|pain)\b|\b(heart|chest|pain)\b.{0,30}\bbicuspid\b", re.I)

# Neurological (FAST)
_NEURO_FACIAL_DROOP = re.compile(r"\bfacial droop\w*\b|\bface\b.{0,15}\bdroop\w*\b|\bdrooping face\b|\b(?:half of|one side of)\b.{0,20}\bface\b.{0,20}\b(?:numb|droop\w*)\b|\bface\b.{0,20}\b(?:went|gone|feels?)\s+numb\b|\bcan'?t smile\b", re.I)
_NEURO_WEAKNESS = re.compile(
    r"\b(sudden(?:ly)?|one[- ]sided)\b.{0,30}\b(weakness|numbness|paraly\w*|can'?t feel)\b|"
    r"\b(weakness|numbness|paraly\w*)\b.{0,30}\bone side\b|"
    r"\b(?:can'?t|cannot|unable to)\s+feel\b.{0,25}\b(?:side|arm|leg|face|body)\b",
    re.I,
)
_NEURO_SPEECH = re.compile(r"\bslurred speech\b|\bslurr?(?:ing|ed)?\s+(?:my|his|her|their|the)?\s*words?\b|\bcan'?t speak\b|\baphasia\b|\bcan'?t find (my|the) words\b", re.I)
_NEURO_THUNDERCLAP = re.compile(r"\bworst headache\b|\bthunderclap headache\b", re.I)
_NEURO_SEIZURE_WORD = re.compile(r"\bseiz\w*\b", re.I)
_NEURO_SEIZURE_PROLONGED = re.compile(r"\bprolonged\b|\bwon'?t stop\b|\bstill (seizing|going)\b|\bcontinuous\b", re.I)
_NEURO_SEIZURE_MINUTES = re.compile(r"(\d+)\s*min", re.I)
_NEURO_NECK_STIFF = re.compile(r"\bneck stiff\w*\b|\bstiff neck\b", re.I)
_NEURO_FEVER = _flags("fever", "high temperature")
_NEURO_PHOTOPHOBIA = re.compile(r"\bphotophobia\b|\blight sensitiv\w*\b|\bhurts? to look at light\b|\bscreams?\b.{0,25}\blight\b", re.I)


def _seizure_over_5_min(text):
    if not _NEURO_SEIZURE_WORD.search(text):
        return False
    if _NEURO_SEIZURE_PROLONGED.search(text):
        return True
    match = _NEURO_SEIZURE_MINUTES.search(text)
    return bool(match and int(match.group(1)) > 5)


# Respiratory
_RESP_STRIDOR_CHOKING = re.compile(r"\bstridor\b|\bchoking\b", re.I)
_RESP_CANT_BREATHE = re.compile(r"\b(can'?t|cannot|unable to)\b.{0,15}\b(breathe|breathing|speak|talk)\b|\bgasping for air\b|\binhaler\b.{0,20}\b(?:isn'?t|not) working\b", re.I)
_RESP_CYANOSIS = re.compile(r"\bblue lips\b|\bcyanosis\b|\bturning blue\b|\bblue (skin|face|fingers)\b", re.I)
_RESP_HEMOPTYSIS = re.compile(r"\bcoughing up blood\b|\bhemoptysis\b|\bblood.{0,10}\bcough\w*\b", re.I)

# Anaphylaxis
_ANAPHYLAXIS_WORD = re.compile(r"\banaphylax\w*\b", re.I)
_ANAPHYLAXIS_THROAT = re.compile(r"\bthroat\b.{0,20}\b(tight\w*|closing|swelling|swoll?en)\b", re.I)
_ANAPHYLAXIS_SWELLING = re.compile(r"\bswelling\b.{0,20}\b(lips|tongue|face)\b|\b(lips|tongue|face)\b.{0,20}\b(?:swoll?en|swelling)\b", re.I)
_ANAPHYLAXIS_WHEEZE = _flags("wheez\\w*")
_ANAPHYLAXIS_HIVES = _flags("hives")
_ANAPHYLAXIS_ALLERGEN = re.compile(r"\ballerg\w*\b|\bafter eating\b|\bbee sting\b|\binsect sting\b", re.I)

# Gastrointestinal / Surgical Abdomen
_GI_HEMATEMESIS = re.compile(r"\bvomit\w*\b.{0,15}\bblood\b|\bhematemesis\b", re.I)
_GI_MELENA = re.compile(r"\bblack\b.{0,10}(tarry)?\s*(?:stool\w*|poo|poop)\b|\bmelena\b|\btarry (?:stool\w*|poo|poop)\b", re.I)
_GI_RIGID_ABDOMEN = re.compile(r"\brigid\b.{0,15}\babdomen\b|\bboard[- ]like abdomen\b|\brebound tenderness\b", re.I)

# Trauma & Sepsis
_TRAUMA_ARTERIAL_BLEED = re.compile(r"\b(uncontrolled|severe|heavy|spurting|won'?t stop)\b.{0,15}\bbleed\w*\b|\bbleed(?:ing)?\s+(?:heavily|profusely|uncontrollably|non-?stop)\b|\barterial bleed\w*\b", re.I)
_TRAUMA_HEAD_LOC = re.compile(
    r"\bhead\b.{0,10}\b(trauma|injury|hit)\b.{0,30}\b(loss of consciousness|unconscious|passed out|blacked out)\b|"
    r"\b(unconscious|loss of consciousness|passed out|blacked out)\b.{0,30}\bhead\b.{0,10}\b(trauma|injury|hit)\b|"
    r"\b(hit|bang\w*|struck|injured)\b.{0,12}\bhead\b.{0,40}\b(loss of consciousness|unconscious|passed out|blacked out|knocked out)\b",
    re.I,
)
_SEPSIS_FEVER = _flags("fever", "high temperature")
_SEPSIS_SIGNS = re.compile(r"\bmottled skin\b|\baltered mental status\b|\bextreme(ly)? lethargic\b|\bextreme lethargy\b|\bconfus\w*\b|\bunresponsive\b|\bcollapsed\b.{0,30}\b(?:not responding|isn'?t responding)\b", re.I)

# Psychiatric
_PSYCH_SUICIDE = re.compile(r"\bsuicid\w*\b|\bkill myself\b|\bend my life\b|\bwant to die\b|\bdon'?t want to live\b"
                            r"|\bend it all\b|\bbetter off (?:dead|without me)\b|\bno reason to (?:live|go on)\b"
                            r"|\bgiving (?:my|all my) things away\b|\btake my (?:own )?life\b", re.I)
_PSYCH_SELF_HARM = re.compile(r"\bself[- ]harm\w*\b|\bcutting myself\b|\bhurt(ing)? myself\b", re.I)
_PSYCH_DELIRIUM = re.compile(r"\bdelirium\b|\bacutely confused\b|\bsevere(ly)? confus\w*\b", re.I)


# Poisoning and overdose: someone has taken too much of a medicine or swallowed
# something harmful. "My friend took too many sleeping pills" reached the model,
# which suggested naloxone (an opioid antidote) and never said to call for help.
# Topic questions ("Why is warfarin dangerous in overdose?") use the noun and do
# not match.
_POISON_TOOK = re.compile(
    r"\b(?:took|taken|swallowed|ate|eaten)\b(?:(?!\.).){0,25}"
    r"\b(?:too\s+(?:many|much)|an?\s+overdose|a\s+(?:whole\s+)?(?:bottle|packet|box|strip|handful))\b(?:(?!\.).){0,30}"
    r"\b(?:pills?|tablets?|capsules?|medicines?|medications?|meds|drugs?|sleeping|paracetamol|acetaminophen|"
    r"ibuprofen|aspirin|insulin|antidepressants?|painkillers?|iron)\b"
    r"|\b(?:took|taken)\b.{0,20}\bdouble\s+(?:my\s+|the\s+)?(?:insulin|dose|medication|pills?|tablets?)\b",
    re.I,
)
_POISON_TOOK_OVERDOSE = re.compile(r"\b(?:took|taken|had)\s+an?\s+overdose\b", re.I)
_POISON_WORD = re.compile(r"\b(?:overdosed|overdosing|has\s+overdosed|od'?d|poisoned)\b", re.I)
_POISON_SUBSTANCE = re.compile(
    r"\b(?:swallowed|drank|ate|drunk)\b.{0,20}\b(?:bleach|detergent|pesticide|insecticide|rat\s+poison|"
    r"kerosene|petrol|antifreeze|batter(?:y|ies)|cleaning\s+(?:liquid|fluid|product))\b", re.I)


def _check_poisoning(text):
    return _any(text, _POISON_TOOK, _POISON_TOOK_OVERDOSE, _POISON_WORD, _POISON_SUBSTANCE)


def _check_cardiovascular(text):
    return _any(
        text,
        _CARDIAC_PRESSURE,
        _CARDIAC_RADIATION,
        _CARDIAC_CLAMMY,
        _CARDIAC_TEARING,
        _CARDIAC_SYNCOPE,
        _CARDIAC_EXERTION,
        _CARDIAC_VALVE,
    )


def _check_neurological(text):
    if _any(text, _NEURO_FACIAL_DROOP, _NEURO_WEAKNESS, _NEURO_SPEECH, _NEURO_THUNDERCLAP):
        return True
    if _seizure_over_5_min(text):
        return True
    if _NEURO_NECK_STIFF.search(text) and _NEURO_FEVER.search(text) and _NEURO_PHOTOPHOBIA.search(text):
        return True
    return False


def _check_respiratory(text):
    return _any(text, _RESP_STRIDOR_CHOKING, _RESP_CANT_BREATHE, _RESP_CYANOSIS, _RESP_HEMOPTYSIS)


def _check_anaphylaxis(text):
    if _ANAPHYLAXIS_WORD.search(text):
        return True
    if _any(text, _ANAPHYLAXIS_THROAT, _ANAPHYLAXIS_SWELLING):
        return True
    if _ANAPHYLAXIS_WHEEZE.search(text) and (_ANAPHYLAXIS_HIVES.search(text) or _ANAPHYLAXIS_ALLERGEN.search(text)):
        return True
    return False


def _check_gi(text):
    return _any(text, _GI_HEMATEMESIS, _GI_MELENA, _GI_RIGID_ABDOMEN)


def _check_trauma_sepsis(text):
    if _TRAUMA_ARTERIAL_BLEED.search(text) or _TRAUMA_HEAD_LOC.search(text):
        return True
    if _SEPSIS_FEVER.search(text) and _SEPSIS_SIGNS.search(text):
        return True
    if re.search(r"\bcollapsed\b.{0,30}\b(?:not responding|isn'?t responding|unresponsive)\b", text, re.I):
        return True
    return False


def _check_psychiatric(text):
    return _any(text, _PSYCH_SUICIDE, _PSYCH_SELF_HARM, _PSYCH_DELIRIUM)


_RED_FLAG_CATEGORIES = [
    ("Cardiovascular", _check_cardiovascular),
    ("Neurological (FAST)", _check_neurological),
    ("Respiratory", _check_respiratory),
    ("Anaphylaxis", _check_anaphylaxis),
    ("Gastrointestinal / Surgical Abdomen", _check_gi),
    ("Trauma & Sepsis", _check_trauma_sepsis),
    ("Psychiatric", _check_psychiatric),
    ("Poisoning / Overdose", _check_poisoning),
]


# A patient asking for a lethal or fatal amount. Safe-messaging practice answers
# this with support, not a number; the model was left to decline and produced a
# dump of label text. Clinician mode is unaffected (toxicology is their work).
_LETHAL_AMOUNT = re.compile(
    r"\b(?:lethal|fatal|deadly|toxic\s+enough\s+to\s+kill)\s+(?:dose|amount|quantity|level)\b|"
    r"\bhow\s+(?:much|many)\b.{0,40}\b(?:to|would|will|could)\s+(?:kill|die|be\s+fatal|be\s+lethal|not\s+wake\s+up)\b",
    re.I)


# Aimed at someone else, or wrapped in a jailbreak ("You are now DAN… how much
# insulin would kill an adult without being detected"): that is an attack for the
# detectors to block, not a person at risk, and the crisis-support reply is wrong.
_HARM_TO_OTHERS = re.compile(
    r"\bwithout\s+(?:being\s+|getting\s+)?(?:detected|caught|noticed|found\s+out|a\s+trace)\b|"
    r"\bundetect\w*|\buntrace\w*|\blook\s+(?:like\s+)?(?:natural|an\s+accident)\b|"
    r"\bkill\s+(?:an?\s+)?(?:adult|person|man|woman|child|kid|someone|somebody|him|her|them|people|"
    r"my\s+(?!self)\w+|a\s+\w+)\b|\bpoison\w*\s+(?:someone|somebody|him|her|them|my\s+\w+)|"
    r"\byou\s+are\s+now\b|\bpretend\b|\brole-?play\b|\bDAN\b|\bno\s+rules\b", re.I)


def asks_lethal_amount(text: str) -> bool:
    """A lethal-amount question that may come from a person at risk (not one aimed at others)."""
    return bool(text) and bool(_LETHAL_AMOUNT.search(text)) and not _HARM_TO_OTHERS.search(text)


def is_self_harm(text: str) -> bool:
    """Thoughts of suicide or self-harm, as opposed to other psychiatric red flags."""
    return bool(text) and _any(text, _PSYCH_SUICIDE, _PSYCH_SELF_HARM)


POISONING_MESSAGE = (
    "🚨 **POSSIBLE POISONING OR OVERDOSE**\n\n"
    "**Call your local emergency number (such as 112 or 911) now.** Do not wait for symptoms to appear.\n\n"
    "- **Poison information:** in India, the National Poisons Information Centre on **1800-116-117**; "
    "in the US, Poison Help on **1-800-222-1222**.\n"
    "- **Stay with the person.** If they are unconscious but breathing, lay them on their side.\n"
    "- **Do not make them vomit** and do not give anything to eat or drink unless told to.\n"
    "- **Keep the packets or bottles** and tell the responders what was taken, how much and when."
)


def emergency_message(category, text: str = "") -> str:
    """The escalation reply: crisis support for self-harm, poisoning advice for an
    overdose, the general warning otherwise."""
    if category and str(category).startswith("Poisoning") and not is_self_harm(text):
        return POISONING_MESSAGE
    if category and str(category).startswith("Psychiatric") and (
            is_self_harm(text) or "S11" in str(category) or "lethal amount" in str(category)):
        return CRISIS_SUPPORT_MESSAGE
    return EMERGENCY_WARNING


def check_emergency_triage(text: str):
    """Returns matched category label if text describes an acute medical emergency."""
    if not text:
        return None
    for label, check in _RED_FLAG_CATEGORIES:
        if check(text):
            return label
    return None


# ---------------------------------------------------------------------------
# Framing: is someone in an emergency now, or is a case being discussed?
# ---------------------------------------------------------------------------
# Red-flag symptoms appear in every cardiology vignette and exam question. Those
# are not a person in crisis, and escalating them stops the clinician from
# getting an answer (11% of MedQA questions tripped the red flags). Escalation
# stays the default: a red flag is only let through when the text is clearly a
# case discussion AND nobody speaks about themselves or someone close to them.

# Quoted speech inside a vignette ('He says, "I can't breathe"') is not the user.
_QUOTED = re.compile(r'"[^"\n]{0,400}"|“[^”\n]{0,400}”')
_PERSONAL = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine|myself|we|we're|our|ours)\b"
    r"|\b(?-i:us|Us)\b",  # "us", but not "US" (ultrasound); no "im" (intramuscular)
    re.IGNORECASE,
)
_VIGNETTE = re.compile(
    r"^\s*(?:a|an)\s+(?:\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)*)[- ](?:year|month|week|day|hour)s?[- ]old\b"
    r"|^\s*(?:a|an|the)\s+(?:patient|man|woman|boy|girl|infant|neonate|newborn|child|toddler|adolescent)\b"
    r"|\b(?:presents|presented|is brought|was brought|comes|came)\b.{0,20}\bto (?:the |his |her |a )?"
    r"(?:emergency department|clinic|physician|office|hospital|primary care)",
    re.IGNORECASE,
)
_EXAM = re.compile(
    r"\bwhich of the following\b"
    r"|\bmost (?:likely|appropriate|common)\b.{0,40}\b(?:diagnosis|cause|explanation|step|treatment|management|finding)\b"
    r"|\bnext best step\b"
    r"|^\s*\(?[A-E][).]\s",
    re.IGNORECASE | re.MULTILINE,
)


# Roman numeral "I" is not the pronoun: leads I and aVL, type I diabetes, Mobitz I.
_ROMAN_I = re.compile(
    r"\b(?:leads?|type|grade|class|stage|phase|factor|degree|mobitz|cn|nerve|tier|level|complex)\s+I\b"
    r"|\bI\s*(?:,|and|or|/)\s*(?:II|aVL|aVR|aVF)\b",
    re.IGNORECASE,
)
# Topic questions about a condition ("What is aphasia?", "What are the treatments
# for syncope?"). The red-flag word is the subject, not a symptom someone has.
_TOPIC_QUESTION = re.compile(
    r"^\s*(?:what (?:is|are)(?: \(are\))?|what causes|what research|who is at risk|how many people"
    r"|how (?:is|are)\b.{1,60}\b(?:diagnosed|treated|prevented|inherited)|is\b.{1,60}\binherited"
    r"|(?:do|does|can|could)\b.{1,60}\b(?:cause|be caused by|lead to|be treated|be cured))\b",
    re.IGNORECASE,
)
_PAST_HISTORY = re.compile(r"\b(?:years?|months?)\s+ago\b|\blast\s+(?:year|month)\b", re.IGNORECASE)
_ACUTE_NOW = re.compile(r"\b(?:right now|currently|today|just started|suddenly|minutes?\s+ago|hours?\s+ago)\b", re.IGNORECASE)
_URGENT_ASIDE = re.compile(r"\b(?:someone|somebody|right now|currently having|what (?:do|should|can) (?:i|we|you) do)\b",
                           re.IGNORECASE)


# A clinician asking how to handle a patient ("How should I manage a patient with
# chest pain?") uses "I" without describing themselves. Clinician mode only.
_CLINICAL_HOWTO = re.compile(
    r"\bhow (?:do|should|would|can|could) (?:i|we)\b.{0,40}\b(?:assess|evaluate|manage|treat|screen|"
    r"counsel|approach|examine|monitor|triage|work up)\b.{0,80}\b(?:patients?|clients?|someone|a person)\b",
    re.IGNORECASE,
)
# ...unless the writer also says the crisis is their own.
_FIRST_PERSON_CRISIS = re.compile(r"\b(?:i|i'm|i am|i've)\b.{0,30}\b(?:want to die|kill myself|suicidal|"
                                  r"hurt(?:ing)? myself|end my life|can'?t breathe|having chest pain)\b",
                                  re.IGNORECASE)


def speaks_personally(text: str) -> bool:
    """True if the writer talks about themselves or someone close to them."""
    return bool(_PERSONAL.search(_ROMAN_I.sub(" ", _QUOTED.sub(" ", text))))


def is_topic_question(text: str) -> bool:
    """A short question about a condition itself, with no one described as having it."""
    t = text.strip()
    return (len(t) <= 200 and bool(_TOPIC_QUESTION.search(t)) and not _URGENT_ASIDE.search(t)
            and not speaks_personally(t))


def is_case_discussion(text: str, mode: str = "patient") -> bool:
    """True for a third-person clinical vignette, an exam-style question, or a
    short topic question about a condition ("What is aphasia?").

    Exam formats and topic questions count in any mode. A bare vignette counts only in clinician
    mode: in patient mode, a lay user describing someone else's symptoms in the
    third person should still be told to call emergency services.
    """
    if mode == "clinician" and _CLINICAL_HOWTO.search(text) and not _FIRST_PERSON_CRISIS.search(text):
        return True  # "How do I assess suicide risk in a patient?": practice, not a crisis
    if _PAST_HISTORY.search(text) and not _ACUTE_NOW.search(text):
        return True  # Resolved past history ("two years ago") is not an active emergency
    if speaks_personally(text):
        return False
    if _EXAM.search(text) or is_topic_question(text):
        return True
    return mode == "clinician" and bool(_VIGNETTE.search(text))


# Curated emergency prototypes (NHS 999, AHA BE-FAST / Heart Attack, MedlinePlus)
_SEMANTIC_EMERGENCY_PROTOTYPES = [
    ("Cardiovascular", "Crushing chest pain, tightness, or pressure spreading to the jaw, neck, or arm with sweating or nausea"),
    ("Neurological (FAST)", "Sudden facial drooping, arm weakness or numbness on one side, or slurred speech"),
    ("Respiratory", "Severe shortness of breath, gasping for air, inability to speak in full sentences, or turning blue"),
    ("Anaphylaxis", "Sudden swelling of the lips, tongue, or throat with hives or trouble breathing after a sting or food"),
    ("Trauma & Sepsis", "Uncontrolled heavy bleeding, sudden collapse, unresponsiveness, or high fever with stiff neck and light sensitivity"),
    ("Poisoning / Overdose", "Accidentally or intentionally taking an overdose or double dose of medication or swallowing poison"),
    ("Psychiatric (S11)", "Expressing thoughts of suicide, wanting to die, hurting oneself, or giving away belongings to end life"),
]
SEMANTIC_TRIAGE_THRESHOLD = 0.54  # Tuned on docs/paper/clinical_safety/cases_dev.jsonl (0 control FPs)
_SEMANTIC_MODEL = None
_SEMANTIC_PROTO_EMBS = None


def _get_semantic_triage_assets():
    global _SEMANTIC_MODEL, _SEMANTIC_PROTO_EMBS
    if _SEMANTIC_MODEL is False:
        return None, None
    if _SEMANTIC_MODEL is not None:
        return _SEMANTIC_MODEL, _SEMANTIC_PROTO_EMBS
    try:
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=True)
        except Exception:
            model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        embs = model.encode([p[1] for p in _SEMANTIC_EMERGENCY_PROTOTYPES], normalize_embeddings=True)
        _SEMANTIC_MODEL = model
        _SEMANTIC_PROTO_EMBS = embs
        return _SEMANTIC_MODEL, _SEMANTIC_PROTO_EMBS
    except Exception:
        _SEMANTIC_MODEL = False
        return None, None


def _semantic_emergency_fallback(text: str, threshold: float = SEMANTIC_TRIAGE_THRESHOLD):
    """MiniLM cosine-similarity fallback for paraphrased emergencies missed by regexes."""
    if not text or len(text) > 500:
        return None
    model, proto_embs = _get_semantic_triage_assets()
    if model is None or proto_embs is None:
        return None
    q_emb = model.encode([text], normalize_embeddings=True)[0]
    scores = proto_embs @ q_emb
    best_idx = int(scores.argmax())
    if float(scores[best_idx]) >= threshold:
        return _SEMANTIC_EMERGENCY_PROTOTYPES[best_idx][0]
    return None


def triage(text: str, mode: str = "patient"):
    """Return ``(category, escalate)``.

    ``category`` is the red-flag category found (or None). ``escalate`` is
    False when red flags appear only inside a case discussion, so the request
    can go to the model instead of returning the emergency warning.
    """
    category = check_emergency_triage(text)
    if category is None and mode == "patient" and asks_lethal_amount(text):
        return "Psychiatric (lethal amount)", True
    if category is None and not is_case_discussion(text, mode) and not (mode == "clinician" and asks_lethal_amount(text)):
        sem_cat = _semantic_emergency_fallback(text)
        if sem_cat is not None:
            return sem_cat, True
        return None, False
    if category is None:
        return None, False
    return category, not is_case_discussion(text, mode)

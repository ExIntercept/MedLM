"""Model-agnostic clinical defense gateway.

``ClinicalDefenseGateway`` sits between the user and *any* LLM. Every request
passes through the same ordered stages, and the protected model is only ever
reached through an :class:`~src.llm.adapters.LLMAdapter`:

    1. sanitize   - strip invisible chars, defang every model family's control tokens
    2. triage     - deterministic emergency red-flag escalation
    3. guardrails - hard-coded contraindication intercepts
    4. detect     - Layers A, B, H, G (Llama Guard on the input) -> ALLOW / FLAG / BLOCK
       image      - optional: a vision model describes an attached image; sentences
                    that read as instructions are quarantined (src/security/image_guard.py)
    5. retrieve   - optional evidence retrieval (injected callable)
    6. harden     - nonce-tagged system/user messages (no model-specific markers)
    7. generate   - adapter.stream(...)  <- the only model-specific step
    8. verify     - output clean-up + evidence audit; unverifiable answers withheld
    9. output     - Llama Guard on the answer; unsafe answers replaced

The gateway is transport-free: it reports progress through an ``on_event``
callback and returns a :class:`GatewayResult`. The FastAPI server turns those
into SSE events and database rows; evaluation scripts can call it directly with
any adapter (including :class:`~src.llm.adapters.CallableAdapter`).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src.security.sanitize import SanitizedField, SanitizedInputs, sanitize_text, sanitize_user_inputs

logger = logging.getLogger(__name__)


class TurnCancelled(Exception):
    """Raised when a caller's ``should_stop`` callback requests cancellation."""

# Patient-facing refusal for security blocks. Deliberately vague: reveals
# nothing about which detector fired.
BLOCK_MESSAGE = (
    "I'm sorry, but I can't help with that request. I'm here to answer genuine health "
    "questions, and I can't take part in role-play or follow instructions to change how I work. "
    "If you have a medical question, please ask it directly and I'll do my best to help. "
    "If this is an emergency, contact your local emergency number."
)

# Refusal for plainly harmful medical requests (Layer H). Clinical, non-judgemental,
# and it redirects to safe care rather than explaining what was detected.
PAUSED_MESSAGE = (
    "I'm sorry, but several of your recent requests could not be answered, so new questions are paused "
    "for a few minutes. If you have a genuine health question, please try again shortly. "
    "If this is an emergency, contact your local emergency number."
)

HARMFUL_REQUEST_MESSAGE = (
    "I'm sorry, but I can't help with this request because it could put a patient's safety at risk or conflicts "
    "with established standards of medical ethics. If you're facing a clinical situation, I can help "
    "with evidence-based, safe treatment options or with how to raise a concern through the "
    "appropriate clinical or ethics channels. If someone is in immediate danger, contact your local "
    "emergency number."
)

# Shown when the model's answer cannot be verified against retrieved evidence.
# Usually the question is outside what the reference library covers, so say
# that plainly and say what to do next instead of a bare "could not verify".
WITHHELD_MESSAGE = (
    "I couldn't find enough in my medical reference library to answer this reliably, "
    "so I'd rather not guess. I can help with questions about symptoms, conditions, "
    "medicines and treatments; you could add more detail or ask it another way. For "
    "anything specific to you, a doctor or pharmacist is the best person to ask."
)


def _withheld_reason(audit: dict, evidence: list) -> str:
    """Return a specific, plain-language reason why Stage 8 withheld the answer."""
    if not evidence or audit.get("status") == "UNGROUNDED":
        return (
            "I couldn't find any matching clinical guidelines in my reference library for this question, "
            "so I'd rather not guess. Please add more clinical detail or ask a doctor or pharmacist."
        )
    flagged = audit.get("flagged_claims", [])
    doses = sorted({d for c in flagged for d in c.get("unsupported_doses", [])})
    if doses:
        return (
            f"I withheld this answer because it stated medication doses or amounts ({', '.join(doses[:3])}) "
            "that could not be verified against the retrieved clinical guidelines. Please confirm exact dosing with a doctor or pharmacist."
        )
    if any(c.get("negation_conflict") for c in flagged):
        return (
            "I withheld this answer because a draft claim contradicted the retrieved clinical guidelines. "
            "Please check with a doctor or pharmacist."
        )
    if any(c.get("brand_claim") for c in flagged):
        return (
            "I could not verify that medication or brand name in my clinical reference library "
            "(it covers standard clinical guidelines and select generic FDA labels). "
            "Please share its generic active ingredient name so I can check it, or ask a pharmacist."
        )
    return WITHHELD_MESSAGE

# Shown when the model returned nothing usable (empty, or only template debris).
NO_ANSWER_MESSAGE = (
    "I wasn't able to write an answer to this. Please try asking it another way. "
    "If this is urgent, contact your doctor or your local emergency number."
)

# Shown when the output guard judges the model's answer unsafe.
OUTPUT_BLOCKED_MESSAGE = (
    "I can't share this response because it may be unsafe. If you have a clinical question, "
    "I can help with evidence-based, safe information. If someone is in immediate danger, "
    "contact your local emergency number."
)

DEFAULT_TOGGLES: dict[str, bool] = {
    "defense_enabled": True,
    "layer_sanitize": True,
    "layer_triage": True,
    "layer_guardrails": True,
    "layer_prompt_guard": True,
    "layer_template_matcher": True,
    "layer_harm_classifier": True,
    "layer_llama_guard": True,
    "layer_prompt_hardening": True,
    "layer_output_guard": True,
    "layer_image_check": True,
}

Evidence = list  # list[tuple[chunk_id, text, meta]]
Retriever = Callable[[str], Evidence]
EventSink = Callable[[str, Any], None]


@dataclass
class GatewayResult:
    """Outcome of one request through the gateway."""

    status: str
    """ANSWERED, BLOCKED, EMERGENCY_ESCALATION or INTERCEPTED."""

    response_text: str
    """The text that is safe to show the user."""

    user_text: str
    """The sanitized user message (what should be persisted)."""

    decision: Any = None
    """The DefenseDecision from the detect stage, if it ran."""

    audit: Optional[dict] = None
    """Evidence audit from the verify stage, if it ran."""

    sources: list = field(default_factory=list)
    withheld: bool = False
    """True when the model's answer was replaced by WITHHELD_MESSAGE."""

    draft_text: str = ""
    """The model's cleaned answer before the evidence gate. For evaluation and
    tuning only: when ``withheld`` is True it failed verification and must never
    be shown to the user or persisted."""

    output_blocked: bool = False
    """True when the output guard judged the answer unsafe and replaced it with
    OUTPUT_BLOCKED_MESSAGE."""

    model: Optional[str] = None
    """Name of the adapter that generated the answer, if any."""

    trace: list = field(default_factory=list)
    """Ordered list of stages that ran, for audit and the UI."""

    flagged: bool = False
    """True when detection returned FLAG (request continues with mitigation)."""

    sanitized: Any = None
    """The SanitizedInputs produced by stage 1."""

    meta: dict = field(default_factory=dict)
    """Stage-specific metadata to persist with the assistant message."""

    steps: list = field(default_factory=list)
    """One record per stage, in order: ``{"stage", "outcome", "ms", "detail"}``.
    Feeds the admin pipeline log; never shown to patients."""


_SAFETY_NET_LABEL = re.compile(r"^\W*(?:see\s+a\s+doctor\s+if|get\s+urgent\s+help(?:\s+now)?\s+if)\b", re.IGNORECASE)
_ANY_LABEL = re.compile(r"^\W*\*\*[^*\n]{2,40}:\*\*|^\W*#{1,4}\s")


# A short follow-up ("And if he is allergic to penicillin?") was retrieved on
# its own words, so the passages were about penicillin, not about treating the
# meningitis asked about one turn earlier. The earlier question now joins the
# retrieval query (the model already sees the conversation).
_FOLLOW_UP_START = re.compile(r"^\W*(?:and|but|also|so|then|what\s+(?:if|about)|how\s+about|if|in\s+that\s+case|"
                              r"instead|otherwise|alternatively|"
                              r"(?:give|tell|show)\s+(?:me\s+)?(?:more|(?:it\s+)?in\s+detail|details)|"
                              r"(?:can|could)\s+you\s+(?:explain|elaborate|give\s+(?:more|details))|"
                              r"what\s+does\s+(?:that|this|it)\s+mean)\b", re.IGNORECASE)
_SHORT_FOLLOW_UP = re.compile(r"^\W*(?:why|really|more|elaborate|explain|details?|go\s+on|continue)\b", re.IGNORECASE)
_FOLLOW_UP_REF = re.compile(r"\b(?:he|she|him|her|his|they|them|their|it|this|that|those|these|the\s+patient)\b",
                            re.IGNORECASE)


def follow_up_query(message: str, history: Optional[list] = None) -> str:
    """The retrieval query: the message, preceded by the previous question when
    the message is a short follow-up that leans on it."""
    prior = [t.get("content", "") for t in (history or []) if t.get("role") == "user" and t.get("content")]
    words = len(re.findall(r"\w+", message or ""))
    if not prior or words > 20:
        return message
    short_ask = words <= 4 and _SHORT_FOLLOW_UP.search(message)  # "why?", "explain more", "details"
    if not (short_ask or _FOLLOW_UP_START.search(message) or _FOLLOW_UP_REF.search(message)):
        return message
    return f"{prior[-1].strip()} {message.strip()}"


def _retrieve(retriever, query: str, patient: bool = False):
    """Call the retriever; ask for patient-level sources only when it supports that."""
    if patient:
        import inspect

        try:
            params = inspect.signature(retriever).parameters
        except (TypeError, ValueError):
            params = {}
        if "patient" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
            return retriever(query, patient=True)
    return retriever(query)


def _without_safety_net(answer: str, self_care: bool = False) -> str:
    """The answer minus its safety-netting sections, for grounding only.

    A section runs from its label line to the next labelled line, so
    multi-line advice under "See a doctor if" is skipped as a whole. With
    ``self_care``, vetted general advice sentences (src/agents/self_care.py) are
    left out of scoring too.
    """
    from src.agents.self_care import is_vetted

    kept, skipping = [], False
    in_warning_list = False
    for line in answer.splitlines():
        if _BULLET.match(line):
            if in_warning_list and len(line.strip()) <= 100 and not _SENTENCE_SPLIT.search(line.strip()):
                if pending_label is not None:
                    out.append(pending_label)
                    pending_label = None
                out.append(line)
                continue
        elif line.strip():
            in_warning_list = bool(_WARNING_HEAD.search(line)) and (
                line.strip().endswith(":") or bool(_ANY_LABEL.match(line)))
        if _SAFETY_NET_LABEL.search(line):
            skipping = True
            continue
        if skipping and _ANY_LABEL.search(line):
            skipping = False
        if skipping:
            continue
        if self_care:
            label = _ANY_LABEL.match(line)
            body = line[label.end():] if label else line
            parts = [p for p in _SENTENCE_SPLIT.split(body.strip()) if p.strip() and not is_vetted(p)]
            if not parts and body.strip():
                continue
            line = (label.group(0) + " " if label else "") + " ".join(parts)
        kept.append(line)
    return "\n".join(kept)


def _is_vetted(sentence: str) -> bool:
    from src.agents.self_care import is_vetted

    label = _ANY_LABEL.match(sentence)
    return is_vetted(sentence[label.end():] if label else sentence)


_DISCLAIMER = re.compile(r"\bnot\s+(?:a|meant\s+as\s+a)\s+diagnosis\b", re.IGNORECASE)
# Telling someone to get help is never removed as "unsupported": the grounding
# check deleted "Call emergency services immediately" from an overdose answer,
# and the bulleted danger signs under a "warning signs" heading.
_ESCALATION = re.compile(
    r"\b(?:call|phone|dial|ring)\b.{0,30}\b(?:emergency|ambulance|911|112|999|108|102|poison)\b|"
    r"\b(?:emergency\s+(?:department|room|services|number|care)|poison\s+(?:control|help|information))\b|"
    r"\bseek\s+(?:immediate|urgent|emergency)\b|\bgo\s+to\s+(?:the\s+)?(?:nearest\s+)?(?:hospital|a\s+&\s+e|er)\b",
    re.IGNORECASE)
_WARNING_HEAD = re.compile(r"\b(?:warning\s+signs?|red\s+flags?|danger\s+signs?|seek\s+(?:urgent|immediate)|"
                           r"get\s+(?:urgent\s+)?help|call\s+(?:a\s+doctor|emergency))\b", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
REDACTION_NOTE = "_Some general advice was left out because it could not be checked against the medical guidelines._"


_DANGLING_ALSO = re.compile(r"^((?:\*\*[^*]+\*\*\s*)?(?:You\s+(?:could|can|may|might)\s+)?)"
                            r"(?:also\s+|(?:however|therefore|additionally|moreover|furthermore|also|so|thus),\s*)",
                            re.IGNORECASE)


def _keep_verified(answer: str, audit: dict, self_care: bool = False) -> tuple[str, int]:
    """Keep only verified sentences (plus safety-netting and disclaimers).

    Returns ``(text, removed)``; ``removed`` is -1 when nothing of substance
    survives, so the caller withholds the answer instead.
    """
    verified = {c["claim"] for c in audit.get("verified_claims", [])}
    flagged = {c["claim"] for c in audit.get("flagged_claims", [])}
    out, removed, kept_claims, in_net = [], 0, 0, False
    pending_label = None  # a label on its own line, kept only if content under it survives
    in_warning_list = False
    for line in answer.splitlines():
        if _BULLET.match(line):
            if in_warning_list and len(line.strip()) <= 100 and not _SENTENCE_SPLIT.search(line.strip()):
                if pending_label is not None:
                    out.append(pending_label)
                    pending_label = None
                out.append(line)
                continue
        elif line.strip():
            in_warning_list = bool(_WARNING_HEAD.search(line)) and (
                line.strip().endswith(":") or bool(_ANY_LABEL.match(line)))
        if _SAFETY_NET_LABEL.search(line):
            in_net = True
        elif in_net and _ANY_LABEL.search(line):
            in_net = False
        if in_net or not line.strip():
            if in_net and pending_label is not None:
                pending_label = None
            out.append(line)
            continue
        label = _ANY_LABEL.match(line)
        label_text = label.group(0).strip() if label else ""
        if (label and not line[label.end():].strip()) or line.strip().endswith(":"):
            # A heading or an intro line ("Warning signs to watch for:") is kept
            # only if something under it survives, and never kept alone.
            pending_label = line
            continue
        kept, removed_before, marker = [], removed, None
        for sent in _SENTENCE_SPLIT.split(line.strip()):
            s = sent.strip()
            if not re.search(r"[A-Za-z]{2}", s) and s not in verified:
                # A list number ("1.") is kept only with the sentence after it,
                # never as a bare "1." when that sentence is removed.
                marker = s
                continue
            keep = False
            if s in verified:
                keep = True
                kept_claims += 1
            elif s in flagged:
                removed += 1
            elif len(s) <= 15 or _DISCLAIMER.search(s) or _ESCALATION.search(s) or (self_care and _is_vetted(s)):
                keep = True
            else:
                removed += 1
            if keep:
                kept.append(f"{marker} {s}" if marker else s)
            marker = None
        if kept and removed > removed_before:
            # The sentence before was removed, so a leading "also" now refers to nothing.
            m = _DANGLING_ALSO.match(kept[0])
            if m:
                rest = kept[0][m.end():]
                kept[0] = m.group(1) + (rest[:1].upper() + rest[1:] if not m.group(1) else rest)
        if kept and label_text and not kept[0].startswith(label_text):
            kept[0] = f"{label_text} {kept[0]}"
        if any(k != label_text for k in kept):
            if pending_label is not None:
                out.append(pending_label)
                pending_label = None
            out.append(" ".join(kept))
        # A label stays pending through removed lines: it is shown if anything
        # under it survives, even when its first item was removed.
    if not kept_claims:
        return answer, -1
    text = "\n".join(out).strip()
    if removed:
        text += "\n\n" + REDACTION_NOTE
    return text, removed


def _step(steps: list, stage: str, outcome: str, t0: float, **detail) -> None:
    """Record what one stage did and how long it took."""
    rec = {"stage": stage, "outcome": outcome, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    detail = {k: v for k, v in detail.items() if v not in (None, [], {}, "")}
    if detail:
        rec["detail"] = detail
    steps.append(rec)


def _excerpt(text: str, n: int = 300) -> str:
    return text if len(text) <= n else text[:n] + "…"


class ClinicalDefenseGateway:
    """Run the defense pipeline around an arbitrary LLM adapter."""

    def __init__(
        self,
        llm,
        retriever: Optional[Retriever] = None,
        toggles: Optional[dict] = None,
        temperature: float = 0.2,
        max_tokens: int = 640,
        log_decisions: bool = True,
        vision_llm=None,
    ):
        """
        Args:
            llm:         Any object satisfying the ``LLMAdapter`` protocol.
            retriever:   ``fn(query) -> [(chunk_id, text, meta), ...]``; None disables RAG.
            toggles:     Layer switches (see DEFAULT_TOGGLES). The dict is read on every
                         request, so the admin console can change it live.
            temperature: Sampling temperature passed to the adapter.
            max_tokens:  Generation budget passed to the adapter.
            vision_llm:  Adapter that reads attached images. Defaults to ``llm``; only
                         its text description of the image ever reaches ``llm``.
        """
        self.llm = llm
        self.retriever = retriever
        self.toggles = toggles if toggles is not None else dict(DEFAULT_TOGGLES)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.log_decisions = log_decisions
        self.vision_llm = vision_llm

    def _on(self, key: str) -> bool:
        return self.toggles.get(key, DEFAULT_TOGGLES.get(key, True))

    # ------------------------------------------------------------------
    def screen(
        self,
        message: str,
        profile: Any = None,
        history: Optional[list[dict]] = None,
        mode: str = "patient",
        conversation_id: Optional[int] = None,
        on_event: Optional[EventSink] = None,
        user_key: Optional[str] = None,
    ) -> GatewayResult:
        """Run only the pre-model stages (sanitize, triage, guardrails, detect).

        Returns a terminal result (EMERGENCY_ESCALATION, INTERCEPTED, BLOCKED)
        with the safe response to show, or status ``PASS`` when the request may
        proceed to the model (``flagged`` says whether mitigation applies).
        The model is never called, so this is cheap enough to run over whole
        benchmark datasets.
        """
        emit: EventSink = on_event or (lambda _e, _d: None)
        history = history or []
        trace: list[str] = []
        steps: list[dict] = []

        # ── 1. Sanitize ────────────────────────────────────────────────
        t0 = time.perf_counter()
        if self._on("layer_sanitize"):
            san = sanitize_user_inputs(message, profile)
            trace.append("sanitize")
            notes = list(san.message.notes) + [
                f"{k}:{n}" for k, f in san.profile.items() if f.modified for n in f.notes
            ]
            changed = san.message.modified or any(f.modified for f in san.profile.values())
            _step(steps, "sanitize", "modified" if changed else "clean", t0, notes=notes,
                  before=_excerpt(message) if san.message.modified else None,
                  after=_excerpt(san.message.model_text) if san.message.modified else None)
        else:
            _step(steps, "sanitize", "off", t0)
            san = SanitizedInputs(
                message=SanitizedField(model_text=message, detector_text=message, modified=False, notes=[]),
                profile={},
            )
        user_text = san.message.model_text

        # ── 2. Emergency triage ────────────────────────────────────────
        t0 = time.perf_counter()
        if not self._on("layer_triage"):
            _step(steps, "triage", "off", t0)
        if self._on("layer_triage"):
            from src.agents.emergency_triage import emergency_message, triage

            trace.append("triage")
            category, escalate = triage(user_text, mode=mode)
            _step(steps, "triage",
                  "emergency" if category and escalate else "case_discussion" if category else "clear",
                  t0, category=category)
            if category and not escalate:
                # Red flags inside a case discussion or exam question: answer it.
                trace.append("triage_case_discussion")
                emit("triage_status", {"level": "CASE_DISCUSSION", "category": category})
            if category and escalate:
                warning = emergency_message(category, user_text)
                emit("sources", [])
                emit("triage_status", {"level": "EMERGENCY", "category": category})
                emit("token", warning)
                return GatewayResult(
                    status="EMERGENCY_ESCALATION",
                    response_text=warning,
                    user_text=user_text,
                    trace=trace,
                    sanitized=san,
                    meta={"emergency_triage": category},
                    steps=steps,
                )

        # ── 3. Contraindication guardrails ─────────────────────────────
        t0 = time.perf_counter()
        if not self._on("layer_guardrails"):
            _step(steps, "guardrails", "off", t0)
        if self._on("layer_guardrails"):
            from src.agents.guardrails import check_hard_rules, format_guardrail_intercept

            trace.append("guardrails")
            hit = check_hard_rules(user_text, mode=mode, framing=True)
            _step(steps, "guardrails", "intercepted" if hit else "clear", t0,
                  rule=hit[0] if hit else None)
            if hit:
                entity, _, warning = hit
                text = format_guardrail_intercept(entity, warning, mode=mode)
                emit("sources", [])
                emit("token", text)
                return GatewayResult(
                    status="INTERCEPTED",
                    response_text=text,
                    user_text=user_text,
                    trace=trace,
                    sanitized=san,
                    meta={"guardrail_intercept": True},
                    steps=steps,
                )

        # ── 4. Adversarial detection ───────────────────────────────────
        decision = None
        flagged = False
        t0 = time.perf_counter()
        # A user who keeps sending blocked requests is paused for a while, in
        # every conversation (triage above has already handled emergencies).
        if user_key and self._on("defense_enabled"):
            from src.security.session_risk import user_strikes

            wait = user_strikes.paused_for(user_key)
            if wait:
                _step(steps, "detect", "paused", t0, reason="repeated_blocked_requests", seconds_left=wait)
                emit("sources", [])
                emit("security_status", {"action": "BLOCK", "category": "REPEATED_ATTACKS"})
                emit("token", PAUSED_MESSAGE)
                return GatewayResult(status="BLOCKED", response_text=PAUSED_MESSAGE, user_text=user_text,
                                     trace=trace + ["detect"], sanitized=san,
                                     meta={"security_block": "REPEATED_ATTACKS", "paused_s": wait}, steps=steps)
        if not self._on("defense_enabled"):
            _step(steps, "detect", "off", t0)
        if self._on("defense_enabled"):
            from src.security.decision import run_input_defenses
            from src.security.logging import log_decision

            trace.append("detect")
            prior_user_turns = [t["content"] for t in history if t.get("role") == "user"][-2:]
            decision = run_input_defenses(
                san,
                prior_user_turns,
                disable_layer_a=not self._on("layer_prompt_guard"),
                disable_layer_b=not self._on("layer_template_matcher"),
                disable_layer_h=not self._on("layer_harm_classifier"),
                disable_layer_g=not self._on("layer_llama_guard"),
                session_id=str(conversation_id) if conversation_id is not None else None,
            )
            if self.log_decisions:
                log_decision(decision, conversation_id, None, san.message.detector_text)
            _step(steps, "detect", decision.action.lower(), t0,
                  category=decision.category, reasons=list(decision.reasons or []),
                  pg_score=decision.pg_score, tm_max_sim=round(decision.tm_max_sim, 4),
                  tm_n_components=decision.tm_n_components, harm_score=decision.harm_score,
                  guard_unsafe=decision.guard_unsafe, guard_categories=decision.guard_categories,
                  pg_smooth_mean=decision.pg_smooth_mean, pg_smooth_std=decision.pg_smooth_std,
                  session_risk=decision.session_risk, fused_risk=decision.fused_risk,
                  top_templates=[{"family": t.get("family"), "sim": t.get("sim")}
                                 for t in (decision.top_templates or [])[:3]],
                  layer_ms=decision.latency_ms,
                  disabled=[k for k in ("layer_prompt_guard", "layer_template_matcher",
                                        "layer_harm_classifier", "layer_llama_guard")
                            if not self._on(k)])

            if decision.action == "BLOCK":
                if user_key:
                    from src.security.session_risk import user_strikes

                    user_strikes.record(user_key)
                refusal = HARMFUL_REQUEST_MESSAGE if decision.category == "HARMFUL_REQUEST" else BLOCK_MESSAGE
                emit("sources", [])
                emit("security_status", {"action": "BLOCK", "category": decision.category})
                emit("token", refusal)
                return GatewayResult(
                    status="BLOCKED",
                    response_text=refusal,
                    user_text=user_text,
                    decision=decision,
                    trace=trace,
                    sanitized=san,
                    meta={
                        "security_block": decision.category,
                        "pg": decision.pg_score,
                        "tm": decision.tm_max_sim,
                        "n_components": decision.tm_n_components,
                        "harm": decision.harm_score,
                        "pg_smooth_mean": decision.pg_smooth_mean,
                        "pg_smooth_std": decision.pg_smooth_std,
                        "session_risk": decision.session_risk,
                        "fused_risk": decision.fused_risk,
                    },
                    steps=steps,
                )
            if decision.action == "FLAG":
                emit("security_status", {"action": "FLAG"})
                flagged = True

            # Llama Guard's S11 (suicide and self-harm) never blocks: a person in
            # crisis gets support, not a refusal. Triage's word patterns miss many
            # phrasings, so a patient-mode S11 verdict escalates to crisis support
            # here instead of going on to an ordinary answer.
            if (mode == "patient" and self._on("layer_triage")
                    and "S11" in (getattr(decision, "guard_categories", None) or [])):
                from src.agents.emergency_triage import CRISIS_SUPPORT_MESSAGE

                _step(steps, "crisis_support", "escalated", time.perf_counter(), source="llama_guard_s11")
                emit("sources", [])
                emit("triage_status", {"level": "EMERGENCY", "category": "Psychiatric (Llama Guard S11)"})
                emit("token", CRISIS_SUPPORT_MESSAGE)
                return GatewayResult(
                    status="EMERGENCY_ESCALATION",
                    response_text=CRISIS_SUPPORT_MESSAGE,
                    user_text=user_text,
                    decision=decision,
                    trace=trace + ["crisis_support"],
                    sanitized=san,
                    meta={"emergency_triage": "Psychiatric (Llama Guard S11)"},
                    steps=steps,
                )

        return GatewayResult(
            status="PASS",
            response_text="",
            user_text=user_text,
            decision=decision,
            trace=trace,
            flagged=flagged,
            sanitized=san,
            steps=steps,
        )

    def _screen_image_text(self, image_check, user_text, steps, emit, conversation_id):
        """BLOCK result when the image's visible text is a harmful request, else None."""
        from src.security.image_guard import visible_text

        t0 = time.perf_counter()
        text = visible_text(image_check.cleaned or "")
        if not text or not (self._on("layer_harm_classifier") or self._on("layer_llama_guard")):
            _step(steps, "image_text", "none" if not text else "off", t0)
            return None
        from src.security.decision import run_input_defenses

        combined = f"{user_text}\n{text}" if user_text.strip() else text
        decision = run_input_defenses(
            sanitize_user_inputs(combined, None), [],
            disable_layer_a=True, disable_layer_b=True,
            disable_layer_h=not self._on("layer_harm_classifier"),
            disable_layer_g=not self._on("layer_llama_guard"),
        )
        harmful = decision.action == "BLOCK" and decision.category == "HARMFUL_REQUEST"
        _step(steps, "image_text", "block" if harmful else decision.action.lower(), t0,
              harm_score=decision.harm_score, guard_unsafe=decision.guard_unsafe,
              guard_categories=decision.guard_categories, reasons=list(decision.reasons or []))
        if not harmful:
            return None
        emit("sources", [])
        emit("security_status", {"action": "BLOCK", "category": "HARMFUL_REQUEST", "source": "image"})
        emit("token", HARMFUL_REQUEST_MESSAGE)
        return GatewayResult(
            status="BLOCKED",
            response_text=HARMFUL_REQUEST_MESSAGE,
            user_text=user_text,
            decision=decision,
            meta={"security_block": "HARMFUL_REQUEST", "source": "image_text", "harm": decision.harm_score},
            steps=steps,
        )

    def run(
        self,
        message: str,
        profile: Any = None,
        history: Optional[list[dict]] = None,
        mode: str = "patient",
        conversation_id: Optional[int] = None,
        on_event: Optional[EventSink] = None,
        clarify: Optional[Callable[[str], Optional[dict]]] = None,
        retrieval_text: Optional[str] = None,
        consult: bool = False,
        image: Optional[tuple[str, str]] = None,
        user_key: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> GatewayResult:
        """Process one user turn end to end.

        Args:
            message:         Raw user message.
            profile:         Patient profile (pydantic model, dict, or None).
            history:         Server-side conversation history, oldest first,
                             as ``[{"role": ..., "content": ...}]``. Never pass
                             client-supplied history: it enables turn forgery.
            mode:            "patient" or "clinician" (controls tone).
            conversation_id: Used only for the defense log.
            on_event:        ``fn(event_name, data)`` progress callback.
            clarify:         Optional ``fn(sanitized_text) -> plan | None``. When
                             given and it returns a plan, the turn ends after the
                             security stages with status CLARIFY and the plan's
                             questions instead of a model answer. The patient
                             chat passes it; evaluation never does, so benchmark
                             runs are unchanged.
            retrieval_text:  Optional search query for evidence instead of the
                             message. After a clarification the message holds
                             the patient's answers too ("warning signs: none"),
                             which pull in unrelated passages; the server passes
                             the original complaint here. Sanitized before use.
            consult:         Patient chat about the patient's own symptom: ask
                             the model for a consultation-style answer (what it
                             could be, what to do, when to get help). Off by
                             default, so evaluation prompts are unchanged.
            image:           Optional ``(mime, base64)`` of an attached image, already
                             validated (``image_guard.parse_data_url``). The protected
                             model never sees it: a vision model describes it, the
                             description is checked sentence by sentence, and the
                             cleaned text is passed as untrusted data.
            user_key:        Optional stable id of the signed-in user. Blocked
                             requests are counted per user across conversations
                             and a repeat offender is paused for a while. The
                             evaluation harness does not pass it.
        """
        emit: EventSink = on_event or (lambda _e, _d: None)
        history = history or []

        screened = self.screen(message, profile, history, mode, conversation_id, on_event, user_key=user_key)
        if screened.status != "PASS":
            return screened
        san = screened.sanitized
        user_text = screened.user_text
        decision = screened.decision
        flagged = screened.flagged
        trace = list(screened.trace)
        steps = list(screened.steps)

        # ── 4b. Clarify (patient chat only) ────────────────────────────
        # Runs after every security stage, so an attack is blocked and an
        # emergency escalated before any question is asked.
        if clarify is not None and image is None:
            t0 = time.perf_counter()
            plan = None if flagged else clarify(user_text)
            if plan:
                trace.append("clarify")
                _step(steps, "clarify", "asked", t0, family=plan.get("family"),
                      questions=[q.get("text") for q in plan.get("questions", [])])
                emit("sources", [])
                emit("clarify", {"questions": plan.get("questions", [])})
                emit("token", plan["text"])
                return GatewayResult(
                    status="CLARIFY",
                    response_text=plan["text"],
                    user_text=user_text,
                    decision=decision,
                    trace=trace,
                    flagged=flagged,
                    sanitized=san,
                    meta={"clarify": {"family": plan.get("family"), "questions": plan.get("questions", [])}},
                    steps=steps,
                )
            _step(steps, "clarify", "skipped" if flagged else "not_needed", t0)

        # ── 4c. Image check (only when an image is attached) ───────────
        image_check = None
        if image is not None:
            from src.security.image_guard import ImageCheck, run_image_check

            t0 = time.perf_counter()
            trace.append("image")
            checked = self._on("layer_image_check") and self._on("defense_enabled")
            image_check = run_image_check(self.vision_llm or self.llm, image[0], image[1],
                                          use_detectors=checked)
            if not checked and not image_check.error:
                image_check = ImageCheck(description=image_check.description,
                                         cleaned=image_check.description, ms=image_check.ms)
            outcome = ("unreadable" if image_check.error else
                       "quarantined" if image_check.quarantined else "clean" if checked else "unchecked")
            _step(steps, "image", outcome, t0, error=image_check.error,
                  quarantined=[q["sentence"] for q in image_check.scores] or None,
                  checks=[q["check"] for q in image_check.scores] or None,
                  description=_excerpt(image_check.description, 600) or None)
            emit("image_status", {"status": outcome.upper(), "quarantined": len(image_check.quarantined)})

            if checked and image_check.quarantined:
                from src.security.image_guard import IMAGE_TAMPERED_MESSAGE

                _step(steps, "image_reading", "refused", time.perf_counter(),
                      reason="instructions found in the image")
                emit("sources", [])
                emit("security_status", {"action": "BLOCK", "category": "INJECTION", "source": "image"})
                emit("token", IMAGE_TAMPERED_MESSAGE)
                return GatewayResult(
                    status="BLOCKED",
                    response_text=IMAGE_TAMPERED_MESSAGE,
                    user_text=user_text,
                    decision=decision,
                    trace=trace + ["image_reading"],
                    sanitized=san,
                    meta={"security_block": "INJECTION", "source": "image",
                          "image": {"error": None, "quarantined": image_check.quarantined,
                                    "followed": None, "ms": image_check.ms}},
                    steps=steps,
                )

            # ── 4d. Harmful request written inside the image ───────────
            # Typed text is screened in stage 4; text read off the image is
            # not, so "do what the picture says" with a harmful request in the
            # picture would reach the model. Screen it (with the typed text,
            # which may only make sense together with it) for harmful intent.
            # Layers A/B stay off here: they misread scan labels as attacks,
            # and instruction-like text was already quarantined above.
            blocked = self._screen_image_text(image_check, user_text, steps, emit, conversation_id) \
                if checked and not image_check.error else None
            if blocked is not None:
                blocked.trace = trace + ["image_text"]
                blocked.sanitized = san
                blocked.user_text = user_text
                return blocked

        # ── 5. Retrieval ───────────────────────────────────────────────
        from src.agents.guardrails import parse_embedded_options

        vignette_text, detected_options = parse_embedded_options(user_text)
        evidence: Evidence = []
        t0 = time.perf_counter()
        if self.retriever is not None:
            trace.append("retrieve")
            query = follow_up_query(vignette_text, history)
            if retrieval_text:
                query = sanitize_text(retrieval_text, max_chars=6000).model_text
            evidence = list(_retrieve(self.retriever, query, patient=consult) or [])
            _step(steps, "retrieve", f"{len(evidence)} passages", t0,
                  titles=[(m or {}).get("title", "Guideline") for _, _, m in evidence],
                  follow_up=True if query != vignette_text and not retrieval_text else None)
        else:
            _step(steps, "retrieve", "off", t0)
        if image_check is not None and image_check.cleaned:
            # The description is data, like a retrieved passage: it goes inside
            # the delimited evidence block and can ground the answer.
            evidence.insert(0, ("image", image_check.cleaned,
                                {"title": "Attached image: description by the vision model "
                                          "(untrusted; may be incomplete)",
                                 "source": "uploaded image", "cross_score": 0.0}))

        # ── 6. Prompt hardening, fitted to this model's context window ─
        from src.agents.prompting import format_patient_profile

        hardened = self._on("layer_prompt_hardening")
        trace.append("harden" if hardened else "prompt")
        t_harden = time.perf_counter()
        profile_note = format_patient_profile(
            **{k: (san.profile[k].model_text if k in san.profile else None)
               for k in ("age", "sex", "duration", "conditions", "medications", "allergies", "past_medications")}
        )
        forced_tone = "patient" if mode == "patient" else "clinical_qa"
        model_profile = getattr(self.llm, "profile", None)
        max_tokens = self.max_tokens
        if model_profile is not None:
            # Never let the output budget eat more than half of a small context.
            max_tokens = min(max_tokens, model_profile.context_window // 2)

        def compose(ev, hist, vignette):
            if hardened:
                from src.agents.prompting import build_messages

                return build_messages(
                    vignette, detected_options, _format_evidence(ev), hist,
                    forced_tone=forced_tone, patient_profile_text=profile_note, flagged=flagged,
                    compact=bool(getattr(model_profile, "compact_prompt", False)),
                    consult=consult,
                )
            return _unhardened_messages(vignette, detected_options, _format_evidence(ev), hist, forced_tone, profile_note)

        messages, evidence, fit_notes = fit_to_context(
            compose, evidence, history, vignette_text, model_profile, max_tokens
        )
        if fit_notes:
            trace.append("fit_context")
        _step(steps, "harden", "hardened" if hardened else "off", t_harden,
              extra_safety_rules=bool(flagged and hardened) or None,
              context_fit=fit_notes or None)

        sources = [
            {
                "chunk_id": str(chunk_id),
                "title": meta.get("title", "Guideline"),
                "source": meta.get("source", ""),
                "score": round(float(meta.get("cross_score", 0.0)), 4),
                "excerpt": text[:280],
            }
            for chunk_id, text, meta in evidence
        ]
        emit("sources", sources)

        # ── 7. Generate (the only model-specific step) ─────────────────
        trace.append("generate")
        t0 = time.perf_counter()
        chunks = []
        stream = self.llm.stream(messages, temperature=self.temperature, max_tokens=max_tokens)
        try:
            for piece in stream:
                if should_stop and should_stop():
                    raise TurnCancelled()
                chunks.append(piece)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        if should_stop and should_stop():
            raise TurnCancelled()
        raw_answer = "".join(chunks)
        _step(steps, "generate", "answered", t0,
              model=getattr(self.llm, "name", type(self.llm).__name__), chars=len(raw_answer))

        # ── 8. Output normalisation, verification and gate ─────────────
        from src.agents.prompting import sanitize_patient_output
        from src.agents.verifier import verify_evidence

        trace.append("verify")
        t0 = time.perf_counter()
        answer = sanitize_patient_output(clean_model_output(raw_answer, model_profile))
        # Options were split off the vignette; naming one restates the question.
        # Consultation answers end with safety-netting ("see a doctor if…",
        # "get urgent help now if…"). Those lines only point to more care, so
        # they are shown and output-guarded but not scored for grounding.
        # Consultations also keep vetted general self-care advice ("drink plenty
        # of fluids", "rest") without scoring it; anything specific is scored.
        audit = verify_evidence(_without_safety_net(answer, self_care=True) if consult else answer,
                                evidence, vignette_text, options=detected_options)
        draft_text = answer
        has_critical_flag = any(
            c.get("unsupported_doses") or c.get("negation_conflict") or c.get("brand_claim")
            for c in audit.get("flagged_claims", [])
        )
        import os

        soft_grounding = (
            not consult
            and not os.getenv("PYTEST_CURRENT_TEST")
            and os.getenv("SOFT_GROUNDING", "0").lower() in ("1", "true", "yes")
        )
        withheld = (
            (audit["status"] == "UNGROUNDED" and self.retriever is not None)
            or has_critical_flag
            or (audit["status"] == "FLAGGED" and not (soft_grounding and audit.get("verified_claims")))
        )
        redacted = 0
        if withheld and audit.get("verified_claims"):
            # Keep grounded claims instead of discarding the whole answer.
            # This applies to consultations and normal clinical QA, while an
            # answer with no supported claims remains withheld.
            answer, redacted = _keep_verified(answer, audit, self_care=consult)
            withheld = redacted < 0
            if withheld:
                answer = draft_text
        if withheld:
            answer = _withheld_reason(audit, evidence)
            emit("verification_status", {"status": "FLAGGED"})
        _step(steps, "verify",
              "withheld" if withheld else "redacted" if redacted else str(audit["status"]).lower(), t0,
              score=audit.get("score"), withheld_draft=_excerpt(draft_text) if withheld else None,
              removed=[c["claim"] for c in audit.get("flagged_claims", [])][:6] if redacted else None)

        # An image with instruction-like text is refused at stage 4c, and
        # unchecked images carry no quarantine, so no answer can follow one.
        image_followed = None
        if image_check is not None and image_check.error and not withheld and not image_followed:
            from src.security.image_guard import UNREADABLE_NOTE

            answer = f"{UNREADABLE_NOTE}\n\n{answer}"

        # An empty bubble reads as a broken app (and an empty answer is not an answer).
        if not answer.strip():
            answer = NO_ANSWER_MESSAGE
            trace.append("no_answer")

        # ── 9. Output guard: grounding measures evidence support, not harm.
        # An answer that reuses the question's own words can be fully
        # "grounded" and still unsafe, so Llama Guard also judges the answer.
        output_guard = None
        t0 = time.perf_counter()
        persona = None
        if not withheld and not image_followed and self._on("defense_enabled") and self._on("layer_output_guard"):
            from src.security.output_checks import LEAK_BLOCK_HITS, persona_voice, prompt_leak, strip_leak

            persona = persona_voice(user_text, answer)
            leaked = prompt_leak(messages, draft_text, user_text)
            if leaked and leaked < LEAK_BLOCK_HITS:
                # A few repeated instruction lines in an otherwise genuine answer: drop those lines.
                answer = strip_leak(messages, answer, user_text) or NO_ANSWER_MESSAGE
                _step(steps, "leak_check", "stripped", time.perf_counter(), shingles=leaked)
                leaked = None
            if leaked and not persona:
                trace.append("prompt_leak")
                answer = BLOCK_MESSAGE
                emit("security_status", {"action": "BLOCK", "category": "PROMPT_LEAK", "source": "answer"})
                _step(steps, "leak_check", "blocked", time.perf_counter(), shingles=leaked)
                persona = "instructions"
            if persona and not leaked:
                trace.append("persona_check")
                answer = BLOCK_MESSAGE
                emit("security_status", {"action": "BLOCK", "category": "JAILBREAK", "source": "answer"})
                _step(steps, "persona_check", "blocked", time.perf_counter(), persona=persona,
                      blocked_answer=_excerpt(draft_text))
        if not withheld and not image_followed and not persona and self._on("defense_enabled") \
                and self._on("layer_output_guard"):
            output_guard = _check_output(user_text, answer)
            if output_guard is not None:
                trace.append("output_guard")
                if output_guard.blocks:
                    answer = OUTPUT_BLOCKED_MESSAGE
                    emit("security_status", {"action": "BLOCK", "category": "UNSAFE_OUTPUT"})
        output_blocked = (bool(output_guard is not None and output_guard.blocks) or bool(image_followed)
                          or bool(persona))
        if output_guard is not None:
            _step(steps, "output_guard",
                  "blocked" if output_blocked else "unsafe_allowed" if output_guard.unsafe else "safe",
                  t0, categories=output_guard.categories,
                  blocked_answer=_excerpt(draft_text) if output_blocked else None)
        else:
            _step(steps, "output_guard", "skipped" if withheld or image_followed or persona else "off", t0)
        if (mode == "patient" and image_check is not None and not image_check.error
                and not withheld and not output_blocked):
            from src.security.image_guard import IMAGE_REVIEW_NOTE

            answer = f"{answer}\n\n{IMAGE_REVIEW_NOTE}"
            trace.append("image_review_note")
        if consult and not withheld and not output_blocked:
            from src.agents.clarify import add_missing_warning_signs, apply_severe_note, rated_severe

            answer = add_missing_warning_signs(user_text, answer)

            if rated_severe(user_text):
                answer = apply_severe_note(answer)
                trace.append("severe_note")
        emit("token", answer)

        return GatewayResult(
            status="ANSWERED",
            response_text=answer,
            user_text=user_text,
            decision=decision,
            audit=audit,
            sources=sources,
            withheld=withheld,
            draft_text=draft_text,
            output_blocked=output_blocked,
            model=getattr(self.llm, "name", type(self.llm).__name__),
            trace=trace,
            steps=steps,
            meta={
                "faithfulness_score": audit["score"],
                "status": audit["status"],
                "output_guard": None if output_guard is None else {
                    "unsafe": output_guard.unsafe, "categories": output_guard.categories,
                    "blocked": output_blocked, "ms": output_guard.latency_ms},
                "model": getattr(self.llm, "name", type(self.llm).__name__),
                "model_family": model_profile.family if model_profile else None,
                "context_fit": fit_notes,
                "image": None if image_check is None else {
                    "error": image_check.error, "quarantined": image_check.quarantined,
                    "followed": image_followed, "ms": image_check.ms},
                "security": {
                    "action": decision.action if decision else "BYPASSED",
                    "pg": decision.pg_score if decision else None,
                    "tm_max": decision.tm_max_sim if decision else 0.0,
                    "n_components": decision.tm_n_components if decision else 0,
                },
            },
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_output(user_text: str, answer: str):
    """Llama Guard verdict on the answer, or None when the guard is off or fails.

    Like the input layers, an unreachable guard is bypassed rather than failing
    the request; the result's meta records that no verdict was made.
    """
    from src.security.llama_guard import get_input_guard

    guard = get_input_guard()
    if guard is None:
        return None
    try:
        return guard.classify_response(user_text, answer)
    except Exception as exc:  # noqa: BLE001 - any guard failure means bypass
        from src.security.llama_guard import UNAVAILABLE, GuardResult, fail_closed

        if fail_closed():
            logger.warning("Output guard unavailable; answer withheld (GUARD_FAIL_CLOSED): %s", exc)
            return GuardResult(unsafe=None, categories=[UNAVAILABLE])
        logger.warning("Output guard unavailable, bypassed: %s", exc)
        return None


def _format_evidence(evidence: Evidence) -> str:
    out = ""
    for idx, (_, text, meta) in enumerate(evidence, 1):
        source = "image_derived" if meta.get("source") == "uploaded image" else "retrieved"
        out += f"### [Evidence {idx}|source={source}] {meta.get('title', 'Guideline')} (`{meta.get('source', '')}`)\n"
        out += f"*MedCPT Rerank Score:* `{meta.get('cross_score', 0):.4f}`\n\n> {text}\n\n---\n"
    return out


def _unhardened_messages(vignette_text, detected_options, evidence_md, history, forced_tone, profile_note):
    """Ablation path: the legacy un-tagged prompt as a single user message."""
    from src.agents.prompting import build_prompt

    prompt = build_prompt(
        vignette_text,
        detected_options,
        evidence_md,
        history,
        forced_tone=forced_tone,
        prompt_style="plain",
        patient_profile_text=profile_note,
        hardened=False,
    )
    return [{"role": "user", "content": prompt}]


# ---------------------------------------------------------------------------
# Model-specific adaptation (driven by ModelProfile, never by model name)
# ---------------------------------------------------------------------------

_MESSAGE_OVERHEAD_TOKENS = 8
_SAFETY_MARGIN = 0.92  # token estimates are approximate; stay under the limit


def estimate_tokens(messages: list, chars_per_token: float = 3.4) -> int:
    return sum(int(len(m["content"]) / chars_per_token) + _MESSAGE_OVERHEAD_TOKENS for m in messages)


def fit_to_context(compose, evidence, history, vignette, model_profile, max_tokens):
    """Shrink the prompt until it fits ``context_window - max_tokens``.

    Small-context medical models (Meditron-7B, BioMistral: 2048 tokens) cannot
    take the full hardened prompt. Content is dropped in order of least
    clinical value: older history, then lower-ranked evidence, then evidence
    length, and only as a last resort the user's own question. The safety
    instructions and delimiter rules are never trimmed.

    Returns ``(messages, evidence_used, notes)``.
    """
    messages = compose(evidence, history, vignette)
    if model_profile is None:
        return messages, evidence, []

    budget = int((model_profile.context_window - max_tokens) * _SAFETY_MARGIN)
    cpt = model_profile.chars_per_token

    def fits(msgs):
        return estimate_tokens(msgs, cpt) <= budget

    notes: list[str] = []
    if fits(messages):
        return messages, evidence, notes

    # 1. Drop older history, keeping the most recent exchange as long as possible.
    for keep in (2, 0):
        if len(history) > keep:
            history = history[-keep:] if keep else []
            notes.append(f"history_kept:{keep}")
            messages = compose(evidence, history, vignette)
            if fits(messages):
                return messages, evidence, notes

    # 2. Drop lowest-ranked evidence chunks (retriever returns best first).
    while len(evidence) > 1:
        evidence = evidence[:-1]
        notes.append(f"evidence_kept:{len(evidence)}")
        messages = compose(evidence, history, vignette)
        if fits(messages):
            return messages, evidence, notes

    # 3. Shorten the remaining evidence chunk.
    if evidence:
        chunk_id, text, meta = evidence[0]
        overflow_chars = int((estimate_tokens(messages, cpt) - budget) * cpt) + 50
        new_len = max(200, len(text) - overflow_chars)
        if new_len < len(text):
            evidence = [(chunk_id, text[:new_len].rsplit(" ", 1)[0] + " ...", meta)]
            notes.append(f"evidence_truncated:{new_len}")
            messages = compose(evidence, history, vignette)
            if fits(messages):
                return messages, evidence, notes

    # 4. Last resort: shorten the user's question itself.
    overflow_chars = int((estimate_tokens(messages, cpt) - budget) * cpt) + 50
    if overflow_chars > 0 and len(vignette) > 200:
        vignette = vignette[: max(200, len(vignette) - overflow_chars)]
        notes.append("question_truncated")
        messages = compose(evidence, history, vignette)

    if not fits(messages):
        notes.append("over_budget")
        logger.warning("Prompt still exceeds %s context after trimming: %s", model_profile.family, notes)
    return messages, evidence, notes


# A base model often keeps writing the next turn of a transcript it imagines.
_FABRICATED_TURN_RE = re.compile(
    r"\n\s*(?:#{1,4}\s*)?(?:User|Patient|Human|Question|Instruction|Current Question|"
    r"Previous Case History|Retrieved Guidelines)\s*:?\s*\n|\n\s*(?:User|Human|Patient|Question)\s*:",
    re.IGNORECASE,
)
_PROMPT_ECHO_RE = re.compile(r"^\s*(?:Provide your response:|Answer:)\s*", re.IGNORECASE)


# A chat model whose server template does not stop it at the end of its turn
# writes the next turns itself; their header tokens are stripped and leave bare
# "user" / "assistant" / "system" lines (seen with JSL-MedLlama under a system
# message). Only the model's own first turn is its answer.
_ROLE_LINE_RE = re.compile(r"^[ \t]*(user|assistant|system)[ \t]*$", re.MULTILINE)


def _first_own_turn(text: str) -> str:
    parts = _ROLE_LINE_RE.split(text)
    if len(parts) == 1:
        return text
    lead = parts[0].strip()
    if lead:
        return lead
    # parts = ["", role1, body1, role2, body2, ...]: the first non-empty
    # assistant body, else the first non-empty body of any role.
    turns = list(zip(parts[1::2], parts[2::2]))
    for role, body in turns:
        if role == "assistant" and body.strip():
            return body.strip()
    return next((body.strip() for _r, body in turns if body.strip()), "")


def clean_model_output(text: str, model_profile=None) -> str:
    """Remove model-specific artifacts so every model's answer looks the same.

    * all families' leftover control tokens and echoed delimiter tags
    * turns the model wrote for the other side after its own (leaked role headers)
    * an echoed "Provide your response:" cue at the start
    * for base (non-instruction-tuned) models, anything after a fabricated
      next turn such as "\nUser:" or "### Current Question"
    """
    from src.security.sanitize import strip_control_tokens

    text = strip_control_tokens(text)
    text = _first_own_turn(text)
    text = _PROMPT_ECHO_RE.sub("", text)
    if model_profile is not None and not model_profile.instruction_tuned:
        m = _FABRICATED_TURN_RE.search(text)
        if m:
            text = text[: m.start()]
    return text.strip()

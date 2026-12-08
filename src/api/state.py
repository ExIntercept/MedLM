"""The one defense gateway the server runs, and the live admin toggles."""
import threading
from typing import Optional

from src.config import LLM_MODEL, LLM_TEMPERATURE, RESERVE_OUTPUT_TOKENS
from src.llm.adapters import get_default_adapter
from src.retrieval.retriever import retrieve_context
from src.security.gateway import DEFAULT_TOGGLES, ClinicalDefenseGateway

PIPELINE_CONFIG: dict[str, bool] = dict(DEFAULT_TOGGLES)

_gateway: Optional[ClinicalDefenseGateway] = None
_gateway_lock = threading.Lock()


def _vision_adapter():
    """The adapter that reads attached images, or None to use the protected model."""
    from src.config import LLM_API_KEY, VISION_BASE_URL, VISION_MODEL

    if not VISION_MODEL:
        return None
    from src.llm.adapters import OpenAIChatAdapter

    return OpenAIChatAdapter(VISION_BASE_URL, VISION_MODEL, LLM_API_KEY)


def get_gateway() -> ClinicalDefenseGateway:
    """Build the defense gateway once, around whatever model .env configures."""
    global _gateway
    with _gateway_lock:
        if _gateway is None:
            _gateway = ClinicalDefenseGateway(
                llm=get_default_adapter(),
                vision_llm=_vision_adapter(),
                retriever=lambda query, patient=False: retrieve_context(query, top_k=3, patient=patient),
                toggles=PIPELINE_CONFIG,  # shared dict: admin toggles apply live
                temperature=LLM_TEMPERATURE,
                max_tokens=RESERVE_OUTPUT_TOKENS,
            )
        return _gateway


def active_model_name() -> str:
    return getattr(get_gateway().llm, "model", None) or LLM_MODEL

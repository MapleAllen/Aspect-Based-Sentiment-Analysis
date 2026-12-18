"""LLM-based data augmentation (CDA/ADA, elaboration) and optional EDU segmentation."""

from absa_electra.augmentation.cda_ada import augment_cda_ada
from absa_electra.augmentation.elaboration import PERSONA_PROMPTS, augment_elaboration
from absa_electra.augmentation.llm_client import LLMClient, LLMSettings

__all__ = [
    "LLMClient",
    "LLMSettings",
    "PERSONA_PROMPTS",
    "augment_cda_ada",
    "augment_elaboration",
]

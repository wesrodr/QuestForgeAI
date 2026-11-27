"""Interpretação contextual extensível; rótulos desconhecidos são preservados."""

from __future__ import annotations

import re
import unicodedata

from backend.hybrid.knowledge_base import FEATURE_LEXICON, KNOWN_TYPE_TERMS


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text.strip()).split())


def interpret(theme: str, mission_type: str, description: str = "", universe: str = "", constraints: str = "", feature_lexicon=None) -> dict:
    raw = " ".join((theme, mission_type, description, universe, constraints))
    folded = unicodedata.normalize("NFC", raw).casefold()
    tokens = set(re.findall(r"[\wÀ-ÿ-]+", folded, flags=re.UNICODE))
    active_lexicon = feature_lexicon or FEATURE_LEXICON
    features = sorted(name for name, terms in active_lexicon.items() if tokens.intersection(terms))
    theme_tokens = set(re.findall(r"[\wÀ-ÿ-]+", unicodedata.normalize("NFC", theme).casefold(), flags=re.UNICODE))
    theme_terms = set().union(*FEATURE_LEXICON.values())
    known_themes = {"fantasia", "medieval", "futurista", "contemporâneo", "ficção científica"}
    unknown_terms = []
    if theme.casefold() not in known_themes and not theme_tokens.intersection(theme_terms):
        unknown_terms.append("tema: " + normalize(theme))
    type_tokens = set(re.findall(r"[\wÀ-ÿ-]+", unicodedata.normalize("NFC", mission_type).casefold(), flags=re.UNICODE))
    if not type_tokens.intersection(KNOWN_TYPE_TERMS):
        unknown_terms.append("tipo: " + normalize(mission_type))
    unknown = bool(unknown_terms)
    # Texto informado pelo usuário permanece literal; ausência não é preenchida com tema arbitrário.
    return {"theme": normalize(theme), "type": normalize(mission_type), "features": features,
            "description": normalize(description), "universe": normalize(universe),
            "constraints": normalize(constraints), "understanding": "insufficient_context" if unknown and not (description.strip() or universe.strip()) else ("lexicon_partial" if unknown or features else "user_context_only"),
            "unknown_terms": unknown_terms}

"""Official product choices shared by the API and interactive CLI."""

from __future__ import annotations

import unicodedata

THEMES = ("Fantasia", "Medieval", "Ficção científica", "Futurista")
MISSION_TYPES = (
    "Exploração", "Combate", "Investigação", "Sobrevivência",
    "Diplomacia e intriga social",
)
DIFFICULTIES = ("Fácil", "Médio", "Difícil")
THEME_DOMAIN_IDS = {
    "Fantasia": "quest_fantasy",
    "Medieval": "quest_medieval",
    "Ficção científica": "quest_science_fiction",
    "Futurista": "quest_futurist",
}


def fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.strip().casefold())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def select_official(value: object, options: tuple[str, ...], label: str) -> object:
    if not isinstance(value, str):
        return value
    aliases = {fold(option): option for option in options}
    if label == "Dificuldade" and fold(value) == "media":
        return "Médio"
    selected = aliases.get(fold(value))
    if selected is None:
        raise ValueError(f"{label} fora do domínio oficial. Opções: {', '.join(options)}.")
    return selected


def validate_universe_domain(theme: str, universe: str) -> None:
    if not universe.strip():
        return
    from backend.hybrid.world_knowledge import match_domains

    official_ids = set(THEME_DOMAIN_IDS.values())
    explicit = {item["id"] for item in match_domains(universe) if item["id"] in official_ids}
    expected = THEME_DOMAIN_IDS[theme]
    if explicit and expected not in explicit:
        raise ValueError(
            "O universo informado pertence a outro domínio temático; "
            f"selecione o tema compatível com {universe!r}."
        )

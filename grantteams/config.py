"""Central configuration: paths, environment variables, and scoring settings.

Credentials are NEVER stored in the repository (requirement 11). They are read from
environment variables, optionally loaded from a local `.env` file that is gitignored
and excluded from the submission zip. See `.env.example` for the expected keys.

Two naming conventions are accepted for the VT ARC LLM, because the mid-term spec and
the course labs disagree:
    spec:  VT_ARC_BASE_URL / VT_ARC_API_KEY / VT_ARC_MODEL
    labs:  OPEN_AI_ENDPOINT / OPEN_AI_API_KEY / OPEN_AI_MODEL
The spec names win when both are set.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Project root = the folder that contains this package. Every path is resolved from
# here so the app works no matter which directory `streamlit run` is launched from.
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
GRANTS_DB = DATA_DIR / "grants.json"           # the local JSON solicitation database
PROFILES_DIR = DATA_DIR / "profiles"           # frozen solicitation profiles (reproducibility)
SESSIONS_DIR = DATA_DIR / "sessions"           # persisted chat sessions (survive browser refresh)
TRACES_DIR = DATA_DIR / "traces"               # per-call LLM traces (observability)
CACHE_DIR = DATA_DIR / "cache"                 # LLM response cache + Elsevier cache
INDEX_DIR = DATA_DIR / "index"                 # ChromaDB + BM25 + side tables (built locally)
APPROVED_LOG = DATA_DIR / "approved_teams.jsonl"
PROMPTS_DIR = ROOT / "prompts"
CONFIG_DIR = ROOT / "config"
EVAL_DIR = ROOT / "eval"


def _env(*names: str, default: str | None = None) -> str | None:
    """Return the first non-empty environment variable among `names`."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value.strip()
    return default


@dataclass(frozen=True)
class LLMSettings:
    base_url: str | None
    api_key: str | None
    model: str            # "smart" tier: writes the team explanation
    fast_model: str       # "fast" tier: solicitation analysis + follow-up routing
    requests_per_minute: int
    # Equivalent-cost rates (USD per 1M tokens). VT ARC is free for students, so these
    # are configurable reference rates that let the user see what a build *would* cost.
    usd_per_m_input: float
    usd_per_m_output: float

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key)


@dataclass(frozen=True)
class EmbedSettings:
    backend: str          # "local" (Chroma's built-in ONNX MiniLM) or "ollama"
    ollama_endpoint: str | None
    ollama_model: str


@dataclass(frozen=True)
class Settings:
    llm: LLMSettings
    embed: EmbedSettings
    elsevier_api_key: str | None
    elsevier_insttoken: str | None
    scoring: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    llm = LLMSettings(
        base_url=_env("VT_ARC_BASE_URL", "OPEN_AI_ENDPOINT",
                      default="https://llm-api.arc.vt.edu/api/v1"),
        api_key=_env("VT_ARC_API_KEY", "OPEN_AI_API_KEY"),
        model=_env("VT_ARC_MODEL", "OPEN_AI_MODEL", default="vt-arc-llm"),
        fast_model=_env("VT_ARC_FAST_MODEL", default="DeepSeek-V4.1-Flash"),
        requests_per_minute=int(_env("VT_ARC_RPM", default="25")),
        usd_per_m_input=float(_env("COST_USD_PER_M_INPUT", default="0.15")),
        usd_per_m_output=float(_env("COST_USD_PER_M_OUTPUT", default="0.60")),
    )
    embed = EmbedSettings(
        backend=(_env("EMBED_BACKEND", default="local") or "local").lower(),
        ollama_endpoint=_env("OLLAMA_ENDPOINT"),
        ollama_model=_env("EMBED_MODEL", default="qwen3-embedding:8b"),
    )
    return Settings(
        llm=llm,
        embed=embed,
        elsevier_api_key=_env("ELSEVIER_API_KEY"),
        elsevier_insttoken=_env("ELSEVIER_INSTTOKEN"),
        scoring=load_scoring_config(),
    )


def load_scoring_config() -> dict:
    """Team-construction weights and thresholds live in config/scoring.yaml so they are
    visible, versioned and auditable — never buried in a prompt (requirement 10)."""
    path = CONFIG_DIR / "scoring.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, PROFILES_DIR, SESSIONS_DIR, TRACES_DIR, CACHE_DIR, INDEX_DIR):
        d.mkdir(parents=True, exist_ok=True)

"""The model layer: every model call goes through a LiteLLM Router.

Nodes ask for a *group* ("fast" or "smart"), never a model id. The groups,
their providers and the fallbacks live in config/models.yaml.

Unless every API key that file names is set (or with SUPPORT_AGENT_OFFLINE=1)
an offline fake model is used instead, so the agent and its tests run without any network.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from langchain_core.language_models import BaseChatModel
from litellm import Router

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "models.yaml"
GROUPS = ("fast", "smart", "guard")

Group = Literal["fast", "smart"]


@lru_cache(maxsize=1)
def _key_names() -> tuple[str, ...]:
    """The environment variables config/models.yaml reads its API keys from."""
    refs = [entry["litellm_params"].get("api_key", "") for entry in load_model_config()["model_list"]]
    return tuple(sorted({ref.removeprefix("os.environ/") for ref in refs if ref.startswith("os.environ/")}))


def missing_keys() -> list[str]:
    return [name for name in _key_names() if not os.getenv(name)]


def is_offline() -> bool:
    if os.getenv("SUPPORT_AGENT_OFFLINE", "").strip() == "1":
        return True
    return bool(missing_keys())


def load_model_config(path: Path = CONFIG_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ValueError(f"Model config not found: {path}")
    return yaml.safe_load(path.read_text())


def build_router(config: dict) -> Router:
    from support_agent.policy import get_policy

    allowed = set(get_policy().allowed_models)
    for entry in config["model_list"]:
        model = entry["litellm_params"]["model"]
        if model not in allowed:
            raise ValueError(f"Model {model} is not in allowed_models in config/policy.yaml")
    return Router(model_list=config["model_list"], **config.get("router_settings", {}))


@lru_cache(maxsize=1)
def _default_router() -> Router:
    return build_router(load_model_config())


def get_chat_model(group: str) -> BaseChatModel:
    if group not in GROUPS:
        raise ValueError(f"Unknown model group: {group}")
    if is_offline():
        from support_agent.offline_model import OfflineChatModel

        return OfflineChatModel(group=group, tags=[f"group:{group}"])

    from langchain_litellm import ChatLiteLLMRouter

    return ChatLiteLLMRouter(router=_default_router(), model_name=group, tags=[f"group:{group}"])

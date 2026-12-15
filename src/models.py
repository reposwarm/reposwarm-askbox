"""Which models a request may pick.

MODEL_TABLE is the agreed RepoSwarm model table (reposwarm-api
src/providers.json, ask-cli ModelAliases); keep them equal.
"""

import os

# alias: (Claude API / LiteLLM ID, Bedrock inference-profile ID)
MODEL_TABLE = {
    "sonnet": ("claude-sonnet-5-5", "us.anthropic.claude-sonnet-5-5"),
    "opus": ("claude-opus-5-5", "us.anthropic.claude-opus-5-5"),
    "haiku": ("claude-haiku-5-5", "us.anthropic.claude-haiku-5-5"),
    "fable": ("claude-fable-5-2", "us.anthropic.claude-fable-5-2"),
    "sonnet-4.6": ("claude-sonnet-4-6", "us.anthropic.claude-sonnet-4-6"),
    "opus-4.6": ("claude-opus-4-6", "us.anthropic.claude-opus-4-6-v1"),
}


class ModelNotAllowed(ValueError):
    pass


def _env_set(*names: str) -> set[str]:
    out = set()
    for name in names:
        out |= {v.strip() for v in os.environ.get(name, "").split(",") if v.strip()}
    return out


def resolve_request_model(model: str | None) -> str | None:
    """The model to run for a request's `model`, or None for the default.

    Accepted: MODEL_ID, ANTHROPIC_MODEL or an ASKBOX_ALLOWED_MODELS entry (as
    given); a table ID in the active mode's form (Bedrock IDs when
    CLAUDE_CODE_USE_BEDROCK=1, else plain IDs); or a table alias, which becomes
    that mode's ID (any case) so both adapters get a full ID. Anything else raises
    ModelNotAllowed.
    """
    model = (model or "").strip()
    if not model:
        return None
    if model in _env_set("MODEL_ID", "ANTHROPIC_MODEL", "ASKBOX_ALLOWED_MODELS"):
        return model
    column = 1 if os.environ.get("CLAUDE_CODE_USE_BEDROCK") == "1" else 0
    if model.lower() in MODEL_TABLE:
        return MODEL_TABLE[model.lower()][column]
    if model in {ids[column] for ids in MODEL_TABLE.values()}:
        return model
    mode = "Bedrock" if column else "Claude API"
    raise ModelNotAllowed(
        f"model is not allowed in {mode} mode. Use one of: {', '.join(MODEL_TABLE)} "
        f"or their {mode} IDs, or ask the operator to list it in ASKBOX_ALLOWED_MODELS"
    )

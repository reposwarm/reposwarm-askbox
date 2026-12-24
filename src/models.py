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

# Where a `us.` ID of a MODEL_TABLE model does not exist, or a narrower one does:
# region -> {prefix: the aliases with a profile of that prefix there}. A copy, for
# these models only, of BEDROCK_REGION_PROFILES in reposwarm/reposwarm
# src/model_ids.py (as of 2026-12-24). That one is the main table: change it first.
_ALL = frozenset(MODEL_TABLE)
_NO_FABLE = _ALL - {"fable"}
_JP = frozenset({"sonnet", "opus", "haiku", "sonnet-4.6"})
_CA = frozenset({"sonnet", "haiku"})
_REGION_PROFILES = {
    "eu-west-1": {"eu": _ALL},
    "eu-west-2": {"eu": _ALL},
    "eu-west-3": {"eu": _ALL},
    "eu-central-1": {"eu": _ALL},
    "eu-north-1": {"eu": _ALL},
    "eu-central-2": {"eu": _ALL},
    "eu-south-1": {"eu": _ALL},
    "eu-south-2": {"eu": _ALL},
    "ap-northeast-1": {"jp": _JP},
    "ap-northeast-3": {"jp": _JP},
    "ap-southeast-2": {"au": _NO_FABLE},
    "ap-southeast-4": {"au": _NO_FABLE},
    "ap-southeast-6": {"au": frozenset({"sonnet-4.6", "opus-4.6"})},
    "ap-south-1": {"in": frozenset({"haiku"})},
    "ap-south-2": {"in": frozenset({"haiku"})},
    "ca-central-1": {"us": _ALL},
    "ca-west-1": {"ca": _CA, "us": _ALL - _CA},
}


def bedrock_region() -> str:
    """The region the agent CLI calls, or "" when the environment names none.

    shortcut: a region set only in an AWS config file is not read; set AWS_REGION then.
    """
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or ""


def bedrock_model_for_region(model: str, region: str) -> str:
    """A MODEL_TABLE `us.` ID as the same model's profile in `region`, as the worker does it.

    US regions, GovCloud, China, ISO, EUSC and no region keep `us.`; a region or
    model with no narrower profile gets `global.`. Any other value is kept.
    """
    region = region.strip().lower()
    alias = next((a for a, (_, bedrock_id) in MODEL_TABLE.items() if bedrock_id == model), None)
    if not alias or not region or region.startswith(("us-", "cn-", "eusc-")) or "-iso" in region:
        return model
    profiles = _REGION_PROFILES.get(region, {})
    prefix = next((p for p, aliases in profiles.items() if alias in aliases), "global")
    return f"{prefix}.{model.removeprefix('us.')}"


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
    # The form of a table ID that a job shows once it ran.
    if column and model in {bedrock_model_for_region(ids[1], bedrock_region()) for ids in MODEL_TABLE.values()}:
        return model
    mode = "Bedrock" if column else "Claude API"
    raise ModelNotAllowed(
        f"model is not allowed in {mode} mode. Use one of: {', '.join(MODEL_TABLE)} "
        f"or their {mode} IDs, or ask the operator to list it in ASKBOX_ALLOWED_MODELS"
    )

"""Default model selection, explicit overrides and actual model identity checks."""

CHAT_MODEL = "gpt-4.1-mini"
CHAT_SNAPSHOT = "gpt-4.1-mini-2025-04-14"
MODEL_POLICY = "user_selected_gpt41mini_20261017"

# Known aliases retain reproducible snapshots, including explicit older-model requests.
HISTORICAL_SNAPSHOTS = {
    "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
}


def resolve_model(model=None):
    """Default to GPT-4.1-mini while respecting an explicitly selected model."""
    model = CHAT_MODEL if model is None else model
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model must be a nonempty string")
    if model == CHAT_MODEL:
        return CHAT_SNAPSHOT
    return HISTORICAL_SNAPSHOTS.get(model, model)


def model_matches(requested, returned):
    expected = resolve_model(requested)
    if not isinstance(returned, str):
        return False
    if returned == expected:
        return True
    # Known aliases are pinned exactly. Other explicit aliases may return a dated snapshot.
    return expected == requested and returned.startswith(expected + "-")


def recorded_snapshot(model):
    """Resolve a recorded profile for auditing; never route an inference request."""
    return resolve_model(model)

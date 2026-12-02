"""Placeholder: the app's doctor system prompt is private (see app_layer.py). Used only by the "-app" HealthBench
variants and the "through the app" QCM runs; the model-alone benchmarks do not need it."""
APP_MAX_TOKENS = 450


def system_prompt(*a, **k):
    raise NotImplementedError("the app's doctor prompt is private")

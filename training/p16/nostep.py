"""Matched ankle-only ablation: same preparation, same feedback, no step trigger."""
from balance import Controller as Adaptive
class Controller(Adaptive):
    step_enabled=False

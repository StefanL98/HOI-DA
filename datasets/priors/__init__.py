"""Dataset-level priors shared by data pipelines and models."""

from .text_prompts import render_object_prompts, render_verb_prompts

__all__ = ["render_object_prompts", "render_verb_prompts"]

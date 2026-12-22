"""Persistence interfaces for results and trained models.

Only load pickle files from trusted sources.
"""
from cpe727.results.storage import load_model, load_result, refresh_report, save_model, save_result

__all__ = ["load_model", "load_result", "refresh_report", "save_model", "save_result"]

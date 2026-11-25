"""Provide one actionable error for missing document export libraries."""
from importlib import import_module


def require_export_module(name):
    try:
        return import_module(name)
    except ImportError as error:
        raise ImportError(
            "Document export dependencies are unavailable. Run "
            "python -m pip install python-docx fpdf2 in the same Python "
            "environment that runs Streamlit, then restart the app."
        ) from error

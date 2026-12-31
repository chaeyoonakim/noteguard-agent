"""Model selection shared by the graph, the API health check and the evals.

Kept free of LangChain imports so `/health` can report the model cheaply.
"""

from __future__ import annotations

import os

DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"


def model_id() -> str:
    """Return the active model id: `NOTEGUARD_MODEL` if set and non-blank, else the default."""
    return os.getenv("NOTEGUARD_MODEL", "").strip() or DEFAULT_MODEL

"""Optional OpenAI-compatible narrative client.

The LLM is *never* given data access, code execution or order routing. It only
receives a compact numeric/text summary and returns prose. Disabled by default:
set TRADELAB_LLM_BASE_URL, TRADELAB_LLM_API_KEY and TRADELAB_LLM_MODEL to enable.
"""
from __future__ import annotations

import os
from typing import Any


def config_status() -> dict[str, Any]:
    base = os.environ.get("TRADELAB_LLM_BASE_URL", "").rstrip("/")
    return {
        "configured": bool(base and os.environ.get("TRADELAB_LLM_MODEL")),
        "base_url": base or None,
        "model": os.environ.get("TRADELAB_LLM_MODEL") or None,
        "api_key_set": bool(os.environ.get("TRADELAB_LLM_API_KEY")),
    }


def complete(prompt: str, *, timeout: float = 30.0) -> str | None:
    """Return narrative text, or None when unconfigured/unavailable."""
    status = config_status()
    if not status["configured"]:
        return None
    try:
        import httpx

        headers = {"Content-Type": "application/json"}
        key = os.environ.get("TRADELAB_LLM_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        response = httpx.post(
            f"{status['base_url']}/chat/completions",
            headers=headers,
            json={
                "model": status["model"],
                "temperature": 0.2,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a skeptical quantitative research reviewer. "
                            "Summarise evidence and overfitting risks. Never claim an "
                            "experiment was executed by you; you only read results."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=timeout,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"]).strip()
    except Exception:
        return None

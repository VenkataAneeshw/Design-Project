"""
inference.py
------------
Unified inference engine for Vision-Language Models (VLMs).

Supported backends:
  - OpenAI  (GPT-4o, GPT-4o-mini, etc.)
  - Google  (Gemini 2.0 Flash, Gemini 1.5 Pro, etc.)  [extensible]
  - HuggingFace local models                           [extensible stub]

All API keys are read exclusively from environment variables.
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from typing import List, Optional

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0          # Deterministic for reproducibility
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0             # seconds; exponential back-off


# ---------------------------------------------------------------------------
# Base adapter
# ---------------------------------------------------------------------------

class VLMAdapter(ABC):
    """Abstract base class for VLM API adapters."""

    @abstractmethod
    def infer(self, frames_b64: List[str], prompt: str) -> str:
        """
        Send frames + prompt to the model and return the text response.

        Args:
            frames_b64: List of base64-encoded JPEG strings.
            prompt:     Text prompt accompanying the frames.

        Returns:
            Model response as a plain string.
        """

    @staticmethod
    def _retry(func, max_retries: int = MAX_RETRIES, base_delay: float = RETRY_BASE_DELAY):
        """
        Retry `func` with exponential back-off on transient failures.

        Raises the last exception if all attempts fail.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_retries + 1):
            try:
                return func()
            except (requests.RequestException, RuntimeError) as exc:
                last_exc = exc
                wait = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Attempt %d/%d failed (%s). Retrying in %.1fs …",
                    attempt, max_retries, exc, wait,
                )
                time.sleep(wait)
        raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# OpenAI adapter
# ---------------------------------------------------------------------------

class OpenAIAdapter(VLMAdapter):
    """
    Calls the OpenAI Chat Completions endpoint with vision support.

    Reads:
        OPENAI_API_KEY  – required
        OPENAI_ORG_ID   – optional
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set."
            )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        org = os.environ.get("OPENAI_ORG_ID")
        if org:
            self._headers["OpenAI-Organization"] = org

    def infer(self, frames_b64: List[str], prompt: str) -> str:  # noqa: D102
        """Send frames and prompt to OpenAI and return the response text."""

        image_content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame}",
                    "detail": "low",   # 'low' for speed/cost; change to 'high' if needed
                },
            }
            for frame in frames_b64
        ]
        user_message = {
            "role": "user",
            "content": image_content + [{"type": "text", "text": prompt}],
        }
        payload = {
            "model": self.model,
            "messages": [user_message],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        def _call() -> str:
            resp = requests.post(
                OPENAI_API_URL,
                headers=self._headers,
                json=payload,
                timeout=120,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"OpenAI API error {resp.status_code}: {resp.text[:500]}"
                )
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

        return self._retry(_call)


# ---------------------------------------------------------------------------
# Google Gemini adapter
# ---------------------------------------------------------------------------

class GeminiAdapter(VLMAdapter):
    """
    Calls the Google Gemini Generative Language API.

    Reads:
        GOOGLE_API_KEY  – required
    """

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ):
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY environment variable is not set."
            )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._api_key = api_key

    def infer(self, frames_b64: List[str], prompt: str) -> str:  # noqa: D102
        """Send frames and prompt to Gemini and return the response text."""

        parts = [
            {"inline_data": {"mime_type": "image/jpeg", "data": frame}}
            for frame in frames_b64
        ]
        parts.append({"text": prompt})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
                "temperature": self.temperature,
            },
        }
        url = GEMINI_API_URL.format(model=self.model)

        def _call() -> str:
            resp = requests.post(
                url,
                params={"key": self._api_key},
                json=payload,
                timeout=120,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Gemini API error {resp.status_code}: {resp.text[:500]}"
                )
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise RuntimeError("Gemini returned no candidates.")
            return candidates[0]["content"]["parts"][0]["text"].strip()

        return self._retry(_call)


# ---------------------------------------------------------------------------
# Stub for local / HuggingFace models
# ---------------------------------------------------------------------------

class HuggingFaceAdapter(VLMAdapter):
    """
    Stub adapter for locally-deployed HuggingFace models via a REST endpoint.

    Reads:
        HF_ENDPOINT_URL  – base URL of the inference server (e.g. http://localhost:8000)
        HF_API_TOKEN     – optional bearer token
    """

    def __init__(self, model: str = "llama-3.2-11b-vision-instruct"):
        endpoint = os.environ.get("HF_ENDPOINT_URL")
        if not endpoint:
            raise EnvironmentError("HF_ENDPOINT_URL environment variable is not set.")
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        token = os.environ.get("HF_API_TOKEN", "")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}

    def infer(self, frames_b64: List[str], prompt: str) -> str:  # noqa: D102
        """Forward to a local HuggingFace-compatible endpoint."""

        payload = {
            "model": self.model,
            "images": frames_b64,
            "prompt": prompt,
        }

        def _call() -> str:
            resp = requests.post(
                f"{self.endpoint}/infer",
                headers=self._headers,
                json=payload,
                timeout=180,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"HF endpoint error {resp.status_code}: {resp.text[:500]}"
                )
            return resp.json().get("response", "").strip()

        return self._retry(_call)


# ---------------------------------------------------------------------------
# Factory / unified interface
# ---------------------------------------------------------------------------

_ADAPTER_REGISTRY = {
    "gpt-4o": OpenAIAdapter,
    "gpt-4o-mini": OpenAIAdapter,
    "gemini-2.0-flash": GeminiAdapter,
    "gemini-1.5-pro": GeminiAdapter,
    "llama-3.2-vision": HuggingFaceAdapter,
}


def run_inference(
    frames: List[str],
    prompt: str,
    model_name: str,
    **adapter_kwargs,
) -> str:
    """
    Unified entry point for model inference.

    Args:
        frames:       List of base64-encoded JPEG frame strings.
        prompt:       Text prompt to send with the frames.
        model_name:   Model identifier (see _ADAPTER_REGISTRY keys).
        **adapter_kwargs: Extra arguments forwarded to the adapter constructor.

    Returns:
        Model response text.

    Raises:
        ValueError: If model_name is not registered.
        RuntimeError: On persistent API failures after retries.
    """
    model_lower = model_name.lower()
    adapter_cls = _ADAPTER_REGISTRY.get(model_lower)
    if adapter_cls is None:
        available = ", ".join(_ADAPTER_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {available}"
        )

    adapter: VLMAdapter = adapter_cls(model=model_lower, **adapter_kwargs)
    logger.debug("Running inference with %s on %d frames.", model_name, len(frames))
    response = adapter.infer(frames, prompt)
    logger.debug("Response (%d chars): %s…", len(response), response[:120])
    return response

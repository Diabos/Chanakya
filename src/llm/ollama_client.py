"""
CHANAKYA Ollama LLM Client

Interfaces with local Ollama for natural language understanding,
extraction, explanation, and report generation.

The LLM is used for:
- Understanding analyst input
- Extracting ATT&CK techniques
- Explaining forecasts
- Generating incident briefs
- Conversation management

The LLM MUST NOT:
- Generate numerical probabilities (those come from the ML model)
- Invent ATT&CK technique IDs
- Execute shell commands
- Perform offensive actions
"""

import json
import re
import logging
from typing import Any, Dict, Generator, List, Optional

import requests

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Client for the local Ollama LLM service.
    Provides streaming and non-streaming chat completions.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen3:8b",
        timeout: int = 120,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._available: Optional[bool] = None

    def is_available(self) -> bool:
        """Check if Ollama is running and the model is available."""
        try:
            resp = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
            )
            if resp.status_code == 200:
                self._available = True
                return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        self._available = False
        return False

    def check_model_available(self) -> bool:
        """Check if the configured model is pulled."""
        try:
            resp = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5,
            )
            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                # Check if model name matches (with or without tag)
                for m in models:
                    if self.model in m or m.startswith(self.model.split(":")[0]):
                        return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        return False

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Any] = None,
    ) -> str:
        """
        Send a chat completion request (non-streaming).

        Args:
            messages: List of {role, content} message dicts
            temperature: Override default temperature
            max_tokens: Override max tokens
            tools: OpenAI-style function schemas for native tool calling
            response_format: "json" or a JSON schema to constrain output

        Returns:
            The assistant's response text
        """
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature or self.temperature,
                    "num_predict": max_tokens or self.max_tokens,
                },
            }

            # Pass-through fields; older Ollama builds reject unknown keys, so
            # they are only sent when actually requested.
            if tools:
                payload["tools"] = tools
            if response_format is not None:
                payload["format"] = response_format

            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "")

        except requests.ConnectionError:
            logger.error("Ollama is not available")
            raise ConnectionError("LLM service (Ollama) is not available")
        except requests.Timeout:
            logger.error("Ollama request timed out")
            raise TimeoutError("LLM request timed out")
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            raise

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Chat request that returns the full assistant message, including
        `tool_calls` when the model decides to invoke a tool.

        Returns the raw message dict so the caller can distinguish a tool call
        from plain text.
        """
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "tools": tools,
                "options": {
                    "temperature": temperature or self.temperature,
                    "num_predict": max_tokens or self.max_tokens,
                },
            }

            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            return resp.json().get("message", {})
        except requests.ConnectionError:
            logger.error("Ollama is not available")
            raise ConnectionError("LLM service (Ollama) is not available")
        except requests.Timeout:
            logger.error("Ollama request timed out")
            raise TimeoutError("LLM request timed out")
        except Exception as e:
            logger.error(f"LLM tool-calling request failed: {e}")
            raise

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """
        Send a streaming chat completion request.
        Yields text chunks as they arrive.
        """
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": temperature or self.temperature,
                    "num_predict": max_tokens or self.max_tokens,
                },
            }

            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
                stream=True,
            )
            resp.raise_for_status()

            for line in resp.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
                        if data.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue

        except requests.ConnectionError:
            logger.error("Ollama is not available for streaming")
            raise ConnectionError("LLM service (Ollama) is not available")
        except requests.Timeout:
            logger.error("Ollama streaming request timed out")
            raise TimeoutError("LLM streaming request timed out")

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Simple generate API (non-chat)."""
        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature or self.temperature,
                },
            }
            if system:
                payload["system"] = system

            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")

        except Exception as e:
            logger.error(f"LLM generate failed: {e}")
            raise

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        info = {
            "base_url": self.base_url,
            "model": self.model,
            "available": self._available,
        }
        try:
            resp = requests.post(
                f"{self.base_url}/api/show",
                json={"name": self.model},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                info["parameters"] = data.get("details", {}).get("parameter_size", "unknown")
                info["family"] = data.get("details", {}).get("family", "unknown")
                info["quantization"] = data.get("details", {}).get("quantization_level", "unknown")
        except:
            pass
        return info

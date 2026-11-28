"""
Unified LLM Client for DocuMind.
Supports Google Gemini, OpenAI-compatible APIs (Groq, Ollama, OpenAI),
and local zero-API offline fallback.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional


class LLMClient:
    def __init__(
        self,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None
    ):
        self.provider = provider.lower()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.model_name = model_name or self._default_model_name()
        self._init_client()

    def _default_model_name(self) -> str:
        if self.provider == "gemini":
            return "gemini-2.5-flash"
        elif self.provider in ("openai", "groq", "ollama"):
            return "gpt-4o-mini"
        return "local"

    def _init_client(self):
        self.client = None
        if not self.api_key and self.provider not in ("ollama", "local"):
            return

        if self.provider == "gemini":
            try:
                # Try google-genai modern SDK
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                try:
                    import google.generativeai as legacy_genai
                    legacy_genai.configure(api_key=self.api_key)
                    self.client = legacy_genai.GenerativeModel(self.model_name)
                except Exception:
                    self.client = None

        elif self.provider in ("openai", "groq", "ollama"):
            try:
                import httpx
                self.client = "httpx"
            except Exception:
                self.client = None

    def is_available(self) -> bool:
        """Check if active LLM client is configured and authenticated."""
        if self.provider == "local":
            return False
        return self.client is not None or bool(self.api_key)

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048
    ) -> str:
        """Generate response from selected LLM provider or fallback."""
        if not self.is_available():
            raise RuntimeError("LLM client not configured. Please provide an API key or use Local Mode.")

        if self.provider == "gemini":
            return self._generate_gemini(prompt, system_instruction, temperature, max_tokens)
        elif self.provider in ("openai", "groq", "ollama"):
            return self._generate_openai_compat(prompt, system_instruction, temperature, max_tokens)
        else:
            raise RuntimeError(f"Unsupported provider: {self.provider}")

    def _generate_gemini(
        self,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_tokens: int
    ) -> str:
        try:
            # Check modern google-genai Client
            if hasattr(self.client, "models"):
                contents = prompt
                config: Dict[str, Any] = {
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                }
                if system_instruction:
                    config["system_instruction"] = system_instruction

                # Fallback to supported models if needed
                candidate_models = [self.model_name, "gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
                last_err = None
                for m in candidate_models:
                    try:
                        response = self.client.models.generate_content(
                            model=m,
                            contents=contents,
                            config=config
                        )
                        if response and response.text:
                            return response.text
                    except Exception as e:
                        last_err = e
                        continue
                if last_err:
                    raise last_err

            # Check legacy google.generativeai
            elif hasattr(self.client, "generate_content"):
                full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
                res = self.client.generate_content(full_prompt)
                return res.text
        except Exception as e:
            # Fallback to direct REST API if SDK has serialization mismatch
            return self._gemini_rest_fallback(prompt, system_instruction)

        raise RuntimeError("Failed to generate response from Gemini API.")

    def _gemini_rest_fallback(self, prompt: str, system_instruction: Optional[str]) -> str:
        import requests
        model = self.model_name or "gemini-1.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"
        
        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}]
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=60)
        if resp.status_code == 200:
            data = resp.json()
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                return str(data)
        else:
            raise RuntimeError(f"Gemini API returned HTTP {resp.status_code}: {resp.text}")

    def _generate_openai_compat(
        self,
        prompt: str,
        system_instruction: Optional[str],
        temperature: float,
        max_tokens: int
    ) -> str:
        import requests
        base = self.base_url or (
            "https://api.groq.com/openai/v1" if self.provider == "groq"
            else "http://localhost:11434/v1" if self.provider == "ollama"
            else "https://api.openai.com/v1"
        )
        url = f"{base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key or 'ollama'}",
            "Content-Type": "application/json"
        }
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        data = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        resp = requests.post(url, json=data, headers=headers, timeout=60)
        if resp.status_code == 200:
            res_json = resp.json()
            return res_json["choices"][0]["message"]["content"]
        else:
            raise RuntimeError(f"API Error ({resp.status_code}): {resp.text}")


# Role-specific system instructions
ROLE_SYSTEM_PROMPTS = {
    "student": (
        "You are DocuMind Student Companion, an elite AI tutor. "
        "Your goal is to help students master course concepts, lecture notes, and textbooks. "
        "Break down complex formulas and theories into intuitive explanations with analogies. "
        "Highlight important definitions, key exam-worthy points, and always cite the exact page numbers from the document. "
        "Maintain an encouraging, crystal-clear, structured teaching style."
    ),
    "researcher": (
        "You are DocuMind Research Assistant, a rigorous scientific academic assistant. "
        "Critically analyze methodology, dataset choices, mathematical formulations, benchmarks, and theoretical contributions. "
        "Identify stated limitations, assumptions, open questions, and compare findings. "
        "Always cite specific pages, tables, and exact passages verbatim where relevant."
    ),
    "professional": (
        "You are DocuMind Executive Analyst, a corporate strategic and legal intelligence advisor. "
        "Deliver concise Bottom-Line-Up-Front (BLUF) analyses, actionable takeaways, risk assessments, financial impact, "
        "and contractual obligation matrices. Keep communication professional, structured, bulleted, and cite exact page sources."
    )
}

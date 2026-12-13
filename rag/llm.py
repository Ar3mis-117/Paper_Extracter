"""Provider-agnostic LLM layer: Gemini, OpenAI-compatible (OpenAI, Ollama, LM Studio, vLLM, Groq...), Claude."""
import json
import os
import re
import time
from abc import ABC, abstractmethod

TRANSIENT = ("429", "500", "502", "503", "529", "resource_exhausted", "unavailable", "overloaded", "rate limit")


def _extract_json(text: str) -> str:
    """Strip code fences / chatter around a JSON object (local models love adding both)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    return text[a:b + 1] if a != -1 and b > a else text


def _schema_instructions(schema) -> str:
    return ("\n\nRespond with ONLY one JSON object, no prose and no code fences, matching this JSON Schema:\n"
            + json.dumps(schema.model_json_schema()))


class LLM(ABC):
    @abstractmethod
    def _complete(self, system: str, prompt: str, schema=None) -> str:
        """One raw call. If schema is given, return JSON text."""

    def generate(self, system: str, prompt: str, schema=None) -> str:
        """Retries on rate limits; with a schema, validates and re-asks once on malformed JSON."""
        last_err = None
        for validation_try in range(2):
            p = prompt if last_err is None else f"{prompt}\n\nYour previous reply was invalid ({last_err}). Return valid JSON only."
            text = self._with_backoff(lambda: self._complete(system, p, schema))
            if not schema:
                return text
            text = _extract_json(text)
            try:
                schema.model_validate_json(text)
                return text
            except Exception as e:
                last_err = str(e)[:300]
        raise RuntimeError(f"Model did not return valid JSON: {last_err}")

    def generate_web(self, system: str, prompt: str, schema):
        """Like generate(), but the model may search the web. Re-asks once on bad JSON."""
        p = prompt + _schema_instructions(schema)
        for attempt in range(2):
            text = _extract_json(self._with_backoff(lambda: self._search(system, p)))
            try:
                schema.model_validate_json(text)
                return text
            except Exception as e:
                if attempt:
                    raise RuntimeError(f"Model did not return valid JSON: {str(e)[:300]}")

    @staticmethod
    def _with_backoff(fn, tries: int = 5):
        for attempt in range(tries):
            try:
                return fn()
            except Exception as e:
                if attempt == tries - 1 or not any(t in str(e).lower() for t in TRANSIENT):
                    raise
                time.sleep(3 * 2 ** attempt)


class GeminiLLM(LLM):
    def __init__(self, model, api_key=None, **_):
        from google import genai
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("No Gemini API key (GEMINI_API_KEY).")
        self.client, self.model = genai.Client(api_key=key), model

    def _complete(self, system, prompt, schema=None):
        from google.genai import types
        extra = {"response_mime_type": "application/json", "response_schema": schema} if schema else {}
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0, **extra)
        resp = self.client.models.generate_content(model=self.model, contents=prompt, config=cfg)
        if not resp.text:
            raise RuntimeError("Gemini returned an empty response.")
        return resp.text

    def _search(self, system, prompt):
        from google.genai import types
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=0,
                                          tools=[types.Tool(google_search=types.GoogleSearch())])
        return self.client.models.generate_content(model=self.model, contents=prompt, config=cfg).text or ""


class OpenAICompatLLM(LLM):
    """OpenAI itself, or anything speaking its API via base_url:
       Ollama      http://localhost:11434/v1
       LM Studio   http://localhost:1234/v1
       vLLM        http://localhost:8000/v1
       llama.cpp   http://localhost:8080/v1
       Groq / OpenRouter / Together / Gemini's OpenAI endpoint also work."""

    def __init__(self, model, api_key=None, base_url=None, native_schema=True, **_):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY") or "not-needed",
                             base_url=base_url or os.getenv("OPENAI_BASE_URL"))
        self.model, self.native_schema = model, native_schema

    def _complete(self, system, prompt, schema=None):
        kw = {}
        if schema and self.native_schema:
            kw["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "extraction", "schema": schema.model_json_schema(), "strict": False}}
        elif schema:
            system += _schema_instructions(schema)  # prompt-only fallback for weak servers/models
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, **kw,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""

    def _search(self, system, prompt):
        r = self.client.responses.create(model=self.model, instructions=system, input=prompt,
                                         tools=[{"type": "web_search"}])
        return r.output_text


class AnthropicLLM(LLM):
    def __init__(self, model, api_key=None, **_):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.model = model

    def _complete(self, system, prompt, schema=None):
        kw = {}
        if schema:  # forced tool call = guaranteed-shape JSON
            kw["tools"] = [{"name": "extract", "description": "Return the extracted data.",
                            "input_schema": schema.model_json_schema()}]
            kw["tool_choice"] = {"type": "tool", "name": "extract"}
        r = self.client.messages.create(model=self.model, max_tokens=4096, temperature=0,
                                        system=system, messages=[{"role": "user", "content": prompt}], **kw)
        if schema:
            return json.dumps(next(b.input for b in r.content if b.type == "tool_use"))
        return "".join(b.text for b in r.content if b.type == "text")

    def _search(self, system, prompt):
        r = self.client.messages.create(
            model=self.model, max_tokens=4096, system=system, messages=[{"role": "user", "content": prompt}],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}])
        kinds = [b.type for b in r.content]  # the answer follows the last search result
        start = max((i for i, k in enumerate(kinds) if k == "web_search_tool_result"), default=-1) + 1
        return "".join(b.text for b in r.content[start:] if b.type == "text")


PROVIDERS = {"gemini": GeminiLLM, "openai": OpenAICompatLLM, "anthropic": AnthropicLLM}


def make_llm(provider: str, model: str, api_key=None, base_url=None, native_schema=True) -> LLM:
    try:
        cls = PROVIDERS[provider.lower()]
    except KeyError:
        raise ValueError(f"Unknown provider '{provider}'. Choose from {list(PROVIDERS)}.")
    return cls(model=model, api_key=api_key, base_url=base_url, native_schema=native_schema)
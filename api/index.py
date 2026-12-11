"""Hosted LLM proxy for the Paper Extractor (FastAPI on Vercel).

GET  /api/llm  -> {"models": [...]}            (allowlisted models for the UI)
POST /api/llm  -> {"text": "..."}              (body: model, system, prompt)

The API key lives only in environment variables. Nothing is logged or stored.
"""
import os
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import APIRouter
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, Field

PROVIDER = os.getenv("HOSTED_PROVIDER", "gemini").lower()
API_KEY = os.getenv("HOSTED_API_KEY") or os.getenv("GEMINI_API_KEY", "")
MODELS = [m.strip() for m in os.getenv("HOSTED_MODELS", "gemini-2.5-flash").split(",") if m.strip()]
IP_LIMIT = int(os.getenv("RATE_LIMIT_PER_HOUR", "30"))
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "500"))
MAX_PROMPT = int(os.getenv("MAX_PROMPT_CHARS", "60000"))
MAX_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "4096"))
ALLOWED_ORIGIN = os.getenv("ALLOWED_ORIGIN", "").rstrip("/")
REDIS_URL = os.getenv("UPSTASH_REDIS_REST_URL", "").rstrip("/")
REDIS_TOKEN = os.getenv("UPSTASH_REDIS_REST_TOKEN", "")

# Same-origin on Vercel (site and API share a domain), so no CORS middleware.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def err(status: int, message: str, retry: bool = True) -> JSONResponse:
    headers = {} if retry else {"x-no-retry": "1"}
    return JSONResponse({"error": {"message": message}}, status_code=status, headers=headers)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, __: RequestValidationError):
    return err(400, "Invalid request (is the excerpt text too long?).", retry=False)


class Body(BaseModel):
    model: str = Field(max_length=100)
    system: str = Field(default="", max_length=4000)
    prompt: str = Field(max_length=MAX_PROMPT)


# ----------------------------------------------------------- rate limiting
_mem: dict[str, int] = {}  # per-instance fallback when Redis is not configured


async def hit(key: str, ttl: int) -> int:
    """Increment a counter and return its new value."""
    if REDIS_URL and REDIS_TOKEN:
        try:
            async with httpx.AsyncClient(timeout=3) as c:
                r = await c.post(
                    f"{REDIS_URL}/pipeline",
                    headers={"Authorization": f"Bearer {REDIS_TOKEN}"},
                    json=[["INCR", key], ["EXPIRE", key, ttl]],
                )
            return int(r.json()[0]["result"])
        except Exception:
            pass  # fall back to the in-memory counter
    if len(_mem) > 5000:
        _mem.clear()
    _mem[key] = _mem.get(key, 0) + 1
    return _mem[key]


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown"))


# ----------------------------------------------------------- providers
async def call_llm(model: str, system: str, prompt: str) -> str:
    async with httpx.AsyncClient(timeout=55) as c:
        if PROVIDER == "gemini":
            r = await c.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": API_KEY},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "maxOutputTokens": MAX_TOKENS,
                    },
                },
            )
            r.raise_for_status()
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts)

        if PROVIDER == "anthropic":
            r = await c.post(
                "https://api.anthropic.com/v1/messages",
                headers={"x-api-key": API_KEY, "anthropic-version": "2023-06-01"},
                json={
                    "model": model,
                    "max_tokens": MAX_TOKENS,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"])

        if PROVIDER == "openai":
            r = await c.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {API_KEY}"},
                json={
                    "model": model,
                    "max_tokens": MAX_TOKENS,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]

    raise RuntimeError("Unsupported HOSTED_PROVIDER")

router = APIRouter()
# ----------------------------------------------------------- routes
@router.get("/health")
def health():
    return {"status": "healthy"}


@router.get("/llm")
def list_models():
    return {"models": MODELS if API_KEY else []}


@router.post("/llm")
async def llm(body: Body, request: Request):
    origin = request.headers.get("origin", "").rstrip("/")
    if ALLOWED_ORIGIN and origin and origin != ALLOWED_ORIGIN:
        return err(403, "Origin not allowed.", retry=False)

    if not API_KEY:
        return err(503, "The hosted option is not configured. Use your own API key.", retry=False)
    if body.model not in MODELS:
        return err(400, "Model not available on the hosted option.", retry=False)

    hour, day = int(time.time() // 3600), int(time.time() // 86400)
    if await hit(f"pe:ip:{client_ip(request)}:{hour}", 3600) > IP_LIMIT:
        return err(429, "Hourly limit reached for the hosted option. Try later or use your own API key.", retry=False)
    if await hit(f"pe:all:{day}", 86400) > DAILY_LIMIT:
        return err(429, "The hosted demo has reached its daily limit. Use your own API key.", retry=False)

    try:
        text = await call_llm(body.model, body.system, body.prompt)
    except httpx.HTTPStatusError as exc:
        print(f"upstream status {exc.response.status_code}")  # status only; never log bodies or keys
        if exc.response.status_code == 429:
            return err(429, "The model provider is busy. Please retry shortly.")
        return err(502, "The model provider returned an error.", retry=False)
    except httpx.TimeoutException:
        return err(504, "The model took too long to respond. Try fewer fields or a shorter paper.", retry=False)
    except Exception:
        return err(500, "Unexpected server error.", retry=False)

    return {"text": text}

# Serve the same routes whatever path prefix the platform passes in
for prefix in ("/api", "", "/api/index"):
    app.include_router(router, prefix=prefix)

# Fallback if only the function path arrives (GET = model list, POST = extraction)
app.add_api_route("/api/index", list_models, methods=["GET"])
app.add_api_route("/api/index", llm, methods=["POST"])


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"detail": exc.detail, "path": request.url.path}, status_code=exc.status_code)
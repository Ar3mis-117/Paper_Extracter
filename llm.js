const PROVIDER = (process.env.LLM_PROVIDER || "anthropic").toLowerCase(); // anthropic | openai | gemini
const API_KEY = process.env.LLM_API_KEY;
const BASE_URL = (process.env.LLM_BASE_URL || "").replace(/\/$/, ""); // optional: any OpenAI-compatible server
const MODELS = (process.env.LLM_MODELS || "").split(",").map((s) => s.trim()).filter(Boolean);
const JSON_MODE = process.env.LLM_JSON_MODE === "true"; // for openai / compatible servers
const MAX_PROMPT_CHARS = 60000;

const adapters = {
  async anthropic({ model, system, prompt }) {
    const r = await fetch((BASE_URL || "https://api.anthropic.com") + "/v1/messages", {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": API_KEY, "anthropic-version": "2023-06-01" },
      body: JSON.stringify({ model, max_tokens: 4096, system, messages: [{ role: "user", content: prompt }] }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || r.statusText);
    return d.content.map((c) => c.text || "").join("");
  },

  async openai({ model, system, prompt }) {
    const body = { model, messages: [{ role: "system", content: system }, { role: "user", content: prompt }] };
    if (JSON_MODE) body.response_format = { type: "json_object" };
    const r = await fetch((BASE_URL || "https://api.openai.com/v1") + "/chat/completions", {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${API_KEY}` },
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || r.statusText);
    return d.choices[0].message.content;
  },

  async gemini({ model, system, prompt }) {
    const base = BASE_URL || "https://generativelanguage.googleapis.com/v1beta";
    const r = await fetch(`${base}/models/${encodeURIComponent(model)}:generateContent`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": API_KEY },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: system }] },
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: { responseMimeType: "application/json" },
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error?.message || r.statusText);
    return d.candidates[0].content.parts.map((x) => x.text || "").join("");
  },
};

module.exports = async (req, res) => {
  const allowed = process.env.ALLOWED_ORIGIN;
  if (allowed && req.headers.origin && req.headers.origin !== allowed) {
    return res.status(403).json({ error: { message: "Forbidden origin" } });
  }

  // Lets the page discover what is configured, without exposing the key.
  if (req.method === "GET") return res.status(200).json({ provider: PROVIDER, models: MODELS });
  if (req.method !== "POST") return res.status(405).json({ error: { message: "GET or POST only" } });

  if (!adapters[PROVIDER]) return res.status(500).json({ error: { message: `Unknown LLM_PROVIDER "${PROVIDER}"` } });
  if (!API_KEY) return res.status(500).json({ error: { message: "LLM_API_KEY is not set" } });
  if (!MODELS.length) return res.status(500).json({ error: { message: "LLM_MODELS is not set" } });

  const { model = MODELS[0], system, prompt } = req.body || {};
  if (!MODELS.includes(model)) return res.status(400).json({ error: { message: "Model not allowed" } });
  if (typeof prompt !== "string" || prompt.length > MAX_PROMPT_CHARS)
    return res.status(400).json({ error: { message: "Prompt missing or too long" } });

  try {
    const text = await adapters[PROVIDER]({ model, system: String(system || "").slice(0, 2000), prompt });
    res.status(200).json({ text });
  } catch (e) {
    res.status(502).json({ error: { message: e.message || "Upstream request failed" } });
  }
};

module.exports.config = { maxDuration: 60 };

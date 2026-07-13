# AgentOps backend

FastAPI service wrapping a LangGraph ReAct-style research agent (Gemini + Tavily) with a
token-budget circuit breaker per session.

## How it works

`POST /research` kicks off a background job that runs a graph with four nodes:

1. **plan** — Gemini breaks the question into 2–5 focused sub-queries (structured output).
2. **search** — Tavily runs a web search for the next pending sub-query.
3. **summarize** — Gemini condenses that sub-query's sources into a few cited bullet points.
   (search ⇄ summarize repeats until every sub-query is covered.)
4. **synthesize** — Gemini turns all notes + sources into a structured report (title, summary,
   sections with sources, open questions).

Every Gemini call is metered by `CostCircuitBreaker` (`app/cost_control.py`). Once cumulative
token spend for the session crosses `MAX_TOKENS_PER_SESSION`, the breaker trips: any node still
to run short-circuits into an early, clearly-labeled "degraded" finalization instead of
continuing to spend. `GET /research/{job_id}` always returns a `cost` block with the token
usage / budget / whether the breaker tripped, so the frontend can render it live.

## Local setup

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # then fill in GEMINI_API_KEY and TAVILY_API_KEY
uvicorn app.main:app --reload --port 8000
```

Get keys from:
- Gemini: https://aistudio.google.com/apikey
- Tavily: https://app.tavily.com

Test it:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "Tradeoffs of INT8 quantization vs knowledge distillation for edge inference"}'

# then poll:
curl http://localhost:8000/research/<job_id>
```

## Deploying on Render

`render.yaml` is a ready-to-use Blueprint:

1. Push this repo to GitHub.
2. In Render: **New → Blueprint**, point it at the repo (or **New → Web Service** manually with
   root directory `backend`, build command `pip install -r requirements.txt`, start command
   `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
3. Set the two secret env vars in the Render dashboard: `GEMINI_API_KEY`, `TAVILY_API_KEY`.
4. Once deployed, set `CORS_ORIGINS` to your Vercel frontend's URL (comma-separated if more than
   one) instead of `*`.
5. Copy the Render service URL — the frontend needs it as `VITE_API_URL`.

## Config (env vars)

| Var | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | — | required |
| `TAVILY_API_KEY` | — | required |
| `GEMINI_MODEL` | `gemini-2.0-flash` | model used for planning/summarizing/synthesis |
| `MAX_TOKENS_PER_SESSION` | `60000` | circuit breaker budget per research job (can be overridden per-request via `token_budget`) |
| `MAX_SEARCH_ITERATIONS` | `4` | cap on number of sub-queries the planner can produce |
| `MAX_RESULTS_PER_SEARCH` | `5` | Tavily results per sub-query |
| `CORS_ORIGINS` | `*` | comma-separated allowed origins |

## Notes / next steps if you extend this

- Jobs are stored in-memory (`app/store.py`) — fine for a single Render instance. If you scale to
  multiple instances, swap it for Redis without touching the route code.
- Token accounting uses the LLM response's `usage_metadata` when the provider returns it, and
  falls back to a rough character-based estimate otherwise — check `app/agent.py::_track` if you
  want stricter accounting.
- There's no auth on the endpoints. Add an API-key header check in `main.py` before making this
  public.

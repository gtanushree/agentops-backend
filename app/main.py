from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .agent import run_research
from .config import settings
from .schemas import JobStatus, ResearchRequest
from .store import job_store

app = FastAPI(title="AgentOps — Autonomous Research Agent", version="1.0.0")

origins = ["*"] if settings.cors_origins.strip() == "*" else [
    o.strip() for o in settings.cors_origins.split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _execute_job(job_id: str, query: str, max_iterations: int, token_budget: int) -> None:
    def progress(step: str, data: dict | None = None) -> None:
        job_store.update(job_id, status="running", step=step, progress=data or {})

    try:
        job_store.update(job_id, status="running", step="starting")
        report, cost, degraded = run_research(query, max_iterations, token_budget, progress=progress)
        job_store.update(
            job_id,
            status="degraded_complete" if degraded else "complete",
            step="done",
            report=report,
            cost=cost,
        )
    except Exception as e:  # surface any failure (bad API key, quota, etc.) to the client
        job_store.update(job_id, status="error", step="error", error=str(e))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/research", response_model=JobStatus)
def start_research(req: ResearchRequest, background_tasks: BackgroundTasks) -> JobStatus:
    if not req.query or not req.query.strip():
        raise HTTPException(400, "query must not be empty")

    job_id = job_store.create()
    max_iterations = req.max_iterations or settings.max_search_iterations
    token_budget = req.token_budget or settings.max_tokens_per_session

    background_tasks.add_task(_execute_job, job_id, req.query.strip(), max_iterations, token_budget)
    return job_store.get(job_id)


@app.get("/research/{job_id}", response_model=JobStatus)
def get_research(job_id: str) -> JobStatus:
    job = job_store.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job

import uuid
from typing import Dict, Optional

from .schemas import JobStatus


class JobStore:
    """
    In-memory job store. Fine for a single Render web-service instance.
    If you scale to multiple instances, swap this for Redis (job_id -> JSON)
    without changing the FastAPI route code.
    """

    def __init__(self):
        self._jobs: Dict[str, JobStatus] = {}

    def create(self) -> str:
        job_id = str(uuid.uuid4())
        self._jobs[job_id] = JobStatus(job_id=job_id, status="queued")
        return job_id

    def get(self, job_id: str) -> Optional[JobStatus]:
        return self._jobs.get(job_id)

    def update(self, job_id: str, **kwargs) -> None:
        job = self._jobs[job_id]
        data = job.model_dump()
        data.update(kwargs)
        self._jobs[job_id] = JobStatus(**data)


job_store = JobStore()

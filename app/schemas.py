from typing import List, Optional, Literal

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str
    max_iterations: Optional[int] = None
    token_budget: Optional[int] = None


class Source(BaseModel):
    title: str
    url: str


class ReportSection(BaseModel):
    heading: str
    content: str
    sources: List[Source] = []


class StructuredReport(BaseModel):
    title: str
    summary: str
    sections: List[ReportSection]
    open_questions: List[str] = []


class SubQueries(BaseModel):
    subqueries: List[str] = Field(
        ...,
        description="2-5 focused, non-overlapping web search queries covering distinct "
        "facets of the research question",
    )


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "degraded_complete", "complete", "error"]
    step: Optional[str] = None
    progress: Optional[dict] = None
    error: Optional[str] = None
    report: Optional[StructuredReport] = None
    cost: Optional[dict] = None

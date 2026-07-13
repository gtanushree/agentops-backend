from __future__ import annotations

from typing import Callable, List, Optional, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph

from .config import settings
from .cost_control import BudgetExceededError, CostCircuitBreaker
from .schemas import StructuredReport, SubQueries
from .tools import web_search

ProgressCB = Callable[[str, Optional[dict]], None]


class AgentState(TypedDict):
    query: str
    subqueries: List[str]
    pending: List[str]
    completed: List[str]
    findings: List[dict]  # {"subquery": str, "results": [{"title","url","content","score"}]}
    notes: List[str]  # condensed, source-tagged notes
    iteration: int
    max_iterations: int
    degraded: bool
    report: Optional[dict]


def _llm() -> ChatGoogleGenerativeAI:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )


def _track(breaker: CostCircuitBreaker, response, label: str) -> None:
    """Best-effort token accounting. Falls back to a rough character-based
    estimate if the provider doesn't return usage metadata for a call."""
    usage = getattr(response, "usage_metadata", None) or {}
    in_tok = usage.get("input_tokens", 0) if usage else 0
    out_tok = usage.get("output_tokens", 0) if usage else 0
    if in_tok == 0 and out_tok == 0:
        text = getattr(response, "content", "") or ""
        out_tok = max(1, len(str(text)) // 4)
        in_tok = 200  # rough prompt floor when metadata is unavailable
    breaker.record(in_tok, out_tok, label)


def build_graph(breaker: CostCircuitBreaker, progress: ProgressCB = lambda step, data=None: None):
    llm = _llm()
    planner_llm = llm.with_structured_output(SubQueries)
    report_llm = llm.with_structured_output(StructuredReport)

    def plan_node(state: AgentState) -> AgentState:
        progress("planning", {})
        try:
            breaker.check()
            result: SubQueries = planner_llm.invoke(
                "You are a research planning assistant. Break the user's research "
                "question into 2-5 focused, non-overlapping web search queries that "
                "together would let someone answer it thoroughly.\n\n"
                f"Research question: {state['query']}"
            )
            _track(breaker, result, "plan")
            subs = result.subqueries[: state["max_iterations"] + 1] or [state["query"]]
        except BudgetExceededError:
            subs = [state["query"]]
            state = {**state, "degraded": True}
        return {**state, "subqueries": subs, "pending": list(subs), "completed": []}

    def search_node(state: AgentState) -> AgentState:
        pending = list(state["pending"])
        if not pending:
            return state
        subq = pending.pop(0)
        progress("searching", {"subquery": subq})
        try:
            results = web_search(subq, max_results=settings.max_results_per_search)
        except Exception:
            results = []
        findings = state["findings"] + [{"subquery": subq, "results": results}]
        completed = state["completed"] + [subq]
        return {**state, "pending": pending, "findings": findings, "completed": completed}

    def summarize_node(state: AgentState) -> AgentState:
        latest = state["findings"][-1] if state["findings"] else None
        if not latest or not latest["results"]:
            note = f"### {latest['subquery']}\n(No results found for this sub-query.)\n" if latest else ""
            notes = state["notes"] + ([note] if note else [])
            return {**state, "notes": notes, "iteration": state["iteration"] + 1}

        progress("summarizing", {"subquery": latest["subquery"]})
        try:
            breaker.check()
            src_blob = "\n\n".join(
                f"[{i + 1}] {r['title']} ({r['url']})\n{r['content'][:1200]}"
                for i, r in enumerate(latest["results"])
            )
            resp = llm.invoke(
                "Summarize the key facts relevant to the sub-question below, using only "
                "the provided sources. Keep it to 4-6 concise bullet points and reference "
                f"sources inline as [1], [2], etc.\n\nSub-question: {latest['subquery']}\n\n"
                f"Sources:\n{src_blob}"
            )
            _track(breaker, resp, f"summarize:{latest['subquery']}")
            note = f"### {latest['subquery']}\n{resp.content}\n"
            degraded = state["degraded"]
        except BudgetExceededError:
            degraded = True
            note = f"### {latest['subquery']}\n(Skipped summarization — token budget reached.)\n"

        notes = state["notes"] + [note]
        return {**state, "notes": notes, "iteration": state["iteration"] + 1, "degraded": degraded}

    def route_after_summarize(state: AgentState) -> str:
        if breaker.tripped:
            return "synthesize"
        if state["pending"]:
            return "search"
        return "synthesize"

    def synthesize_node(state: AgentState) -> AgentState:
        progress("synthesizing", {})
        combined_notes = "\n".join(state["notes"]) or "No findings were gathered."
        source_lines = []
        for f in state["findings"]:
            for r in f["results"]:
                source_lines.append(f"- {r['title']} ({r['url']})")
        sources_blob = "\n".join(source_lines) or "None"

        try:
            breaker.check()
            report: StructuredReport = report_llm.invoke(
                "Write a structured research report answering the research question "
                "using ONLY the notes and sources below. Include a short overall summary, "
                "2-5 sections each with a heading and the sources it draws on, and list any "
                "open_questions if the notes leave gaps.\n\n"
                f"Research question: {state['query']}\n\nNotes:\n{combined_notes}\n\n"
                f"Available sources:\n{sources_blob}"
            )
            _track(breaker, report, "synthesize")
            report_dict = report.model_dump()
            degraded = state["degraded"]
        except BudgetExceededError:
            degraded = True
            report_dict = {
                "title": state["query"],
                "summary": (
                    "Report generation stopped early: the token budget was exceeded "
                    "before the final synthesis step. Partial notes are included below."
                ),
                "sections": [
                    {"heading": "Partial research notes", "content": combined_notes, "sources": []}
                ],
                "open_questions": [
                    "Full synthesis was not completed because the cost circuit breaker tripped."
                ],
            }

        return {**state, "report": report_dict, "degraded": degraded}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("search", search_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "summarize")
    graph.add_conditional_edges(
        "summarize", route_after_summarize, {"search": "search", "synthesize": "synthesize"}
    )
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_research(
    query: str,
    max_iterations: int,
    token_budget: int,
    progress: ProgressCB = lambda step, data=None: None,
):
    """Run the full plan -> search -> summarize -> synthesize loop for one query.
    Returns (report_dict, cost_snapshot, degraded_bool)."""
    breaker = CostCircuitBreaker(max_tokens=token_budget)
    app = build_graph(breaker, progress=progress)

    init_state: AgentState = {
        "query": query,
        "subqueries": [],
        "pending": [],
        "completed": [],
        "findings": [],
        "notes": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "degraded": False,
        "report": None,
    }
    final_state = app.invoke(init_state, config={"recursion_limit": 50})
    return final_state["report"], breaker.snapshot(), final_state.get("degraded", False)

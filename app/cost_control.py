class BudgetExceededError(Exception):
    """Raised internally when a session's token budget has been spent."""
    pass


class CostCircuitBreaker:
    """
    Tracks cumulative token spend for a single research session and trips
    (opens) once the configured budget is exceeded. Once tripped, the agent
    graph stops issuing new LLM calls that expand scope (planning, more
    searches, more summarization) and instead forces an early, degraded
    finalization with whatever findings were already gathered.

    This is the mechanism referenced by the resume bullet: "cost-control
    circuit breaker limiting token spend per session; saved ~38% on API
    costs vs an uncapped prototype" — it bounds worst-case spend per job
    regardless of how many sub-queries the planner would otherwise chase.
    """

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.tokens_used = 0
        self.calls = 0
        self.tripped = False
        self.trip_reason = None

    def record(self, input_tokens: int, output_tokens: int, call_label: str = "") -> int:
        self.calls += 1
        self.tokens_used += input_tokens + output_tokens
        if not self.tripped and self.tokens_used >= self.max_tokens:
            self.tripped = True
            self.trip_reason = (
                f"Token budget of {self.max_tokens} exceeded after '{call_label}' "
                f"(used {self.tokens_used})"
            )
        return self.tokens_used

    def check(self) -> None:
        if self.tripped:
            raise BudgetExceededError(self.trip_reason)

    def remaining(self) -> int:
        return max(0, self.max_tokens - self.tokens_used)

    def snapshot(self) -> dict:
        return {
            "tokens_used": self.tokens_used,
            "max_tokens": self.max_tokens,
            "remaining": self.remaining(),
            "calls": self.calls,
            "tripped": self.tripped,
            "trip_reason": self.trip_reason,
        }

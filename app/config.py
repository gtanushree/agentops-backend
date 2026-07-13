import os
from dataclasses import dataclass


@dataclass
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    max_tokens_per_session: int = int(os.getenv("MAX_TOKENS_PER_SESSION", "60000"))
    max_search_iterations: int = int(os.getenv("MAX_SEARCH_ITERATIONS", "4"))
    max_results_per_search: int = int(os.getenv("MAX_RESULTS_PER_SEARCH", "5"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")


settings = Settings()

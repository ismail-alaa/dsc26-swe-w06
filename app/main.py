from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, Sequence

from fastapi import FastAPI, Header
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from app.budget import DailyBudget, estimate_cost_usd
from app.providers import LLMProvider, build_prompt
from app.stream import explain_stream


# Given in the starter: if your starter already has this, keep yours.
@dataclass(frozen=True)
class StreamSettings:
    ttft_timeout_s: float = 2.0
    total_timeout_s: float = 20.0
    max_output_tokens: int = 400


class ExplainBody(BaseModel):
    clause_text: str = Field(min_length=1, max_length=8000)
    language: Literal["ar", "en"]


def create_app(
    providers: Sequence[LLMProvider],
    budget: DailyBudget,
    settings: StreamSettings | None = None,
) -> FastAPI:
    settings = settings or StreamSettings()
    app = FastAPI()

    @app.post("/v1/clauses/explain")
    async def explain(
        body: ExplainBody,
        x_tenant_id: Annotated[str, Header(min_length=1, max_length=64)],
    ):
        prompt = build_prompt(body.clause_text, body.language)

        estimates = [
            estimate_cost_usd(p, prompt, settings.max_output_tokens)
            for p in providers
        ]
        if not estimates or budget.remaining(x_tenant_id) < min(estimates):
            return JSONResponse(
                status_code=429,
                media_type="application/problem+json",
                content={
                    "type": "/problems/budget-exhausted",
                    "title": "Daily AI budget exhausted",
                    "status": 429,
                },
            )

        async def events():
            async for ev in explain_stream(
                prompt,
                providers,
                tenant=x_tenant_id,
                budget=budget,
                ttft_timeout_s=settings.ttft_timeout_s,
                total_timeout_s=settings.total_timeout_s,
                max_output_tokens=settings.max_output_tokens,
            ):
                yield ServerSentEvent(event=ev.kind, data=ev.data)

        return EventSourceResponse(events())

    return app

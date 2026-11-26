from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Sequence

from app.budget import DailyBudget, actual_cost_usd, estimate_cost_usd
from app.providers import LLMProvider, ProviderError


@dataclass(frozen=True)
class Event:
    kind: str
    data: dict


async def explain_stream(
    prompt: str,
    providers: Sequence[LLMProvider],
    *,
    tenant: str,
    budget: DailyBudget,
    ttft_timeout_s: float,
    total_timeout_s: float,
    max_output_tokens: int,
) -> AsyncIterator[Event]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_timeout_s
    attempted = False

    for provider in providers:
        remaining = deadline - loop.time()
        if remaining <= 0:
            yield Event("error", {"code": "deadline_exceeded", "partial": False})
            return

        est = estimate_cost_usd(provider, prompt, max_output_tokens)
        if not budget.try_reserve(tenant, est):
            continue
        attempted = True

        n = 0
        it = provider.stream(prompt, max_output_tokens).__aiter__()
        try:
            # ---- first token ----
            try:
                first = await asyncio.wait_for(
                    it.__anext__(), min(ttft_timeout_s, remaining)
                )
            except StopAsyncIteration:
                continue
            except ProviderError:
                continue
            except TimeoutError:
                if remaining <= ttft_timeout_s:
                    yield Event(
                        "error", {"code": "deadline_exceeded", "partial": False}
                    )
                    return
                continue

            n = 1
            yield Event("meta", {"provider": provider.name})
            yield Event("token", {"text": first})

            # ---- rest of the stream (never switch provider) ----
            while True:
                left = deadline - loop.time()
                if left <= 0:
                    yield Event(
                        "error", {"code": "deadline_exceeded", "partial": True}
                    )
                    return
                try:
                    tok = await asyncio.wait_for(it.__anext__(), left)
                except StopAsyncIteration:
                    break
                except ProviderError:
                    yield Event(
                        "error", {"code": "upstream_interrupted", "partial": True}
                    )
                    return
                except TimeoutError:
                    yield Event(
                        "error", {"code": "deadline_exceeded", "partial": True}
                    )
                    return
                n += 1
                yield Event("token", {"text": tok})

            cost = actual_cost_usd(provider, prompt, n)
            yield Event(
                "done",
                {"provider": provider.name, "output_tokens": n, "cost_usd": cost},
            )
            return
        finally:
            aclose = getattr(it, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            actual = actual_cost_usd(provider, prompt, n) if n > 0 else 0.0
            budget.settle(tenant, est, actual)

    if attempted:
        yield Event("error", {"code": "all_providers_failed"})
    else:
        yield Event("error", {"code": "budget_exhausted"})

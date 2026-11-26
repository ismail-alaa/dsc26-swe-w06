from __future__ import annotations

from datetime import date
from typing import Callable


def estimate_cost_usd(provider, prompt: str, max_output_tokens: int) -> float:
    return (
        provider.count_tokens(prompt) * provider.price_in_per_mtok
        + max_output_tokens * provider.price_out_per_mtok
    ) / 1_000_000


def actual_cost_usd(provider, prompt: str, output_tokens: int) -> float:
    return (
        provider.count_tokens(prompt) * provider.price_in_per_mtok
        + output_tokens * provider.price_out_per_mtok
    ) / 1_000_000


class DailyBudget:
    def __init__(self, limit_usd: float, today: Callable[[], date] = date.today):
        self.limit_usd = limit_usd
        self._today = today
        self._spent: dict[tuple[date, str], float] = {}

    def _key(self, tenant: str) -> tuple[date, str]:
        return (self._today(), tenant)

    def remaining(self, tenant: str) -> float:
        return self.limit_usd - self._spent.get(self._key(tenant), 0.0)

    def try_reserve(self, tenant: str, amount: float) -> bool:
        if amount <= self.remaining(tenant):
            k = self._key(tenant)
            self._spent[k] = self._spent.get(k, 0.0) + amount
            return True
        return False

    def settle(self, tenant: str, reserved: float, actual: float) -> None:
        k = self._key(tenant)
        self._spent[k] = max(0.0, self._spent.get(k, 0.0) - reserved + actual)

"""Tests for daily token cap enforcement and cost calculation."""

import pytest

from app.budget import check_daily_budget, estimate_cost_usd, record_token_usage
from app.errors import BudgetExceeded


def test_budget_enforced_and_cost_computed(db_session, fake_redis):
    """Recording tokens updates Redis/DB and hitting cap raises BudgetExceeded."""
    cost = estimate_cost_usd("llama-3.3-70b-versatile", 1000, 500)
    assert cost == 0.0

    record_token_usage(db_session, "budget_u1", "llama-3.3-70b-versatile", 400, 200)
    used = check_daily_budget(db_session, "budget_u1", cap=1000)
    assert used == 600

    record_token_usage(db_session, "budget_u1", "llama-3.3-70b-versatile", 300, 100)
    with pytest.raises(BudgetExceeded):
        check_daily_budget(db_session, "budget_u1", cap=1000)

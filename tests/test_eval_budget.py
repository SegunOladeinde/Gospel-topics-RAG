"""The eval's budget guard refuses a model call before it is made."""
import sys
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_collections as ev


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_a_call_that_could_cross_the_cap_is_never_sent(monkeypatch):
    monkeypatch.setitem(ev.BUDGET, "max_usd", 0.0)
    monkeypatch.setitem(ev.BUDGET, "refused", 0)
    sent = []
    model = ChatOpenAI(model="gpt-4o", api_key="sk-test", base_url="http://127.0.0.1:9", max_retries=0,
                       callbacks=[ev.BudgetGuard("gpt-4o")])
    monkeypatch.setattr(type(model), "_agenerate", lambda *a, **k: sent.append(1))
    with pytest.raises(ev.BudgetExceeded):
        await model.ainvoke([HumanMessage("Is this supported?")])
    assert sent == [] and ev.BUDGET["refused"] == 1 and ev.HELD == {}


def test_room_left_lets_the_call_through(monkeypatch):
    monkeypatch.setitem(ev.BUDGET, "max_usd", 1.0)
    guard = ev.BudgetGuard("gpt-4o-mini")
    guard.on_chat_model_start({}, [[HumanMessage("x" * 3000)]], run_id="r1")
    assert 0 < ev.HELD["r1"] < 0.01
    guard.on_llm_end(None, run_id="r1")
    assert "r1" not in ev.HELD

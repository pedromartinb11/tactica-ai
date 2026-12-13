"""El partido sintético tiene jugadas cuyo resultado conocemos: el motor debe encontrarlas."""
from collections import Counter

import pytest

from tactica.analytics.engine import analyze, summarize
from tactica.config import AnalysisConfig
from tactica.simulate import demo_match


@pytest.fixture(scope="module")
def result():
    base = analyze(demo_match(), AnalysisConfig())
    return base, summarize(base, base["auto_events"], ["Local", "Visitante"])


def count(r, typ, team=None, **kw):
    return sum(1 for e in r["events"] if e["type"] == typ and (team is None or e["team"] == team)
               and all(e.get(k) == v for k, v in kw.items()))


def test_half_time_switch(result):
    base, _ = result
    assert len(base["dir_changes"]) == 2


def test_set_pieces(result):
    _, r = result
    assert count(r, "set_piece", 0, subtype="corner") == 4
    assert count(r, "set_piece", 1, subtype="kick_off") == 4
    assert count(r, "set_piece", 1, subtype="free_kick") == 4
    assert count(r, "foul", 0) == 4          # falta inferida del libre del visitante


def test_losses_and_recoveries(result):
    _, r = result
    assert count(r, "loss", 1, subtype="duelo") == 4
    assert count(r, "loss", 1, subtype="pase") == 8
    assert count(r, "recovery", 0) == 12
    assert r["stats"][1]["losses_by_third"][0] == 4


def test_shots_and_goals(result):
    _, r = result
    assert 18 <= r["stats"][0]["shots"] <= 22
    assert r["stats"][1]["shots"] == 0
    assert r["stats"][0]["possible_goals"] == 4
    assert r["stats"][0]["possession_pct"] > 55


def test_phases(result):
    _, r = result
    c = Counter((s["team"], s["phase"]) for s in r["segments"])
    assert c[(0, "abp_ofensiva")] >= 4
    assert c[(0, "transicion_ofensiva")] >= 8
    assert c[(1, "transicion_defensiva")] >= 8
    assert c[(1, "salida")] >= 4


def test_insights(result):
    _, r = result
    titles = " | ".join(i["title"] for i in r["insights"])
    assert "Visitante pierde balones peligrosos en salida" in titles
    assert "Visitante sufre en transición defensiva" in titles
    assert all(i["clips"] or i["evidence"] for i in r["insights"])


def test_edit_recomputes(result):
    base, r = result
    events = [e for e in base["auto_events"] if e["type"] != "shot"]
    events.append({"type": "goal", "team": 1, "t": 30.0, "x": 10.0, "y": 34.0, "id": "m1", "auto": False})
    r2 = summarize(base, events)
    assert r2["stats"][0]["shots"] == 0 and r2["stats"][1]["goals_manual"] == 1

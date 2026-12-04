import json
from pathlib import Path

import numpy as np
import pytest

from src import goalkeeper_box_release as box
from src import shot_stop_extraction as x
from src import shot_stop_benchmark as b
from tests.test_goalkeeper_release_decision import _match, _truncate, _mutate_after, KICK, START


def shot(i="s", frame=START+KICK, label="SavedShot"):
    return {"id":i, "frame":frame, "shooter":"B3", "team":"TB", "outcome":label,
            "inside_box":"false", "kind":"foot"}


def link(sections, sheet, shots):
    return x.link_match(x.rg.densify(sections), sheet, shots, [], [])


def test_stream_and_policy_identical_without_opponent_history_or_future():
    sections, sheet = _match()
    rows, streams = link(sections, sheet, [shot()])
    r, = rows
    assert r["reason"] == "retained" and r["cutoff"] == KICK+3
    st = streams["firstHalf","TA"]
    assert r["legacy"] == "not_inside_at_origin_and_cutoff"
    expected = x.state_at(st, r["cutoff"])
    for altered in (_truncate(sections, r["cutoff"]), _mutate_after(sections, r["cutoff"])):
        # All other players can be invisible; recognition is unchanged. This
        # separate test calls the online stream, NOT provider association.
        d = x.rg.densify(altered)["firstHalf"]
        j, sign = x.context(d, sheet, "TA")
        d.xy[np.arange(len(d.persons)) != j] = np.nan
        gates, arrays = x.causal_arrays(d,j,sign)
        assert np.flatnonzero(np.logical_and.reduce(list(gates.values())))[0] == r["cutoff"]
        assert x.state_at({"arrays":arrays},r["cutoff"]) == expected


def test_same_inside_box_shot_recovers_no_reachable_opponent():
    sections, sheet = _match()
    d = sections["firstHalf"]
    d["ball_xy"][:,0] -= 27
    for person, team, _, xy in d["players"]:
        if person == "B3":
            xy[:,0] -= 27
        elif team == "TB" and person != "KB":
            xy[:] = (30,25)
    raw = box.box_items(sections,sheet,"M01")
    old = [{**it["episode"].descriptor(), "covered":False} for it in raw]
    row, = x.link_match(x.rg.densify(sections), sheet, [shot()],old,[])[0]
    assert row["reason"] == "retained" and row["legacy"] == "no_reachable_opponent"


def test_quality_and_all_ambiguities_logged():
    s, h = _match()
    rows, st = link(s,h,[shot("a"),shot("b"),shot("c",None),shot("d",2)])
    assert [r["reason"] for r in rows] == ["ambiguous_link","ambiguous_link","missing_calculated_frame","unknown_section"]
    assert st["firstHalf","TA"]["alerts"][KICK+3] == "ambiguous_link"
    s["firstHalf"]["ball_z"][KICK-3:KICK+20] = np.nan
    assert link(s,h,[shot()])[0][0]["reason"] == "no_goalward_strike_impulse"


@pytest.mark.parametrize("role,match", [("fit","M02"),("development","M01"),("fit","M04"),("development","M06"),
                                         ("fit","118577"),("fit","../M03"),("held","M01")])
def test_split_guard_precedes_any_path_resolution(role,match):
    with pytest.raises(ValueError,match="unpermitted"):
        x.paths_for(match,role,None,None,None,None)


def test_fixture_data_to_registered_report(tmp_path):
    roots = {k:tmp_path/k for k in ("cache","events","box","outside")}
    for p in roots.values():
        p.mkdir()
    run = tmp_path/"run"
    s,h = _match()
    for m in x.FIT+x.DEV:
        role = "fit" if m in x.FIT else "development"
        paths = x.paths_for(m,role,**roots)
        x.rg.save_cache(s, paths["tracking"])
        paths["events"].parent.mkdir()
        paths["events"].write_text(f'<Root><Event EventId="a" CalculatedFrame="{START+KICK}"><Penalty>'
                                   '<ShotAtGoal Team="TB" Player="B3"><SavedShot/></ShotAtGoal>'
                                   '</Penalty></Event><Event EventId="b"><ShotAtGoal Team="TB" Player="B3">'
                                   '<BlockedShot/></ShotAtGoal></Event></Root>')
        for key,obj in (("sheet",h),("box",{"rows":[]}),("outside",{"episodes":[]})):
            paths[key].write_text(json.dumps(obj))
    b.register(run,roots)
    with pytest.raises(FileNotFoundError):
        b.stage(run,"development")
    b.stage(run,"fit")
    b.stage(run,"development")
    b.stage(run,"development")
    summary = b.get(run/"all_results_summary.json")
    dev = summary["development"]
    assert dev["attrition"]["n"] == 2 and dev["attrition"]["all"]["reason"] == {"retained":1,"missing_calculated_frame":1}
    diag = dev["diagnostics"]["base"]
    assert diag["n"] == 1 and diag["oracle_adverse"] <= diag["best_simple_adverse"]
    assert diag["ci95"] is None and b.get(run/"M02.json")["rows"][0]["prefix_check"]

"""Live concept studies. The JSON reports are outputs, never golden answers."""
import os
from pathlib import Path

import pytest
import numpy as np

from tools.concept_sweep import ANGLES, FREE_ANGLES, study
from tools.material_equilibrium import GRIDS

pytestmark = pytest.mark.macro


def run(case):
    folder = os.environ.get("DPANEL_CONCEPT_OUT")
    return study(case, Path(folder)/f"{case}.json" if folder else None)


def test_engineering_free_wake():
    results = run("engineering")["results"]
    assert set(results) == {"crm_screen", "crm_design", "canard", "tandem", "swept30", "taper10"}
    for rows in results.values():
        assert [r["alpha"] for r in rows] == list(FREE_ANGLES)
        assert all(np.isfinite([r["aft_CL"], r["fixed"]["aft_CL"], r["CM_y"]]).all() for r in rows)
    assert sum(r["L1"] for rows in results.values() for r in rows) == 48


def test_wake_residuals(record_property):
    results = run("residuals")["results"]
    base = {r["alpha"]: r["trace"] for r in results[0]["rows"]}
    dense = {r["alpha"]: r["trace"] for c in results if c["name"] == "dense" for r in c["rows"]}
    assert list(base) == list(FREE_ANGLES)
    for cfg in results:
        for row in cfg["rows"]:
            trace = row["trace"]
            assert all(s["abs_slip"] <= s["slip"]+1e-12 and
                       s["abs_jump"] <= s["jump"]+1e-12 for s in trace)
            assert ("drift" in row) == row["reference"]
            if cfg["name"] in ("tip", "inner", "stream", "dense_tip", "dense_inner"):
                ref = dense if cfg["name"].startswith("dense") else base
                for k in ("CL", "CD"):
                    assert trace[0][k] == pytest.approx(ref[row["alpha"]][0][k], abs=1e-7)
            if cfg["name"] == "base":
                assert row["reference"]
                assert row["drift"]["both"]["CL"] < .001
                assert row["drift"]["both"]["CD"] < .0001
        record_property(cfg["name"], [r["trace"][-1]["raw"] for r in cfg["rows"]])


def test_high_angle(record_property):
    for cfg in run("high_angle")["results"]:
        rows = cfg["rows"]
        assert [r["alpha"] for r in rows] == list(FREE_ANGLES)
        assert all("checks" in r and "engineering_checks" in r and r["peak_slip"] for r in rows), rows
        assert all(not r["balance_ok"] or (r["slip"] < .01 and r["jump"] < .01) for r in rows)
        assert all(r["ok"] == (r["status"] == "completed" and all(r["engineering_checks"].values())) for r in rows)
        record_property(cfg["name"], [r["alpha"] for r in rows if r["ok"]])


def test_sizing(record_property):
    results = run("sizing")["results"]
    for old, new in zip(results[::2], results[1::2]):
        assert old["name"] == new["name"]
        assert new["quality"]["area_p95_p05"] < old["quality"]["area_p95_p05"]
        assert all(row["ok"] for row in new["rows"]), new["name"]
        if "free" in new:
            for case in (old, new):
                rows = case["free"]["rows"]
                assert all("checks" in r for r in rows), rows
                record_property(str(case["variable"]), [r["alpha"] for r in rows if r["ok"]])


def test_adaptive_free_wake(record_property):
    results = run("adaptive")["results"]
    for config in results:
        rows = {r["alpha"]: r for r in config["rows"]}
        assert set(rows) == ({0, 2} if config["name"] == "span_long" else set(FREE_ANGLES))
        if config["name"] in ("baseline", "local"):
            assert rows[0]["ok"] and rows[2]["ok"], config["name"]
        assert all("checks" in r for r in rows.values()), config["name"]
        record_property(config["name"], [a for a, r in rows.items() if r["ok"]])
    assert results[1]["panels"] > results[0]["panels"]


@pytest.mark.parametrize("case", ["roots", "configurations", "designs", "junctions"])
def test_attached_polar(case, record_property):
    report = run(case)
    for config in report["results"]:
        rows = {row["alpha"]: row for row in config["rows"]}
        name = config.get("name") or f'{config["variant"]}-{config["mode"]}-{config["width"]}'
        name += f'-{config.get("n", config.get("preset", ""))}'
        failed = [a for a, row in rows.items() if not row["ok"]]
        record_property(name, failed)
        print(name, "unresolved:", failed)
        if config.get("preset") == "check":
            assert set(rows) == {-5, 0, 5, 12, 20}
            assert rows[-5]["ok"] and rows[5]["ok"] and rows[-5]["CL"] < rows[5]["CL"]
            continue
        assert set(rows) == set(FREE_ANGLES if case == "junctions" else ANGLES)
        if config.get("mode") == "continuous":
            assert max(r["bridge_variation"] for r in rows.values() if r["ok"]) < 1e-10
        assert max(abs(r["side_force"]) for r in rows.values() if r["ok"]) < 1e-9
        low = [(a, row["CL"]) for a, row in rows.items() if row["ok"] and 2 <= abs(a) <= 5]
        negative = [cl for a, cl in low if a < 0]
        positive = [cl for a, cl in low if a > 0]
        assert len(negative) >= (1 if case == "junctions" else 2) and len(positive) >= 2, name
        assert np.median(negative) < 0 < np.median(positive), name
    if case == "roots":
        changes = report["ranking_changes"]
        print("ranking changes:", changes)
        record_property("ranking_changes", changes)
        # A change of root model is a research question; a reversal on
        # refinement at a loaded screening point is a useful regression.
        comparable = set(range(2, 6)).difference(report["missing"])
        assert comparable and not comparable.intersection(changes["CL"]["mesh"])


@pytest.mark.parametrize("case", ["biplanes", "nodal"])
def test_material_sheet_equilibrium_range(record_property, case):
    results = run(case)["results"]
    for grid in GRIDS:
        rows = {r["alpha"]: r for r in results if (r["span"], r["stream"]) == grid}
        balanced = [a for a, row in rows.items() if row["ok"]]
        print(grid, "balanced:", balanced)
        record_property(str(grid), balanced)
        assert set(rows) == set(FREE_ANGLES)
        assert rows[0]["ok"] and any(a != 0 for a in balanced)
        assert all((rows[a]["final_CL"]-rows[0]["final_CL"])*a > 0 for a in balanced if a)

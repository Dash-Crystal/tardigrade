"""map_identity.decide: callouts first, tight overview fit second, refusal on
real ambiguity -- and NO refusal on maps the evidence cannot tell apart."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import map_identity as MI  # noqa: E402

# (x0, x1, y0, y1) squares, like _calibrations() returns
CAL = {
    "de_alpha": (-2000.0, 2500.0, -1500.0, 3000.0),
    "de_alpha_night": (-2000.0, 2500.0, -1500.0, 3000.0),   # same square
    "de_beta": (-3000.0, 3200.0, -2500.0, 3700.0),          # bigger, contains alpha's
    "de_gamma": (-500.0, 800.0, -400.0, 900.0),
}
PLACES = {
    "de_alpha": frozenset({"A1", "A2", "A3", "Mid", "CTSpawn", "TSpawn"}),
    "de_alpha_night": frozenset({"A1", "A2", "A3", "Mid", "CTSpawn", "TSpawn"}),
    "de_beta": frozenset({"B1", "B2", "B3", "Mid", "CTSpawn", "TSpawn"}),
    "de_gamma": frozenset({"G1", "G2", "G3", "CTSpawn", "TSpawn"}),
}
ALPHA_BBOX = (-1800.0, 2300.0, -1300.0, 2800.0)


def test_callouts_pick_map_inside_overlapping_squares():
    m, why = MI.decide(ALPHA_BBOX, ["A1", "A2", "A3", "Mid", "CTSpawn"], CAL, PLACES)
    assert m == "de_alpha" and "callouts" in why


def test_indistinguishable_variants_are_one_candidate():
    # de_alpha and de_alpha_night share square AND places: not an ambiguity,
    # and the shorter name represents the group.
    m, _ = MI.decide(ALPHA_BBOX, ["A1", "A2", "A3", "CTSpawn", "TSpawn"], CAL, PLACES)
    assert m == "de_alpha"


def test_callouts_matching_no_map_refuse():
    with pytest.raises(SystemExit, match="match no map"):
        MI.decide(ALPHA_BBOX, ["Foyer", "Warehouse", "CTBar", "Street", "Mid", "CTSpawn"],
                  CAL, PLACES)


def test_callout_tie_between_different_maps_refuses():
    places = dict(PLACES, de_gamma=PLACES["de_beta"])     # beta == gamma places, other squares
    with pytest.raises(SystemExit, match="equally"):
        MI.decide(ALPHA_BBOX, ["B1", "B2", "B3", "Mid", "CTSpawn"], CAL, places)


def test_callouts_contradicted_by_positions_refuse():
    far = (5000.0, 9000.0, 5000.0, 9000.0)
    with pytest.raises(SystemExit, match="leave"):
        MI.decide(far, ["G1", "G2", "G3", "CTSpawn", "TSpawn"], CAL, PLACES)


def test_no_callouts_uses_tightest_overview_fill():
    # alpha's square holds the bbox more tightly than beta's
    m, why = MI.decide(ALPHA_BBOX, [], CAL, PLACES)
    assert m == "de_alpha" and "overview fill" in why


def test_no_callouts_near_tie_refuses():
    cal = {"de_p": (0.0, 1000.0, 0.0, 1000.0), "de_q": (-10.0, 1010.0, -10.0, 1010.0)}
    with pytest.raises(SystemExit, match="near-tie"):
        MI.decide((50.0, 950.0, 50.0, 950.0), [], cal, {})


def test_too_few_callouts_fall_back_to_overview():
    m, why = MI.decide(ALPHA_BBOX, ["CTSpawn", "TSpawn"], CAL, PLACES)
    assert m == "de_alpha" and "no callouts" in why

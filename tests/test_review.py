"""多台站关联和人工参考评估的离线测试，不代表模型本地精度。"""
import json

import numpy as np
import pytest
from obspy import UTCDateTime

from epsapp import review


def _record(station, start, events=None, picks=None):
    return {"station": station, "start": UTCDateTime(start),
            "result": {"events": events or [], "picks": picks or []}}


def test_association_uses_absolute_time_and_no_duplicate_station():
    records = [
        _record("YZ.A.00", "2026-01-01T00:00:00", events=[{"peak_t": 20.0, "confidence": .8}]),
        _record("YZ.A.00", "2026-01-01T00:00:00", events=[{"peak_t": 21.0, "confidence": .7}]),
        _record("YZ.B.00", "2026-01-01T00:00:10", events=[{"peak_t": 12.0, "confidence": .9}]),
        _record("YZ.C.00", "2026-01-01T00:00:00", events=[{"peak_t": 100.0, "confidence": .9}]),
    ]
    rows = review.associate_stations(records, window_seconds=5, min_stations=2)
    assert len(rows) == 1
    assert rows[0]["station_count"] == 2
    assert {m["station"] for m in rows[0]["members"]} == {"YZ.A.00", "YZ.B.00"}
    assert rows[0]["time_utc"].startswith("2026-01-01T00:00:2")


def test_phasenet_p_anchor_is_explicit_and_rejected_is_excluded():
    records = [
        _record("A", "2026-01-01T00:00:00", picks=[{"phase": "P", "time": 10.0, "status": "rejected"}]),
        _record("B", "2026-01-01T00:00:00", picks=[{"phase": "P", "time": 10.5}]),
    ]
    assert review.associate_stations(records, min_stations=2) == []
    records[0]["result"]["picks"][0]["status"] = "accepted"
    rows = review.associate_stations(records, min_stations=2)
    assert len(rows) == 1
    assert {m["anchor"] for m in rows[0]["members"]} == {"P pick (no event output)"}


def test_one_to_one_matching_counts_false_and_missed_picks():
    predicted = [
        {"phase": "P", "time": 10.1, "confidence": .9},
        {"phase": "P", "time": 10.2, "confidence": .8},  # 同一参考不能重复算 TP
        {"phase": "S", "time": 21.0, "confidence": .7},
        {"phase": "P", "time": 50.0, "confidence": .6},  # FP
        {"phase": "S", "time": 40.0, "confidence": .9, "status": "rejected"},
    ]
    reference = [{"phase": "P", "time": 10.0}, {"phase": "P", "time": 30.0},
                 {"phase": "S", "time": 20.8}]
    result = review.evaluate_picks(predicted, reference, tolerance_seconds=.5)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 2, 1)
    assert result["precision"] == .5
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["per_phase"]["P"]["tp"] == 1
    assert result["per_phase"]["P"]["fp"] == 2
    assert result["per_phase"]["S"]["mean_s"] == pytest.approx(.2)
    assert len(result["matches"]) == 2


def test_matching_is_globally_optimal_and_threshold_sweep():
    predicted = [{"phase": "P", "time": 0.8, "confidence": .9},
                 {"phase": "P", "time": 1.2, "confidence": .8}]
    reference = [{"phase": "P", "time": 1.0}, {"phase": "P", "time": 1.4}]
    result = review.evaluate_picks(predicted, reference, tolerance_seconds=.5)
    assert result["tp"] == 2 and result["fp"] == 0 and result["fn"] == 0
    rows = review.threshold_sweep(predicted, reference, [.0, .85, .95], tolerance_seconds=.5)
    assert [row["tp"] for row in rows] == [2, 1, 0]
    assert rows[-1]["fn"] == 2
    assert rows[-1]["precision"] is None


def test_review_json_omits_probabilities_and_nonfinite_values(tmp_path):
    result = {"kind": "ml", "model": "EQTransformer",
              "events": [{"on": 1.0, "off": 2.0, "peak_t": 1.5, "fdom": np.nan}],
              "picks": [{"phase": "P", "time": 1.2, "confidence": np.float64(.8)}],
              "probabilities": {"P": [(np.arange(100), np.ones(100))]}}
    path = tmp_path / "review.json"
    review.save_review(path, result)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "probabilities" not in payload["result"]
    assert payload["result"]["events"][0]["fdom"] is None
    assert payload["result"]["picks"][0]["confidence"] == .8

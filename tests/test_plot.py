"""What the plots read: the native API's results and the ones ``COCOeval`` gives."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from hotcoco import semantic  # noqa: E402
from hotcoco.detection import DetectionEval  # noqa: E402
from hotcoco.plot import per_category_ap  # noqa: E402


def _bars(results):
    """The bars drawn, by the name beside each."""
    _, ax = per_category_ap(results)
    return {tick.get_text(): bar.get_width() for tick, bar in zip(ax.get_yticklabels(), ax.patches)}


def test_per_category_ap_draws_a_report():
    """A class nothing was scored for has no AP, so it has no bar."""
    ev = DetectionEval("box", classes=[{"id": i, "name": name} for i, name in enumerate(["cat", "dog", "bird"])])
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 60.0, 60.0]])
    found = {"boxes": boxes, "labels": [0, 1], "scores": [0.9, 0.8]}
    ev.update([{"boxes": boxes, "labels": [0, 0]}, {"boxes": boxes[1:], "labels": [1]}], [found, found])
    report = ev.compute()
    aps = {name: values["AP"] for name, values in report.per_class.items()}
    assert set(aps) == {"cat", "dog"} and aps["cat"] != aps["dog"]
    assert _bars(report) == aps == _bars({"per_class": aps})


def test_per_category_ap_refuses_a_report_without_ap():
    ev = semantic.SemanticEval(["road", "sky"])
    ev.update(np.array([[0, 1]]), np.array([[0, 1]]))
    with pytest.raises(ValueError, match="no AP per class"):
        per_category_ap(ev.compute())

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import nbformat
import numpy as np
import pytest
from matplotlib.figure import Figure
from nbclient import NotebookClient

from mathreview import learn, viz

NOTEBOOKS = sorted((Path(__file__).parent.parent / "notebooks").glob("0*.ipynb"))


def test_softmax_is_a_distribution_and_ignores_shifts():
    p = viz.softmax([2, 1, 0, -1])
    assert np.isclose(p.sum(), 1) and (p > 0).all()
    assert np.allclose(p, viz.softmax([102, 101, 100, 99]))
    assert np.isfinite(viz.softmax([1000, 999])).all()


def test_fit_gradient_matches_a_numerical_slope():
    x, y = viz.fit_data()
    loss = lambda a, b: np.mean((y - (a * x + b)) ** 2)
    h = 1e-6
    ga, gb = viz.fit_gradient(0.7, -0.3)
    assert np.isclose(ga, (loss(0.7 + h, -0.3) - loss(0.7 - h, -0.3)) / (2 * h), atol=1e-4)
    assert np.isclose(gb, (loss(0.7, -0.3 + h) - loss(0.7, -0.3 - h)) / (2 * h), atol=1e-4)


def test_gradient_descent_reaches_the_best_line_and_big_steps_diverge():
    a_best, b_best, _ = viz.best_line()
    path, losses = viz.descend_fit(lr=0.05, steps=400)
    assert np.allclose(path[-1], [a_best, b_best], atol=1e-2)
    assert viz.descend_fit(lr=0.4, steps=30)[1][-1] > losses[0]


def test_low_rank_story_is_true():
    s = np.linalg.svd(viz.structured_matrix(), compute_uv=False)
    assert s[2] > 10 * s[3]


def test_superposition_reads_back_a_single_feature():
    vec = np.array([1.0, 0, 0, 0, 0]) @ viz.FEATURE_DIRS
    readout = viz.FEATURE_DIRS @ vec
    assert np.isclose(readout[0], 1) and readout[1:].max() < 0.5      # 'above 0.5 means on' works
    scrambled = viz.FEATURE_DIRS @ (np.array([1.0, 0, 1, 1, 0]) @ viz.FEATURE_DIRS)
    assert scrambled[0] < 0                                           # but not with three on at once


@pytest.mark.parametrize("name", [n for n in dir(viz) if n.endswith("_chart") and n not in {"surface_chart"}])
def test_every_chart_draws_with_defaults(name):
    assert isinstance(getattr(viz, name)(), Figure)


def test_multiple_choice_marking():
    assert learn.grade_choice(None, 1, 0, "why")[1] is False
    assert learn.grade_choice(1, 1, 0, "why")[1] is True
    message, finished = learn.grade_choice(0, 1, 0, "why", hint="try again")
    assert "try again" in message and not finished
    message, finished = learn.grade_choice(0, 1, 1, "because")
    assert finished and "because" in message and "**B**" in message


def test_number_marking():
    assert learn.grade_number("abc", 5, 0, "why")[1] is False
    assert learn.grade_number("5.1", 5, 0, "why")[1] is True
    assert learn.grade_number("7", 5, 0, "why")[1] is False
    assert learn.grade_number("7", 5, 1, "why")[1] is True


def test_there_are_eight_notebooks_with_a_quiz_and_a_prediction_each():
    assert len(NOTEBOOKS) == 8
    for path in NOTEBOOKS:
        code = "\n".join(c.source for c in nbformat.read(path, as_version=4).cells if c.cell_type == "code")
        assert "quiz(" in code and "predict(" in code, path


@pytest.mark.parametrize("static", ["1", "0"], ids=["static", "widgets"])
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name[:2])
def test_notebooks_run_top_to_bottom(path, static, monkeypatch):
    if static == "0" and path.name[:2] not in {"01", "04", "07"}:
        pytest.skip("widget mode is spot-checked on three notebooks")
    monkeypatch.setenv("MATHREVIEW_STATIC", static)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(path.parent)}}).execute()

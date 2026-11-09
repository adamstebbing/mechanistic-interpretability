import pytest
import torch

from circuits.analysis import (baselines, direct_logit_attribution, head_means, logit_diff, recovery,
                               run_with_only, run_without)
from circuits.data import make_batch
from circuits.model import load_gpt2


@pytest.fixture(scope="module")
def model():
    torch.set_grad_enabled(False)
    return load_gpt2()


def test_prompts_are_aligned(model):
    batch = make_batch(model, n=24, seed=1)
    assert batch.clean.shape == batch.corrupt.shape
    rows = torch.arange(len(batch))
    # the answer name sits at the IO position, the repeated name at S1 and S2
    assert (batch.clean[rows, batch.positions["IO"]] == batch.io).all()
    assert (batch.clean[rows, batch.positions["S1"]] == batch.s).all()
    assert (batch.clean[rows, batch.positions["S2"]] == batch.s).all()
    # in the twin the roles swap, so the repeated name is now the old IO
    assert (batch.corrupt[rows, batch.positions["S2"]] == batch.io).all()


def test_model_prefers_right_name_on_clean_not_corrupt(model):
    batch = make_batch(model, n=24, seed=1)
    assert logit_diff(model(batch.clean), batch.io, batch.s) > 1
    assert logit_diff(model(batch.corrupt), batch.io, batch.s) < -1


def test_attribution_parts_add_up_exactly(model):
    batch = make_batch(model, n=12, seed=1)
    _, cache = model.run_with_cache(batch.clean)
    d = direct_logit_attribution(model, cache, batch)
    parts = d["heads"].sum() + d["mlps"].sum() + d["embed"] + d["bias"]
    assert torch.isclose(parts, d["total"], atol=1e-3)
    assert torch.isclose(d["total"], logit_diff(model(batch.clean), batch.io, batch.s), atol=1e-3)


def test_recovery_endpoints():
    assert recovery(3.0, 3.0, -3.0) == 1
    assert recovery(-3.0, 3.0, -3.0) == 0


def test_keeping_everything_changes_nothing(model):
    batch = make_batch(model, n=8, seed=1)
    means = head_means(model, batch)
    every = {(l, h) for l in range(12) for h in range(12)}
    assert torch.allclose(run_with_only(model, batch.clean, every, means), model(batch.clean), atol=1e-3)
    assert torch.allclose(run_without(model, batch.clean, [], means), model(batch.clean), atol=1e-3)

import pytest
import torch

from induction.analysis import (ablate_each_head, diagonal_win_rate, induction_scores,
                                door_ablation, previous_token_scores, split_loss)
from induction.data import RepeatedPhrases, prediction_masks
from induction.model import AttentionOnlyTransformer, Config, load_model, save_model


@pytest.fixture
def batch():
    return RepeatedPhrases().sample(8, torch.Generator().manual_seed(0))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return AttentionOnlyTransformer(Config()).eval()


def test_sequences_really_repeat(batch):
    tokens, periods = batch
    for row, p in zip(tokens, periods):
        assert torch.equal(row[p:], row[:-p])


def test_bigram_rows_are_probabilities():
    probs = RepeatedPhrases().bigram_probs
    assert torch.allclose(probs.sum(-1), torch.ones(len(probs)))


def test_masks_split_at_the_right_place():
    tokens = torch.zeros(1, 10, dtype=torch.long)
    first, repeat = prediction_masks(tokens, torch.tensor([4]))
    assert first[0].nonzero().flatten().tolist() == [0, 1, 2]
    assert repeat[0].nonzero().flatten().tolist() == [4, 5, 6, 7, 8]


def test_model_cannot_see_the_future(model, batch):
    tokens, _ = batch
    changed = tokens.clone()
    changed[:, 40:] = 0
    assert torch.allclose(model(tokens)[:, :40], model(changed)[:, :40], atol=1e-5)


def test_attention_rows_sum_to_one(model, batch):
    cache = {}
    model(batch[0], cache=cache)
    rows = cache["pattern1"].sum(-1)
    assert torch.allclose(rows, torch.ones_like(rows), atol=1e-5)


def test_residual_stream_is_a_sum(model, batch):
    cache = {}
    model(batch[0], cache=cache)
    total = cache["embed"] + cache["head_out0"].sum(2) + cache["head_out1"].sum(2)
    assert torch.allclose(total, cache["resid_final"], atol=1e-4)


def test_scores_are_one_for_perfect_heads():
    T, periods = 12, torch.tensor([4, 5])
    prev = torch.zeros(2, 1, T, T)
    ind = torch.zeros(2, 1, T, T)
    for b in range(2):
        for t in range(T):
            prev[b, 0, t, max(t - 1, 0)] = 1
            ind[b, 0, t, max(t - int(periods[b]) + 1, 0)] = 1
    assert previous_token_scores(prev).item() == pytest.approx(1)
    assert induction_scores(ind, periods).item() == pytest.approx(1)
    assert induction_scores(prev, periods).item() == pytest.approx(0)


def test_induction_score_counts_every_earlier_copy():
    # Period 3: from t=7 (token also at 4 and 1) the targets are 5 and 2.
    pattern = torch.zeros(1, 1, 8, 8)
    pattern[0, 0, 7, 5] = pattern[0, 0, 7, 2] = 0.5
    valid_positions = 5  # t = 3..7
    assert induction_scores(pattern, torch.tensor([3])).item() == pytest.approx(1 / valid_positions)


def test_ablation_only_changes_the_chosen_head(model, batch):
    tokens, _ = batch
    clean, broken = {}, {}
    model(tokens, cache=clean)
    model(tokens, ablate={(1, 2): 0.0}, cache=broken)
    assert torch.equal(clean["head_out0"], broken["head_out0"])
    assert broken["head_out1"][:, :, 2].abs().sum() == 0
    assert torch.equal(clean["head_out1"][:, :, 1], broken["head_out1"][:, :, 1])


def test_door_ablation_is_a_no_op_for_a_silent_head(model, batch):
    tokens, periods = batch
    with torch.no_grad():
        model.layers[0].W_O[0] = 0
        base = split_loss(model(tokens), tokens, periods)
    for door in ("query", "key", "value"):
        assert door_ablation(model, tokens, periods, 0, (door,))[:2] == pytest.approx(base, abs=1e-4)


def test_ablate_each_head_shapes(model, batch):
    first, repeat = ablate_each_head(model, *batch)
    assert first.shape == repeat.shape == (2, 4)


def test_diagonal_win_rate():
    assert diagonal_win_rate(torch.eye(5)) == 1
    assert diagonal_win_rate(torch.eye(5).roll(1, 0)) == 0


def test_save_and_load_round_trip(model, batch, tmp_path):
    save_model(model, tmp_path / "m.pt")
    assert torch.equal(model(batch[0]), load_model(tmp_path / "m.pt")(batch[0]))

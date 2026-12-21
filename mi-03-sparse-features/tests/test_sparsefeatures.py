import torch

from sparsefeatures.sae import SparseAutoencoder, evaluate, sae_loss, train_sae
from sparsefeatures.toy import Hidden, ToyModel, count_stored, interference, recovery, sample_features, train_toy


def test_sample_features_density():
    x = sample_features(20000, 5, 0.1, torch.Generator().manual_seed(0))
    assert abs((x > 0).float().mean().item() - 0.1) < 0.01
    assert x.min() >= 0 and x.max() <= 1


def test_toy_model_shapes():
    model = ToyModel(5, 2)
    x = sample_features(7, 5, 0.5)
    assert model(x).shape == (7, 5)
    assert model.hidden(x).shape == (7, 2)


def test_rare_features_are_stored_more_than_dense_ones():
    assert count_stored(train_toy(5, 2, density=0.05, steps=1500)) > count_stored(train_toy(5, 2, density=1.0, steps=1500))


def test_interference_has_zero_diagonal():
    assert torch.diag(interference(ToyModel(5, 2))).abs().max() == 0


def test_sae_decoder_rows_stay_unit_length():
    sae = SparseAutoencoder(10, 30)
    train_sae(sae, [torch.randn(64, 10) for _ in range(5)], l1=0.1)
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(30), atol=1e-5)


def test_sae_input_scale_is_undone_on_output():
    sae = SparseAutoencoder(4, 8)
    sae.input_scale.fill_(3.0)
    x = torch.randn(5, 4)
    f = sae.encode(x)
    assert torch.allclose(sae.decode(f), (f @ sae.W_dec + sae.b_dec) / 3.0)


def test_sae_loss_is_mse_when_l1_is_zero():
    sae = SparseAutoencoder(6, 12)
    x = torch.randn(9, 6)
    loss, mse, _ = sae_loss(sae, x, 0.0)
    assert torch.allclose(loss, mse)


def test_sae_learns_to_rebuild_sparse_data():
    world = Hidden(8, 6, 0.1)
    g = torch.Generator().manual_seed(0)
    sae = SparseAutoencoder(6, 16)
    train_sae(sae, [world.sample(512, g)[0] for _ in range(1500)], l1=0.1, lr=2e-3)
    assert evaluate(sae, world.sample(2048, g)[0])["explained_variance"] > 0.8


def test_recovery_is_one_for_identical_directions():
    d = Hidden(5, 4).directions
    assert torch.allclose(recovery(d, d), torch.ones(5), atol=1e-5)


def test_ioi_batch_has_equal_length_prompts_and_distinct_names():
    from transformers import AutoTokenizer
    from sparsefeatures import ioi
    tok = AutoTokenizer.from_pretrained("gpt2")
    tokens, io, s = ioi.make_batch(tok, 16)
    assert tokens.shape == (16, 15)
    assert (io != s).all()
    assert (tokens[:, 0] == tok.eos_token_id).all()


def test_logit_diff_reads_the_last_position():
    from sparsefeatures import ioi
    logits = torch.zeros(1, 3, 5)
    logits[0, -1, 2], logits[0, -1, 4] = 3.0, 1.0
    assert ioi.logit_diff(logits, torch.tensor([2]), torch.tensor([4])).item() == 2.0

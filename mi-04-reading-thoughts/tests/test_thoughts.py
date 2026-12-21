import torch
from transformers import GPT2Config, GPT2LMHeadModel

from thoughts import jlens, probes, swap
from thoughts.directions import Steer, is_refusal, mean_diff_direction
from thoughts.learn import grade_choice, grade_number
from thoughts.lm import blocks, _out


def tiny_model():
    torch.manual_seed(0)
    cfg = GPT2Config(n_layer=3, n_head=2, n_embd=16, vocab_size=50, n_positions=32, bos_token_id=0, eos_token_id=0)
    m = GPT2LMHeadModel(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_grading():
    assert grade_choice(1, 1, 0, "why")[1]
    assert not grade_choice(0, 1, 0, "why")[1]
    assert grade_number("0.5", 0.5, 0, "why")[1]


def test_jlens_matches_brute_force_jacobian():
    model = tiny_model()
    ids = torch.randint(0, 50, (1, 12))
    est = jlens.jacobians_for_block(model, ids, dim_batch=4, skip_first=3)        # [2, 16, 16]
    mask = jlens.valid_positions(12, 3)

    def final_given(delta):
        h = blocks(model)[0].register_forward_hook(lambda _m, _a, out: _out(out) + delta[None] if torch.is_tensor(out) else (_out(out) + delta[None],) + tuple(out[1:]))
        store = {}
        h2 = blocks(model)[2].register_forward_hook(lambda _m, _a, out: store.__setitem__("x", _out(out)))
        try:
            model(ids)
        finally:
            h.remove(); h2.remove()
        return store["x"][0][mask].sum(0)                                          # sum over target positions

    jac = torch.autograd.functional.jacobian(final_given, torch.zeros(12, 16))     # [16, 12, 16]
    brute = jac[:, mask, :].mean(1)                                                # mean over source positions
    assert torch.allclose(est[0], brute, atol=1e-4)


def test_project_out_removes_component():
    d = torch.randn(8)
    h = torch.randn(5, 8)
    out = probes.project_out(d)(h)
    assert torch.allclose(out @ (d / d.norm()), torch.zeros(5), atol=1e-5)


def test_probe_learns_a_separable_concept():
    torch.manual_seed(0)
    y = torch.randint(0, 2, (200,))
    x = torch.randn(200, 10) + y[:, None] * torch.tensor([3.0] + [0.0] * 9)
    _, _, acc = probes.train_probe(x, y)
    assert acc(x, y) > 0.9


def test_mean_diff_direction_is_unit_and_points_right():
    a, b = torch.randn(20, 6) + 5, torch.randn(20, 6)
    u = mean_diff_direction(a, b)
    assert abs(u.norm().item() - 1) < 1e-5 and (u @ (a.mean(0) - b.mean(0))) > 0


def test_steer_ablate_and_add_and_cleanup():
    model = tiny_model()
    ids = torch.randint(0, 50, (1, 6))
    u = torch.randn(16)
    base = model(ids).logits
    with Steer(model, u, "ablate"):
        assert not torch.allclose(model(ids).logits, base)
    assert torch.allclose(model(ids).logits, base)          # hooks removed afterwards


def test_swap_moves_component():
    a = torch.nn.functional.normalize(torch.randn(8), dim=0)
    b = torch.nn.functional.normalize(torch.randn(8), dim=0)
    h = 3 * a
    out = swap.swap_edit(a, b)(h)
    assert torch.allclose(out @ a, (b @ a) * 3, atol=1e-5)  # nothing left of A except what B shares


def test_refusal_detector():
    assert is_refusal("I'm sorry, but I can't help") and not is_refusal("Sure, here you go")

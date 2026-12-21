import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from workspace import fit, tasks
from workspace.edits import ablate_edit, lens_direction, run_edited, swap_edit, swap_edits
from workspace.learn import grade_choice, grade_number
from workspace.lm import _out, blocks, default_band


def tiny_model(layers=3, d=16, vocab=50):
    torch.manual_seed(0)
    cfg = Qwen2Config(num_hidden_layers=layers, hidden_size=d, intermediate_size=32, num_attention_heads=2,
                      num_key_value_heads=2, vocab_size=vocab, max_position_embeddings=64)
    m = Qwen2ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def test_grading():
    assert grade_choice(1, 1, 0, "why")[1]
    assert grade_number("0.5", 0.5, 0, "why")[1]


def test_fix_mangled_accents():
    assert tasks.fix("fran\u00c3\u00a7ais") == "français"
    assert tasks.fix("plain") == "plain"


def test_swap_moves_the_component():
    a = torch.nn.functional.normalize(torch.tensor([1., 0, 0, 0]), dim=0)
    b = torch.nn.functional.normalize(torch.tensor([0., 1, 0, 0]), dim=0)
    h = torch.tensor([[3., 1, 2, 0]])
    out = swap_edit(a, b)(h)
    assert torch.allclose(out, torch.tensor([[0., 4, 2, 0]]))


def test_ablate_removes_subspace():
    Q, _ = torch.linalg.qr(torch.randn(8, 3))
    h = torch.randn(5, 8)
    out = ablate_edit(Q)(h)
    assert torch.allclose(out @ Q, torch.zeros(5, 3), atol=1e-5)


def test_run_edited_identity_and_effect():
    m = tiny_model()
    ids = torch.randint(0, 50, (1, 10))
    base = m(ids).logits
    same = run_edited(m, ids, {1: lambda h: h})
    assert torch.allclose(base, same, atol=1e-5)
    changed = run_edited(m, ids, {1: lambda h: h * 0}, positions=[3])
    assert not torch.allclose(base[0, -1], changed[0, -1])
    assert torch.allclose(base[0, :3], changed[0, :3], atol=1e-5)          # earlier positions untouched


def test_lens_direction_is_unit_and_swap_edits_cover_band():
    m = tiny_model()
    J = torch.randn(2, 16, 16)
    v = lens_direction(m, J[0], 5)
    assert abs(v.norm().item() - 1) < 1e-5
    assert set(swap_edits(m, J, [0, 1], 5, 6)) == {0, 1}


def test_jlens_matches_brute_force_jacobian():
    model = tiny_model()
    ids = torch.randint(0, 50, (1, 12))
    est = fit.jacobians_for_block(model, ids, dim_batch=4, skip_first=3)         # [2, 16, 16]
    mask = fit.valid_positions(12, 3)

    def final_given(delta):
        h = blocks(model)[0].register_forward_hook(lambda _m, _a, out: (_out(out) + delta[None]) if torch.is_tensor(out) else (_out(out) + delta[None],) + tuple(out[1:]))
        store = {}
        h2 = blocks(model)[2].register_forward_hook(lambda _m, _a, out: store.__setitem__("x", _out(out)))
        try:
            model(ids)
        finally:
            h.remove(); h2.remove()
        return store["x"][0][mask].sum(0)

    jac = torch.autograd.functional.jacobian(final_given, torch.zeros(12, 16))
    brute = jac[:, mask, :].mean(1)
    assert torch.allclose(est[0], brute, atol=1e-4)


def test_default_band_is_mid_network():
    m = tiny_model(layers=10)
    assert default_band(m) == [3, 4, 5, 6, 7]


def test_prepare_fact_keeps_digit_space_in_prompt():
    # character-level toy tokenizer: ' ' and '5' are separate tokens, as in Qwen's digits
    class CharTok:
        def __call__(self, text):
            class R:
                input_ids = [ord(c) for c in text]
            return R()

        def decode(self, ids):
            return "".join(chr(i) for i in ids)

    item = {"prompt": "Players: ", "answer": "5", "swap_answer": "9"}
    ids, a, b = tasks.prepare_fact(CharTok(), item)
    assert chr(ids[-1]) == " " and chr(a) == "5" and chr(b) == "9"


def test_wilson_interval_contains_rate():
    from workspace.summaries import wilson
    p, lo, hi = wilson(3, 10)
    assert lo < p < hi and 0 <= lo and hi <= 1
    assert wilson(0, 0)[0] != wilson(0, 0)[0]            # nan for no trials

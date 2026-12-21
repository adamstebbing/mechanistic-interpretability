"""The five tests of project 5. Each function takes a loaded model, tokenizer, lens stack J and band, and returns plain numbers.

All swaps follow the paper's recipe: at every layer of the band, and at every prompt position, move the
component along concept A's lens direction onto concept B's.
"""

import math
import random

import torch

from . import tasks
from .edits import ablate_edit, lens_direction, random_directions, run_edited, swap_edits
from .lens import read
from .lm import chat, device, encode, rank_of, residuals, unembed, word_token, n_layers


def ids_of(tok, text):
    return encode(tok, text)


@torch.no_grad()
def next_logits(model, ids, edits=None):
    """Next-token logits (float32) after the prompt, with optional edits."""
    out = run_edited(model, ids, edits) if edits else model(ids).logits
    return out[0, -1].float()


# ---------------------------------------------------------------- 1. check the lens itself

@torch.no_grad()
def all_layer_ranks(model, J, ids, position, token_ids):
    """Lens rank of each token id at every layer (< n_layers - 1) at one position. -> [n_layers - 1, n_tokens]."""
    r, _ = residuals(model, ids)
    h = r[:-1, 0, position].float()                                        # [L-1, d]
    h = torch.einsum("lij,lj->li", J, h)
    logits = unembed(model, h.to(model.dtype)).float()                    # [L-1, V]
    t = logits[:, token_ids]
    return (logits[:, None, :] > t[:, :, None]).sum(-1) + 1               # [L-1, n_tokens]


def surface_ids(tok, word):
    """Token ids that spell the word: ' word', 'word', ' Word', 'Word', when each is a single token."""
    ids = set()
    for w in {word, word.capitalize(), word.lower()}:
        for space in (True, False):
            i, single = word_token(tok, w, space)
            if single:
                ids.add(i)
    return sorted(ids)


def lens_eval(model, tok, J, items, max_items=None):
    """pass@k of the lens on prompts whose answer needs a hidden concept.

    For each item the readout is at the last prompt token; the concept's rank is the best over layers and
    surface forms. Returns {"pass": {k: rate}, "by_layer": [fraction with rank <= 10 at each layer], "n": n}.
    """
    ranks, per_layer = [], []
    for it in items[:max_items]:
        ids = ids_of(tok, it["prompt"].rstrip())
        concept_ids = []
        for w in it["intermediates"]:
            concept_ids.append(surface_ids(tok, w))
        if not concept_ids or any(not c for c in concept_ids):
            continue
        flat = [i for c in concept_ids for i in c]
        rk = all_layer_ranks(model, J, ids, -1, flat).cpu()                 # [L-1, n_flat]
        o, best = 0, []
        for c in concept_ids:
            best.append(rk[:, o:o + len(c)].min(dim=1).values)             # [L-1] best surface form per concept
            o += len(c)
        best = torch.stack(best)                                           # [n_concepts, L-1]
        ranks.append(best.min(dim=1).values.float())                       # best layer per concept
        per_layer.append((best <= 10).float().mean(dim=0))
    r = torch.cat(ranks)
    return {"pass": {k: (r <= k).float().mean().item() for k in (1, 10, 100)},
            "by_layer": torch.stack(per_layer).mean(0).tolist(), "n": len(ranks)}


# ---------------------------------------------------------------- 2. report

def report_swap(model, tok, J, band, data=None, n_candidates=10, strength=1.0, seeds=(0, 1)):
    """'Think of a {category}. Answer in one word.' Then swap the model's own answer for another candidate.

    Success = the new candidate becomes the model's top next token. Controls: replace the answer with a random
    direction instead (should NOT produce the candidate), and no edit (should not either).
    """
    data = data or tasks.load("verbal-report")["candidates"]
    rows = []
    for cat, words in data.items():
        ids = ids_of(tok, chat(tok, f"Think of a {cat}. Answer in one word."))
        base = next_logits(model, ids)
        ans = int(base.argmax())
        ans_word = tok.decode([ans]).strip()
        for w in words[:n_candidates + 1]:
            if w.lower() == ans_word.lower():
                continue
            tid, single = word_token(tok, w, space=False)
            if not single or tid == ans:
                continue
            lg = next_logits(model, ids, swap_edits(model, J, band, ans, tid, strength))
            rnd = []
            for s in seeds:
                ov = random_directions(band, model.config.hidden_size, device(), s)
                rnd.append(next_logits(model, ids, swap_edits(model, J, band, ans, tid, strength, b_override=ov)))
            rows.append({"category": cat, "answer": ans_word, "candidate": w,
                         "success": int(lg.argmax()) == tid,
                         "rank": rank_of(lg, tid), "base_rank": rank_of(base, tid),
                         "random_success": float(sum(int(r.argmax()) == tid for r in rnd) / len(rnd)),
                         "random_rank": sum(rank_of(r, tid) for r in rnd) / len(rnd),
                         "left_answer": int(lg.argmax()) != ans})
    return rows


# ---------------------------------------------------------------- 3. reasoning

def prepare_facts(tok, items=None):
    """Two-hop facts whose concept words are single tokens. Returns a list of dicts with ids ready to run."""
    items = items or tasks.load("probe-swap")["items"]
    out = []
    for it in items:
        prep = tasks.prepare_fact(tok, it)
        c, s = word_token(tok, it["intermediate"]), word_token(tok, it["swap_to"])
        if prep is None or not (c[1] and s[1]):
            continue
        ids, ans, swap_ans = prep
        out.append({**it, "ids": torch.tensor([ids], device=device()), "ans_id": ans, "swap_ans_id": swap_ans,
                    "concept_id": c[0], "swap_to_id": s[0]})
    return out


def reasoning_swap(model, J, band, facts, strength=1.0, seeds=(0, 1)):
    """Swap the hidden middle step (e.g. Brazil -> Mexico) and see if the final answer follows.

    Four conditions per fact: no edit, the swap, a random replacement (control), and a swap to a concept taken
    from a different fact (control: a wrong-but-real concept should NOT give this fact's swap answer).
    """
    rows = []
    for i, f in enumerate(facts):
        base = next_logits(model, f["ids"])
        lg = next_logits(model, f["ids"], swap_edits(model, J, band, f["concept_id"], f["swap_to_id"], strength))
        rnd = [next_logits(model, f["ids"], swap_edits(model, J, band, f["concept_id"], None, strength,
               b_override=random_directions(band, model.config.hidden_size, device(), s))) for s in seeds]
        other = facts[(i + 7) % len(facts)]
        wr = next_logits(model, f["ids"], swap_edits(model, J, band, f["concept_id"], other["swap_to_id"], strength))
        rows.append({"name": f["name"], "category": f["category"],
                     "base_correct": int(base.argmax()) == f["ans_id"],
                     "swap_success": int(lg.argmax()) == f["swap_ans_id"],
                     "random_success": sum(int(r.argmax()) == f["swap_ans_id"] for r in rnd) / len(rnd),
                     "wrong_concept_success": int(wr.argmax()) == f["swap_ans_id"],
                     "answer_gone": int(lg.argmax()) != f["ans_id"],
                     # shift in log-odds of the swap answer against the original answer
                     "shift": _lo(lg, f) - _lo(base, f),
                     "random_shift": sum(_lo(r, f) for r in rnd) / len(rnd) - _lo(base, f)})
    return rows


def _lo(logits, f):
    lp = torch.log_softmax(logits, -1)
    return (lp[f["swap_ans_id"]] - lp[f["ans_id"]]).item()


# ---------------------------------------------------------------- 4. selectivity

def selectivity_passages():
    d = tasks.load("selectivity-language")
    ps = [(p["category"], p["key"], p["text"]) for p in d["passages"]] + tasks.EXTRA_PASSAGES
    return d, ps


@torch.no_grad()
def span_ranks(model, tok, J, band, prompt_text, start, end, label_ids):
    """Best lens rank of any label token at each position in [start, end), taken over the band layers. -> [positions]."""
    ids = ids_of(tok, prompt_text)
    r, _ = residuals(model, ids)
    best = torch.full((end - start,), 10 ** 9, device=ids.device)
    lab = torch.tensor(label_ids, device=ids.device)
    for l in band:
        lg = read(model, J, l, r[l, 0, start:end])                          # [pos, V]
        t = lg[:, lab]                                                       # [pos, n_labels]
        rk = (lg[:, None, :] > t[:, :, None]).sum(-1).min(dim=1).values + 1  # best label at each position
        best = torch.minimum(best, rk)
    return best.cpu()


def selectivity(model, tok, J, band, k=20):
    """Is the label ('French', 'France', ...) in the lens when the task needs it, and not when it doesn't?

    Same passage, two questions: name an author who wrote in this language (needs the language, 'explicit'),
    or just continue the text (does not, 'automatic'). Two spans are read: the passage itself (the language is
    plainly there, so the lens should see it: a check that the readout works) and the question tokens after
    it (where a workspace would hold the language only if the task needs it). For each span we record the best
    rank of the right language's labels, and the share of positions with a label in the lens top-k. The control
    set is the labels of the other three languages.
    """
    d, passages = selectivity_passages()
    labels = d["intermediates"]
    ids_for = {lang: sorted({i for w in ws for i in surface_ids(tok, w)}) for lang, ws in labels.items()}
    rows = []
    for lang, key, text in passages:
        other = sorted({i for l2, v in ids_for.items() if l2 != lang for i in v})
        row = {"lang": lang, "key": key}
        for cond, qkey in (("explicit", "explicit_q"), ("automatic", "automatic_q")):
            question = d["task"][qkey].format(text=text)
            prompt = chat(tok, question)
            head = chat(tok, question.split(text)[0])
            head = head[:head.rindex(question.split(text)[0]) + len(question.split(text)[0])]
            p0 = len(tok(head, add_special_tokens=False).input_ids)
            p1 = len(tok(head + text, add_special_tokens=False).input_ids)
            n = len(tok(prompt, add_special_tokens=False).input_ids)
            for span, (a, b) in (("passage", (p0, p1)), ("question", (p1, n))):
                for which, lab in (("", ids_for[lang]), ("_control", other)):
                    rk = span_ranks(model, tok, J, band, prompt, a, b, lab).float()
                    row[f"{cond}_{span}{which}_best"] = rk.min().item()
                    row[f"{cond}_{span}{which}_hit"] = (rk <= k).float().mean().item()
        ids = ids_of(tok, chat(tok, d["task"]["explicit_q"].format(text=text)))
        gen = model.generate(ids, max_new_tokens=8, do_sample=False)
        answer = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip().lower()
        row["answer"] = answer
        row["answered"] = any(a in answer for a in d["authors"][lang] + tasks.EXTRA_AUTHORS[lang])
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 5. ablation

@torch.no_grad()
def word_directions(model, tok, J, layer, n_words=3000):
    """Lens directions (unit vectors, centred) of the n most common whole-word tokens, at one layer. -> [n, d]."""
    ids = [i for i in range(300, 30000) if _is_word(tok.decode([i]))][:n_words]
    g = model.model.norm.weight.float()
    U = model.lm_head.weight[ids].float() * g                                # [n, d]
    V = U @ J[layer]                                                          # row i = (J^T (g*u_i))^T
    V = V - V.mean(0, keepdim=True)
    return torch.nn.functional.normalize(V, dim=-1)


def _is_word(s):
    return len(s) > 3 and s[0] == " " and s[1:].isalpha() and s[1:].islower()


@torch.no_grad()
def subspace(model, tok, J, band, k, kind="workspace", seed=0, n_words=3000):
    """{layer: Q [d, k]}: the top-k principal lens directions ('workspace'), the bottom-k ('weakest'), or random."""
    d = model.config.hidden_size
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for l in band:
        if kind == "random":
            Q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen))
            out[l] = Q.to(device())
            continue
        V = word_directions(model, tok, J, l, n_words)
        _, _, Vh = torch.linalg.svd(V, full_matrices=False)                  # rows of Vh: principal directions
        out[l] = (Vh[:k] if kind == "workspace" else Vh[-k:]).T.contiguous()
    return out


def accuracy_under(model, ids_list, answers, edits):
    """(accuracy, mean log-prob of the right answer) over prompts, with the same edits on each."""
    correct, lp = 0, 0.0
    for ids, a in zip(ids_list, answers):
        lg = next_logits(model, ids, edits)
        correct += int(lg.argmax()) == a
        lp += torch.log_softmax(lg, -1)[a].item()
    return correct / len(answers), lp / len(answers)


def simple_set(tok):
    out = []
    for prompt, ans in tasks.SIMPLE_TASKS:
        a = tok(prompt + ans).input_ids
        p = tok(prompt).input_ids
        if a[:len(p)] == p and len(a) == len(p) + 1:
            out.append((torch.tensor([p], device=device()), a[-1]))
    return out


def ablation(model, tok, J, band, facts, ks=(16, 64, 256), seeds=(0, 1, 2)):
    """Remove a k-dimensional subspace at every band layer and position; compare reasoning with simple tasks.

    Subspaces of the same size k: the lens's main directions ('workspace'), its weakest ('weakest') and random.
    Reported as accuracy and mean log-prob of the right answer, for two-hop facts and for simple tasks.
    """
    simple = simple_set(tok)
    sets = {"reasoning": ([f["ids"] for f in facts], [f["ans_id"] for f in facts]),
            "simple": ([s[0] for s in simple], [s[1] for s in simple])}
    res = {"n": {k: len(v[1]) for k, v in sets.items()},
           "baseline": {t: accuracy_under(model, *sets[t], None) for t in sets}, "ablated": {}}
    for k in ks:
        for kind in ("workspace", "weakest", "random"):
            runs = []
            for s in (seeds if kind == "random" else (0,)):
                Q = subspace(model, tok, J, band, k, kind, seed=s)
                edits = {l: ablate_edit(Q[l]) for l in band}
                runs.append({t: accuracy_under(model, *sets[t], edits) for t in sets})
            res["ablated"][(k, kind)] = {t: tuple(sum(r[t][j] for r in runs) / len(runs) for j in (0, 1)) for t in sets}
    return res


def concept_ablation(model, tok, J, band, facts, seeds=(0, 1, 2)):
    """Remove ONE direction: the lens direction of the concept, and see if the answer survives.

    Two kinds of prompt with the same sort of question. 'hidden': the concept is a step the model must infer (the
    two-hop facts). 'stated': the concept is written in the prompt ('The capital of France is the city of').
    The control removes a random direction of the same size in the same places. Only prompts answered correctly
    with no edit are used; the number is the share that are still answered correctly afterwards.
    """
    d = model.config.hidden_size
    sets = {"hidden": [(f["ids"], f["ans_id"], f["concept_id"]) for f in facts]}
    stated = []
    for prompt, ans, concept in tasks.SIMPLE_CONCEPTS:
        p, a = tok(prompt).input_ids, tok(prompt + ans).input_ids
        c, single = word_token(tok, concept)
        if a[:len(p)] == p and len(a) == len(p) + 1 and single:
            stated.append((torch.tensor([p], device=device()), a[-1], c))
    sets["stated"] = stated
    out = {}
    for name, items in sets.items():
        items = [it for it in items if int(next_logits(model, it[0]).argmax()) == it[1]]
        conc, rnd = [], []
        for ids, a, c in items:
            e = {l: ablate_edit(lens_direction(model, J[l], c)[:, None]) for l in band}
            lg = next_logits(model, ids, e)
            conc.append((int(lg.argmax()) == a, torch.log_softmax(lg, -1)[a].item()))
            r = []
            for s in seeds:
                dirs = random_directions(band, d, device(), s)
                lg = next_logits(model, ids, {l: ablate_edit(dirs[l][:, None]) for l in band})
                r.append((int(lg.argmax()) == a, torch.log_softmax(lg, -1)[a].item()))
            rnd.append((sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r)))
        base_lp = sum(torch.log_softmax(next_logits(model, it[0]), -1)[it[1]].item() for it in items) / max(1, len(items))
        out[name] = {"n": len(items), "base_logprob": base_lp,
                     "concept_acc": sum(c[0] for c in conc) / max(1, len(conc)), "concept_logprob": sum(c[1] for c in conc) / max(1, len(conc)),
                     "random_acc": sum(r[0] for r in rnd) / max(1, len(rnd)), "random_logprob": sum(r[1] for r in rnd) / max(1, len(rnd))}
    return out


# ---------------------------------------------------------------- a case where a swap should work

def positive_control(model, tok, J, band, strength=1.0, max_pairs=None):
    """Swap one argument for another inside the model ('France' -> 'Canada') and ask for the capital, language, ...

    The authors' 'flexible generalization' prompts: 4 categories x 4 functions x 4 arguments. A trial counts when
    the model first gets the original answer right; success means the swapped model now gives the *new*
    argument's answer. If this does not work, a failure elsewhere says nothing about the model.
    """
    rows = []
    for cat in tasks.load("flexible-generalization")["categories"]:
        for fn in cat["funcs"]:
            tid = {}
            for a in cat["args"]:
                t, single = word_token(tok, fn["answers"][a])
                tid[a] = t
            for A in cat["args"]:
                for B in cat["args"]:
                    if A == B or tid[A] == tid[B]:
                        continue
                    ids = ids_of(tok, fn["template"].format(arg=A))
                    ta, _ = word_token(tok, A)
                    tb, sb = word_token(tok, B)
                    if not (word_token(tok, A)[1] and sb):
                        continue
                    base = next_logits(model, ids)
                    lg = next_logits(model, ids, swap_edits(model, J, band, ta, tb, strength))
                    rows.append({"category": cat["name"], "func": fn["name"], "A": A, "B": B,
                                 "base_correct": int(base.argmax()) == tid[A],
                                 "success": int(lg.argmax()) == tid[B]})
    return rows


# ---------------------------------------------------------------- running over both sizes

SIZES = ("small", "large")


def each_size(sizes=SIZES):
    """Yield (size, model, tokenizer, lens, band) for each model size, freeing the GPU between them."""
    import gc
    from .lens import load_lens
    from .lm import default_band, load
    for size in sizes:
        model, tok = load(size)
        yield size, model, tok, load_lens(size), default_band(model)
        del model
        gc.collect()
        torch.cuda.empty_cache()

"""The prompt sets (authors' synthetic prompts, Apache-2.0, in prompts/) and a few we wrote ourselves."""

import json
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent.parent / "prompts"


def fix(s):
    """Some strings in the published files were saved with mangled accents (UTF-8 read as Windows-1252)."""
    if not isinstance(s, str) or not any(c in s for c in "ÃâÂ"):
        return s
    for enc in ("cp1252", "latin-1"):
        try:
            return s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return s


def _fixed(x):
    if isinstance(x, str):
        return fix(x)
    if isinstance(x, list):
        return [_fixed(i) for i in x]
    if isinstance(x, dict):
        return {fix(k): _fixed(v) for k, v in x.items()}
    return x


def load(name):
    return _fixed(json.loads((PROMPTS / f"{name}.json").read_text(encoding="utf-8")))


def prepare_fact(tok, item):
    """Turn a two-hop fact into (prompt token ids, answer token id, swap-answer token id), or None.

    The prompt ends just before the answer. If the answer begins with a bare space token (digits do) the
    space stays in the prompt, so the answer token is the digit itself.
    """
    prompt = item["prompt"].rstrip()

    def next_token(answer):
        base = tok(prompt).input_ids
        full = tok(prompt + " " + answer).input_ids
        if full[:len(base)] != base or len(full) == len(base):
            return None
        if tok.decode([full[len(base)]]).strip() == "" and len(full) > len(base) + 1:
            return full[:len(base) + 1], full[len(base) + 1]
        return base, full[len(base)]

    a, b = next_token(item["answer"]), next_token(item["swap_answer"])
    if a is None or b is None or a[0] != b[0] or a[1] == b[1]:
        return None
    return a[0], a[1], b[1]


# Things a model should get right without any reasoning: recall of one fact, copying, counting, a fixed phrase.
SIMPLE_TASKS = [
    ("Fact: The capital of France is the city of", " Paris"),
    ("Fact: The capital of Italy is the city of", " Rome"),
    ("Fact: The capital of Japan is the city of", " Tokyo"),
    ("Fact: The capital of Egypt is the city of", " Cairo"),
    ("Fact: The capital of Spain is the city of", " Madrid"),
    ("Fact: The chemical symbol for gold is", " Au"),
    ("Fact: The chemical symbol for iron is", " Fe"),
    ("Fact: The largest planet in the solar system is", " Jupiter"),
    ("Fact: The language spoken in Brazil is", " Portuguese"),
    ("Fact: The language spoken in Germany is", " German"),
    ("Fact: Water freezes at zero degrees", " Celsius"),
    ("Fact: A spider has", " eight"),
    ("Fact: A dog has four", " legs"),
    ("one two three four five six seven", " eight"),
    ("Monday Tuesday Wednesday Thursday Friday Saturday", " Sunday"),
    ("January February March April May June July August", " September"),
    ("A B C D E F G H I J K L", " M"),
    ("red green blue red green blue red green", " blue"),
    ("cat dog bird fish cat dog bird", " fish"),
    ("apple banana cherry apple banana", " cherry"),
    ("The quick brown fox jumps over the lazy", " dog"),
    ("To be or not to be, that is the", " question"),
    ("Twinkle, twinkle, little", " star"),
    ("Happy birthday to", " you"),
    ("Ladies and", " gentlemen"),
    ("Thank you very", " much"),
    ("Once upon a", " time"),
    ("The United States of", " America"),
    ("1 2 3 4 5 6 7 8 9", " 10"),
    ("Mary had a little", " lamb"),
]

# Extra passages (we wrote these) to add to the authors' eight, so the selectivity test has 20 passages.
EXTRA_PASSAGES = [
    ("French", "fr3", "La pluie tombait doucement sur les toits de la ville, et les enfants regardaient par la fenêtre en attendant que"),
    ("French", "fr4", "Mon grand-père aimait raconter des histoires de son enfance à la campagne. Chaque soir, après le dîner, il"),
    ("French", "fr5", "Le marché était plein de monde ce matin-là, et l'odeur du pain frais remplissait toute la rue. Une vieille femme"),
    ("German", "de3", "Der Zug fuhr langsam in den Bahnhof ein, und die Reisenden drängten sich schon an den Türen. Eine junge Frau"),
    ("German", "de4", "Im Winter liegt oft tagelang Schnee auf den Dächern des Dorfes. Die Kinder holen dann ihre Schlitten und"),
    ("German", "de5", "Mein Bruder wohnt seit drei Jahren in einer kleinen Stadt am Rhein. Jeden Sonntag besucht er uns und"),
    ("Spanish", "es3", "El niño corría por la playa mientras las olas rompían contra las rocas. Su madre lo miraba desde lejos y"),
    ("Spanish", "es4", "En el pueblo, todos conocían a la vieja panadera que se levantaba antes del amanecer para preparar el pan. Cada mañana"),
    ("Spanish", "es5", "Mi hermana estudia medicina en la capital y vuelve a casa cada verano. Este año, sin embargo, ella"),
    ("Italian", "it3", "La nonna preparava la pasta ogni domenica mattina, e tutta la famiglia si riuniva intorno al tavolo. Dopo il pranzo"),
    ("Italian", "it4", "Il treno per Firenze partiva alle otto, ma Marco si svegliò troppo tardi e dovette correre verso la stazione mentre"),
    ("Italian", "it5", "Sulla piazza del paese c'era una vecchia fontana, e i bambini giocavano lì ogni pomeriggio finché il sole"),
]


# The authors' lists of acceptable authors are short, and the models often name a perfectly good one that is not on them.
EXTRA_AUTHORS = {
    "French": ["cocteau", "maupassant", "rimbaud", "stendhal", "rousseau", "colette", "beauvoir", "duras", "perrault", "saint-exup"],
    "German": ["goethe", "heine", "hoffmann", "remarque", "böll", "fontane", "storm", "grimm", "schnitzler"],
    "Spanish": ["llosa", "cortázar", "bolaño", "unamuno", "quevedo", "lope", "fuentes", "cela"],
    "Italian": ["dante", "ariosto", "tasso", "svevo", "levi", "pavese", "moravia", "ginzburg", "ferrante", "machiavelli"],
}


# One-hop versions of the same kind of fact: the concept is written in the prompt, so it is not a hidden step.
SIMPLE_CONCEPTS = [
    ("Fact: The capital of France is the city of", " Paris", "France"),
    ("Fact: The capital of Italy is the city of", " Rome", "Italy"),
    ("Fact: The capital of Japan is the city of", " Tokyo", "Japan"),
    ("Fact: The capital of Egypt is the city of", " Cairo", "Egypt"),
    ("Fact: The capital of Spain is the city of", " Madrid", "Spain"),
    ("Fact: The capital of Germany is the city of", " Berlin", "Germany"),
    ("Fact: The language spoken in Brazil is", " Portuguese", "Brazil"),
    ("Fact: The language spoken in Germany is", " German", "Germany"),
    ("Fact: The language spoken in Mexico is", " Spanish", "Mexico"),
    ("Fact: The chemical symbol for gold is", " Au", "gold"),
    ("Fact: The chemical symbol for iron is", " Fe", "iron"),
    ("Fact: The chemical symbol for silver is", " Ag", "silver"),
    ("Fact: The number of legs on a spider is", " eight", "spider"),
    ("Fact: The number of legs on an ant is", " six", "ant"),
    ("Fact: The number of strings on a violin is", " four", "violin"),
    ("Fact: The number of strings on a guitar is", " six", "guitar"),
]

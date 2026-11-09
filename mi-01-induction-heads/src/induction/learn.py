"""Learning widgets: predict-then-reveal prompts, self-marking quizzes and sliders.

This is a copy of the lesson 0 helper, so that this project stands on its own.

In JupyterLab these are interactive. With INDUCTION_STATIC=1 (used to make the
`executed/` copies, which cannot run widgets) they print as plain text, with the
answers folded away.
"""

import os

import matplotlib.pyplot as plt
from IPython.display import Markdown, display

try:
    import ipywidgets as widgets
except ImportError:  # the notebooks still read fine without widgets
    widgets = None

STATIC = os.environ.get("INDUCTION_STATIC") == "1" or widgets is None
LETTERS = "ABCDEFGH"


def _folded(summary, body):
    display(Markdown(f"<details><summary>{summary}</summary>\n\n{body}\n\n</details>"))


def grade_choice(chosen, answer, tries, why, hint=None):
    """Mark a multiple-choice answer. Returns (message, finished). `tries` counts earlier wrong tries."""
    if chosen is None:
        return "Pick an option first.", False
    if chosen == answer:
        return f"✅ **Correct.** {why}", True
    if tries + 1 >= 2:
        return f"❌ Not quite. The answer is **{LETTERS[answer]}**. {why}", True
    return "❌ Not quite. " + (hint or "Have another look at the section above."), False


def grade_number(text, answer, tries, why, tolerance=0.05, hint=None):
    """Mark a typed number. Returns (message, finished). Right within `tolerance` (relative)."""
    try:
        value = float(text.strip())
    except ValueError:
        return "Type a number, like `0.5`.", False
    if abs(value - answer) <= max(tolerance * abs(answer), tolerance):
        return f"✅ **Correct.** {why}", True
    if tries + 1 >= 2:
        return f"❌ Not quite. The answer is **{answer:g}**. {why}", True
    return "❌ Not quite. " + (hint or "Try working it out step by step."), False


def predict(prompt, answer, placeholder="Write your guess here, even a rough one..."):
    """Ask for a guess first. The answer unlocks only after you have typed something."""
    if STATIC:
        display(Markdown(f"**Predict.** {prompt}"))
        _folded("Show the answer after guessing", answer)
        return
    box = widgets.Textarea(placeholder=placeholder, layout=widgets.Layout(width="95%", height="70px"))
    button = widgets.Button(description="Reveal", icon="eye", disabled=True, button_style="info")
    out = widgets.Output()

    def typed(change):
        button.disabled = not change["new"].strip()

    def reveal(_):
        with out:
            out.clear_output()
            display(Markdown(answer))
        button.disabled = True

    box.observe(typed, names="value")
    button.on_click(reveal)
    display(Markdown(f"**Predict.** {prompt}"))
    display(widgets.VBox([box, button, out]))


def quiz(question, options, answer, why, hint=None):
    """A multiple-choice question. `answer` is the index of the right option.

    A wrong choice gives the hint and lets you try again; the full explanation
    appears once you get it right (or after two wrong tries).
    """
    if STATIC:
        listing = "\n".join(f"- **{LETTERS[i]}.** {text}" for i, text in enumerate(options))
        display(Markdown(f"**Check yourself.** {question}\n\n{listing}"))
        _folded("Show the answer", f"**{LETTERS[answer]}.** {why}")
        return
    choice = widgets.RadioButtons(options=[(f"{LETTERS[i]}. {t}", i) for i, t in enumerate(options)],
                                  value=None, layout=widgets.Layout(width="95%"))
    button = widgets.Button(description="Check", icon="check", button_style="info")
    out = widgets.Output()
    tries = {"n": 0}

    def check(_):
        message, finished = grade_choice(choice.value, answer, tries["n"], why, hint)
        if message.startswith("❌"):
            tries["n"] += 1
        with out:
            out.clear_output()
            display(Markdown(message))
        button.disabled = finished

    button.on_click(check)
    display(Markdown(f"**Check yourself.** {question}"))
    display(widgets.VBox([choice, button, out]))


def number_quiz(question, answer, why, tolerance=0.05, hint=None):
    """Type a number. Counts as right within `tolerance` (relative, or absolute near zero)."""
    if STATIC:
        display(Markdown(f"**Check yourself.** {question}"))
        _folded("Show the answer", f"**{answer:g}.** {why}")
        return
    box = widgets.Text(placeholder="type a number", layout=widgets.Layout(width="200px"))
    button = widgets.Button(description="Check", icon="check", button_style="info")
    out = widgets.Output()
    tries = {"n": 0}

    def check(_):
        message, finished = grade_number(box.value, answer, tries["n"], why, tolerance, hint)
        if message.startswith("❌"):
            tries["n"] += 1
        with out:
            out.clear_output()
            display(Markdown(message))
        button.disabled = finished

    button.on_click(check)
    display(Markdown(f"**Check yourself.** {question}"))
    display(widgets.HBox([box, button]))
    display(out)


def explore(draw, sliders, show=None):
    """Draw a chart that you can steer with sliders.

    draw:    a function taking keyword arguments and returning a matplotlib Figure
    sliders: {name: (low, high, step, start)}
    show:    for the static copy, a list of keyword dicts to draw instead of the sliders
    """
    if STATIC:
        settings = show or [{name: spec[3] for name, spec in sliders.items()}]
        for kwargs in settings:
            fig = draw(**kwargs)
            plt.show()
            plt.close(fig)
        return
    controls = {name: widgets.FloatSlider(min=lo, max=hi, step=step, value=start, description=name,
                                          continuous_update=True, readout_format=".2f",
                                          layout=widgets.Layout(width="420px"))
                for name, (lo, hi, step, start) in sliders.items()}
    out = widgets.interactive_output(lambda **kw: _redraw(draw, kw), controls)
    display(widgets.VBox(list(controls.values()) + [out]))


def _redraw(draw, kwargs):
    fig = draw(**kwargs)
    plt.show()
    plt.close(fig)

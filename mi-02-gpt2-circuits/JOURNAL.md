# Journal

Write predictions **before** running the cell, and don't edit them afterward. Rough guesses are fine. A wrong prediction with a good reason teaches more than a right one without.

## Predictions

### 1.1 How well does GPT-2 small do?

- How often its top guess is the right name:
- Logit difference on name-swapped prompts, measured against the original answer:
- What happened:

### 2.1 Direct logit attribution

- How many heads contribute more than about 0.5:
- Which layers:
- Anything pushing the wrong way:
- What happened:

### 3.1 Patching the residual stream

- Which positions matter early:
- Which positions matter late:
- The layer where it moves from one to the other:
- Positions that do nothing:
- What happened:

### 3.2 Patching one head

- Patching 9.9 recovers:
- Patching 10.7 recovers:
- What happened:

### 4.1 Attribution patching against real patching

- Correlation across the 144 heads:
- Where it will be worst:
- What happened:

### 5.1 Removing the S-inhibition heads

- The name movers' attention to the right name will:
- What it would say about the story if it didn't change:
- What happened:

### 5.2 A different sentence

- Will the 18-head circuit work on a different kind of sentence, and why:
- Why we can't tell yet (and how to test it in notebook 6):

---

## Experiment 1

- **Question:**
- **Hypothesis, and why:**
- **Comparison** (what changes, what stays the same):
- **If I'm right I'll see:**
- **If I'm wrong I'll see:**
- **Result:**
- **What I conclude:**
- **What I still don't know:**

## Experiment 2

- **Question:**
- **Hypothesis, and why:**
- **Comparison** (what changes, what stays the same):
- **If I'm right I'll see:**
- **If I'm wrong I'll see:**
- **Result:**
- **What I conclude:**
- **What I still don't know:**

## My own question

- **Question:**
- **Hypothesis, and why:**
- **Comparison** (what changes, what stays the same):
- **If I'm right I'll see:**
- **If I'm wrong I'll see:**
- **Result:**
- **What I conclude:**
- **What I still don't know:**

---

## Things that confused me

Keep a running list. It shows what to review later and gives you raw material if you write a short explainer of your own.

-

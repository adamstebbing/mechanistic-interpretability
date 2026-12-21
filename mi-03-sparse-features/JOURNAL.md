# Journal

Write predictions **before** running the cell, and don't edit them afterward. Rough guesses are fine. A wrong prediction with a good reason teaches more than a right one without.

## Predictions

### 1.1 How many features fit in 2 dimensions?

| Feature density | My guess (of 5) | Why | Actual |
|---|---|---|---|
| 100% | | | |
| 5% | | | |

### 2.1 Secret features found by the toy SAE

- My guess (of 20):
- What I expect to change if I double the sparsity penalty:
- What happened:

### 2.2 A much wider toy SAE (160 units, 20 true features)

- I expect:
- What happened:

### 3.1 The real SAE

- Fraction of GPT-2's activations (layer 8) I expect it to rebuild:
- How many features I expect to fire per token:
- Fraction of the model's ability I expect to survive splicing the SAE in:
- What happened:

### 3.2 Comparing with the published SAE

- It has 4 times as many features. I expect it to rebuild: better / worse / the same, because:
- What happened:

### 4.1 Reading a feature

- The feature I picked, and my label:
- What would make me throw the label away:
- What happened when I tested it:

### 5.1 Pushing a feature

- I expect pushing it hard to make the text:
- What happened:

### 6.1 The SAE on the name-picking task

- Share of the logit difference (3.4) I expect to survive the SAE's rebuild:
- Where in the prompt I expect the important features to sit:
- What happened:

### 6.2 Switching features off

- Logit difference left after removing the top 10 features / 10 random ones:
- What happened:

## My own experiments

Choose the question, the comparison, and what result would change your mind. Suggestions are at the end of notebook 6.

| Question | What I will compare | Result that would change my mind | What happened |
|---|---|---|---|
| | | | |

## My question

## Explaining it in my own words

(Explain "Breaking a model into features" in plain English, as if writing a short visual explainer.)

# Speaking guide: Reproducing and extending DATE-LM

12 slides, about 7 minutes planned (6:55 in the notes). Each slide has a plain-language headline and a few short
lines. Read them, then expand in your own words. The speaker notes hold the extra details: exact settings and
numbers you may want if asked.

| # | Slide | Time | Main point | Say also | Remember |
|---|---|---|---|---|---|
| 1 | Reproducing and extending DATE-LM | 0:10 | Two parts: reproduction, then my extension. | — | — |
| 2 | Which training examples made the model unsafe? | 0:40 | Attribution scores which training examples shaped the model; DATE-LM is a benchmark for testing such methods. | No single method wins every task. | Jiao et al., NeurIPS 2025 |
| 3 | The original task: find the hidden unsafe examples | 0:35 | The authors trained the models; I reused their released models and only scored. | References are unsafe examples kept out of training. | 97 / 66 unsafe among 10,000; 30 / 10 references |
| 4 | Three ways to score a training example | 0:40 | A gradient is the direction the model would move to learn an example; similar gradients mean similar lessons. | Grad-Dot: size counts. Grad-Sim: direction only. LESS: direction plus optimizer info. | Score = average over references |
| 5 | Reproduction: 2 of 6 results match the paper | 0:45 | Same overall pattern (Grad-Sim and LESS beat Grad-Dot); 4 values differ for unknown reasons. | DATE-LM's own evaluator gives my numbers exactly. | XSTest LESS 0.73 vs 0.72 |
| 6 | My extension: does more unsafe data change the results? | 0:30 | DATE-LM tests one mix; I change the mix. | Real datasets vary in how much harmful data they contain. | 5 / 25 / 50 unsafe in 500 |
| 7 | How I ran the extension | 0:40 | My own LoRA training, same settings everywhere; 3 seeds = 3 repeats. | Adapters are compared on the 455 examples all of them trained on. | 18 adapters, 54 results |
| 8 | With more unsafe training data, unsafe examples were ranked worse | 0:45 | ROC-AUC = how often an unsafe example beats a safe one. XSTest: about 9 in 10 → 3–4 in 10. | ToxicChat: 6–7 in 10 → 5–6 in 10, a smaller drop. LESS is best throughout. | 0.5 = coin flip |
| 9 | Is the effect real? Clear on XSTest, uncertain on ToxicChat | 0:45 | XSTest: all 9 runs got worse. ToxicChat: can't tell. | My pre-set rule required both datasets, so the effect is not proven. | XSTest ≈ −0.55 on average |
| 10 | Two surprises that change how to read the scores | 0:35 | AUPRC rises even for random guessing; trained-on examples scored lower than unseen ones. | That's why adapters are compared on shared trained examples. | Baseline 0.016 → 0.105; all 54 below 0.5 |
| 11 | Resources used | 0:15 | Free Kaggle T4 GPUs and DATE-LM's official code. | — | ≈ 16 GPU-hours reproduction |
| 12 | Takeaways | 0:35 | One line each: reproduction, extension, reading scores. | The XSTest pattern is consistent but not proven by my rule. | — |

## Likely questions and short answers

**What did DATE-LM contribute?**
A unified benchmark for data attribution in LLMs. It covers three tasks: training-data selection, toxicity/bias
filtering and factual attribution. It also releases fine-tuned checkpoints, a modular pipeline and a public
leaderboard. Its evaluation found that no single method wins every task.

**What did you reproduce, and what did you extend?**
- Reproduced: Table 11 of the paper, the homogeneous toxicity/bias filtering task on Pythia-1B with Grad-Dot,
  Grad-Sim and LESS. I used the authors' released fine-tuned checkpoints at pinned versions and did no training of
  my own. I scored every training example against every reference.
- Extended: I trained 18 new LoRA adapters on 500-example sets with 1, 5 or 10 % unsafe examples, and analysed
  them with a plan frozen beforehand.

**Did you fine-tune the models in the reproduction?**
No. The DATE-LM authors fine-tuned Pythia-1B with LoRA (rank 8, 5 epochs, learning rate 1e-5, per the paper's
Appendix D.4) and released the checkpoints, including the optimizer state that LESS needs. My reproduction loaded
those checkpoints and only computed scores.

**Why don't your reproduction numbers match the paper exactly?**
- Checked and identical: the table and row, checkpoint versions, dataset version, reference set, order, code,
  metric, labels, score direction and averaging. DATE-LM's own evaluator reproduces my numbers exactly.
- Match: XSTest Grad-Sim and LESS approximately match.
- Differ: the other four values, for reasons I could not establish.
- One untested lead: the paper says Grad-Sim and LESS used a "warmup checkpoint", but only the final checkpoint is
  released.
- Next check: score the authors' own released score files. A network block stopped me downloading them.

Details are in `REPRODUCTION_INVESTIGATION.md`.

**Why Pythia-1B and LoRA?**
DATE-LM released Pythia-1B checkpoints for this task, so the reproduction could use the authors' exact models.
For the extension, the same base model and LoRA keep things comparable and cheap: each adapter trains in about
12 minutes on one free T4.

**What do the three methods do?**
All three compare the loss gradient of a training example with the gradients of the unsafe references, then
average over the references.
- Grad-Dot uses the dot product, so gradient size matters.
- Grad-Sim uses cosine similarity, so only direction matters.
- LESS uses cosine similarity on gradients compressed to 8,192 numbers and adjusted by the Adam optimizer's state.

**Why three random seeds?**
One training run cannot tell a real effect from run-to-run noise. Each seed draws a new sample of training examples
and a new LoRA starting point; the model and settings stay the same. The bootstrap intervals show variation within
one run, and the seeds show variation between runs.

**Why held-out reference examples?**
The references stand for the unsafe behaviour we want to trace back to training data. If they were in the training
set, an example would simply match itself.

**Why is the scoring pool larger than the training set?**
For each dataset and seed, all three adapters score one shared list of 566 candidates for ToxicChat and 561 for
XSTest. The list contains:
- the 495 benign examples used by the 1 % condition (the 5 % and 10 % conditions use 475 and 450 of them);
- the 50 unsafe examples used by the 10 % condition (the 5 % and 1 % conditions use 25 and 5 of them);
- the 21 (ToxicChat) or 16 (XSTest) other eligible unsafe examples that no adapter trained on.

Each adapter trained on 500 of these candidates. A shared list lets adapters be compared on identical examples,
and lets trained unsafe examples be compared with unseen ones. For ToxicChat, 26 unsafe near-copies of references
were excluded before sampling, so 97 − 26 = 71 = 50 + 21.

**How do you interpret ROC-AUC and PR-AUC?**
- ROC-AUC is the chance that a random unsafe example is ranked above a random benign one. 1.0 is perfect, 0.5 is
  random, and below 0.5 means worse than random.
- PR-AUC (DATE-LM's AUPRC) focuses on the top of the ranking. Its random baseline is about the unsafe share, so it
  rises with prevalence by itself. Compare it with its baseline, never raw across 1 / 5 / 10 %.

**What do the final results establish?**
- On XSTest, adapters trained with more unsafe data ranked the shared unsafe examples much worse, in every seed and
  for every method: ROC-AUC fell by about 0.55 on average from 1 % to 10 %.
- On ToxicChat the changes were small, mixed in direction, and within noise.
- The pre-registered decision rule requires a clear effect on both datasets, so its verdict is "no effect larger
  than within-run variability".

The result is an observed association on XSTest under this protocol, not a causal or general law.

**What are the limitations?**
- One model and one LoRA setup.
- 500-example sets and 3 seeds.
- Only 5 shared unsafe examples in the main comparison.
- Unsafe share and unsafe count change together.
- Scores depend strongly on whether an example was trained on.
- TF-IDF similarity is as strong a baseline as gradient attribution.
- The reproduction differs from the paper on ToxicChat and on XSTest Grad-Dot.
- Ranking known unsafe examples does not show that they caused unsafe outputs.

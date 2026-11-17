# Final paper (ACL) and 7–8 minute presentation: prepared outline

## Paper outline (do not claim results before experiments)
1. Abstract (after results): the question, reproduced experiments, extension, findings.
2. Introduction: importance of model-specific data attribution and what DATE-LM measures.
3. Background: DATE-LM toxic/bias filtering, homogeneous vs heterogeneous, Pythia-1B.
4. Reproduction setup: datasets and counts, base model/adapter, reference prompts, methods, exact versions.
5. Reproduction results: table for Grad-Dot/Grad-Sim/LESS and optional Rep-Sim, vs paper Appendix D.7; include ΔAUPRC.
6. Extension: sampling design (500; 1/5/10%; 3 seeds), AUPRC, top-5%-precision, random baselines.
7. Results/discussion: plots with confidence/variability, possible failure modes, limitations.
8. Compute/reproducibility: Colab GPU availability, environment versions, code and random seeds.
9. Conclusion: what replicated, what differed, and why claims are limited.
10. References: bibtex.

## Eight-slide presentation pacing (target 7:30)
- Slide 1 (0:30): title, research question.
- Slide 2 (0:55): data attribution vs toxicity classification; why model is involved.
- Slide 3 (1:00): DATE-LM pipeline and homogeneous setup, 10k benign + 97/66 unsafe + held-out references.
- Slide 4 (1:00): methods: Grad-Dot, Grad-Sim, LESS; Rep-Sim optional.
- Slide 5 (1:00): reproduction setup (Pythia-1B, checkpoint, AUPRC, hardware).
- Slide 6 (1:10): reproduction results vs original paper — INSERT OBSERVED CHART.
- Slide 7 (1:15): 500-example 1/5/10% extension — INSERT OBSERVED CHART.
- Slide 8 (0:40): findings, limitations, next steps.

DO NOT fill results with fabricated numbers. Published numbers can be shown only when explicitly labeled "DATE-LM published".

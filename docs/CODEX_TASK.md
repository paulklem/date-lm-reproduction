# Codex instructions for DATE-LM reproduction project

You are implementing a student research reproduction of Jiao et al., DATE-LM (NeurIPS 2025). Read:
1. `source_papers/original_paper_extracted.txt` (especially sec 4.2, 5.2, Appendix D.2 and D.7).
2. `source_papers/proposal.pdf` (the user's current approved plan).
3. `docs/IMPLEMENTATION_PLAN.md` and existing code/tests.
4. The upstream official repository `https://github.com/DataAttributionEval/DATE-LM` (clone into `upstream/DATE-LM`, pin commit).

Goals: reproduce Pythia-1B toxicity/bias homogeneous Grad_Dot, Grad_Sim, LESS using ToxicChat-Hom and XSTest-response-Hom, compare dataset-specific results from original Appendix D.7, then evaluate fixed-size 500 candidate subsets with 1%, 5%, 10% unsafe, 3 seeds, no retraining. Add Rep-Sim and Llama-3.2-1B only if resources allow.

IMPORTANT:
- Never claim a result is reproduced without running it. No fabricated outputs.
- Preserve exact train row ordering and held-out reference set. Validate all dataset counts.
- Original DATE-LM uses trapezoidal PR-AUC. Do not confuse with average precision.
- Real dataset/code may require corrections; isolate and document upstream patches, do not silently modify upstream semantics.
- Keep GPU use resource-aware: user's local RTX 2060 has 6GB VRAM; Google Colab availability/VRAM are variable and require live `nvidia-smi` check.
- Do not upload model weights or datasets into git; follow licenses.
- Commit in small reviewable stages, run tests, and maintain docs/project state.
- First deliver reproducible environment + data audit; then attribution smoke test; then full scoring; then extension; then report and slides.

Suggested subagents (if available): upstream audit, reproducibility/compute, evaluation tests, manuscript/slides. Coordinate changes to avoid conflicting file edits.

Start by reviewing project files, proposing a short task plan, running `pytest`, cloning/pinning upstream, and checking whether scoring path is compatible with chosen config. Do not start multi-hour GPU jobs without explicit resource budget.

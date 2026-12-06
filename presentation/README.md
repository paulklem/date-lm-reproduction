# Final presentation

- `DATE_LM_Presentation.pptx`: the presentation (12 slides, about 7 minutes), with final three-seed results.
- `SPEAKER_GUIDE.md`: a slide-by-slide speaking guide and likely questions with answers.
- `VALIDATION.md`: the source file for every number on the slides, and the checks that were run.
- `REPRODUCTION_INVESTIGATION.md`: why the reproduction matches or differs from DATE-LM's Table 11.
- `figures/slide_*.png`: slide-size figures re-plotted from the saved three-seed analysis CSVs.
  `figures/fig_ext_*.png` are byte-identical copies of the generated analysis figures (not used on slides).
- `build/`: run `cd build && npm install && npm run build` (Node.js ≥ 18). This runs `build_deck_final.js` and
  writes `../DATE_LM_Presentation.pptx`.

`build/build_deck.js` is an old, byte-identical copy of the preliminary script archived in
`historical_artifacts/presentation_2026-12-02_preliminary/`. It could not be replaced because Windows had it
locked, and `npm run build` no longer uses it. Once it is unlocked, it can be deleted, or overwritten with
`build_deck_final.js`.

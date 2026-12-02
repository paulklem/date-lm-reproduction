# Final presentation

- `DATE_LM_Presentation.pptx` — the presentation (12 slides, ≈ 8 minutes with speaker notes).
- `figures/` — the four extension figures used on slides 9–10, byte-identical copies of
  `extension/results/evaluation/seeds_5307/figures/*.png`.
- `build/` — the script that produces the deck: `cd build && npm install && npm run build`
  (Node.js ≥ 18; writes `../DATE_LM_Presentation.pptx`).

Every number on a slide comes from [`../docs/RESULTS.md`](../docs/RESULTS.md). Slides 9–10 are
labelled preliminary (one training seed). Slide 11, *Final results across seeds 5307, 5308, 5309*,
is deliberately marked **PENDING** and shows no numbers. When the multi-seed analysis exists, copy its
figures into `figures/` under new names, add them to slide 11 in `build/build_deck.js`, and rebuild.

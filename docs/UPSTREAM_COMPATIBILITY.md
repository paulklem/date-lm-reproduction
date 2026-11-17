# DATE-LM compatibility integration

Target source revision: `95c9a6db8edd4e450b3e9fe018413bbc4f50bb45`.

The three fixes live in `patches/date_lm_cli_compatibility.patch`. The patch has three narrowly scoped changes:

| Upstream issue | Local change | Effect |
| --- | --- | --- |
| `methods/dattri.py` parses `--config` but reads nonexistent `args.config_path`. | Load the config from `args.config`. | Makes the documented scoring CLI reach the existing `attribute(config)` call. |
| The scoring script serializes with `json.dump` but names the file `<method>.pt`. | Name the text JSON file `<method>.json`. | Corrects the output extension; serialization and score values stay the same. |
| The evaluator parses `--score_path` but passes a config without that property to `evaluate_application(config)`. | Copy `args.score_path` into `config.score_path` before dispatch. | Makes the configured score path available to the existing evaluator. |

No model forward/loss, dataset conversion, loader settings, gradient calculation, attribution method, reference aggregation, or metric computation is changed. The full workflow imports the official scoring function and serves it the revision-pinned dataset objects; its only scaling-mode intervention is a deterministic candidate subset while retaining the complete reference split.

The local patch was checked and applied against a fixture containing the exact upstream hunk context. The successful Colab smoke report predates this latest patch correction; `DATE_LM_Reproduction.ipynb` repeats `git apply --check` against the pinned live source and stops if it does not match.


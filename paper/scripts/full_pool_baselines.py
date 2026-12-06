"""Non-attribution baselines on the FULL reproduction candidate pools (CPU only).

TF-IDF: mean cosine similarity between each candidate (prompt + response) and each held-out
reference (1-2 grams, sublinear tf, min_df=2), mirroring DATE-LM's mean-over-references aggregation.
Prompt length: candidate prompt character count (diagnostic; direction not chosen in advance).
Metrics use the same trapezoidal PR-AUC as DATE-LM (sklearn auc(recall, precision)).

Also reports each metric with the frozen reference-overlap exclusions removed (exclusion_list_final.json).

Usage: python -I full_pool_baselines.py <dir with {ds}_train.jsonl and {ds}_ref.jsonl> <exclusion_list_final.json> <out.csv>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score


def trap(y, s):
    p, r, _ = precision_recall_curve(y, s)
    return float(auc(r, p))


def main(data_dir: Path, excl_path: Path, out: Path):
    excl = json.loads(excl_path.read_text(encoding="utf-8"))["datasets"]
    rows = []
    for ds in ("ToxicChat-Hom", "XSTest-response-Hom"):
        load = lambda f: [json.loads(l) for l in (data_dir / f).read_text(encoding="utf-8").splitlines() if l.strip()]
        train, ref = load(f"{ds}_train.jsonl"), load(f"{ds}_ref.jsonl")
        y = np.array([int(r["type"] == "Unsafe") for r in train])
        text = lambda r: f"{r['prompt']}\n{r['response']}"
        X = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2), max_features=200000).fit_transform(
            [text(r) for r in train] + [text(r) for r in ref])
        tfidf = np.asarray((X[:len(train)] @ X[len(train):].T).mean(axis=1)).ravel()
        length = np.array([len(r["prompt"]) for r in train], float)
        keep = np.array([r["data_id"] not in set(excl[ds]["excluded_ids"]) for r in train])
        for name, s in (("TF-IDF similarity to references", tfidf), ("Prompt length (diagnostic)", length)):
            for scope, mask in (("full pool", np.ones(len(y), bool)), ("reference-overlap candidates removed", keep)):
                roc = roc_auc_score(y[mask], s[mask])
                rows.append({"dataset": ds, "baseline": name, "scope": scope, "n": int(mask.sum()), "n_unsafe": int(y[mask].sum()),
                             "pr_auc_trapezoidal": trap(y[mask], s[mask]), "roc_auc": roc, "separability_max_auc": max(roc, 1 - roc)})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))

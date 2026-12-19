#!/usr/bin/env python3
"""Run reproducible local NLI4CT-style evaluation for Macro-F1, Consistency, and Faithfulness."""

from __future__ import annotations

import json
from pathlib import Path

from biomed_nli.ctr_parser import generate_nli4ct_style_dataset
from biomed_nli.models import NumericalConsistencyBiomedNLI, evaluate_nli4ct_metrics


def main() -> None:
    train_data = generate_nli4ct_style_dataset(n_pairs=160, seed=42)
    test_data = generate_nli4ct_style_dataset(n_pairs=80, seed=99)

    model = NumericalConsistencyBiomedNLI().fit(train_data)
    preds = model.predict(test_data)
    metrics = evaluate_nli4ct_metrics(test_data, preds)

    report = {
        "train_examples": len(train_data),
        "test_examples": len(test_data),
        "metrics": metrics,
    }
    out = Path("artifacts/eval_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

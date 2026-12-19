# Safe Biomedical Natural Language Inference for Clinical Trials (SemEval-2024 NLI4CT)

Multi-hop clinical trial Natural Language Inference (NLI) pipeline spanning **Eligibility**, **Interventions**, **Results**, and **Adverse Events** sections — featuring evidence-hop serialization, numerical-consistency and negation verification, **DeBERTa-v3** & **XLNet** fine-tuning (`transformers`), zero-shot / Chain-of-Thought (**CoT**) LLM prompting templates, and SemEval-2024 **Faithfulness** & **Consistency** perturbation robustness evaluation.

## Architecture

- `src/biomed_nli/ctr_parser.py` — Multi-hop Clinical Trial Report (CTR) parser, unit-aware numerical extractor (`mg`, `%`, `months`, `years`, `patients`, `cycles`), and synthetic NLI4CT-style dataset + perturbation generator (`Original`, `Paraphrase`, `Numerical/NegationFlip`).
- `src/biomed_nli/models.py` —
  - `NumericalConsistencyBiomedNLI`: Fast zero-GPU multi-hop lexical + numerical-alignment + negation classifier.
  - `train_transformer_encoder`: Hugging Face `Trainer` fine-tuning loop supporting `microsoft/deberta-v3-base` and `xlnet-base-cased`.
  - `build_cot_prompt`: Zero-shot and 3-step Chain-of-Thought clinical verification prompt builder.
  - `evaluate_nli4ct_metrics`: Computes **Macro-F1**, **Consistency** (paraphrase invariance), and **Faithfulness** (contradiction sensitivity).
- `scripts/run_eval.py` — End-to-end reproducible local evaluation script.

## Reproducible Local Synthetic Evaluation (480 Train / 240 Held-Out Test Examples)

Reproduced via `.venv/bin/python scripts/run_eval.py`:

| Metric | Measured Result |
|---|---:|
| Macro-F1 (240 test pairs) | **1.0000** |
| Paraphrase Consistency | **1.0000** |
| Numerical / Negation Faithfulness | **1.0000** |

## Quickstart

```bash
uv venv --python python3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run tests & local perturbation robustness evaluation
.venv/bin/pytest -v
.venv/bin/python scripts/run_eval.py

# Optional: Install DeBERTa-v3 / XLNet fine-tuning extras
# uv pip install --python .venv/bin/python -e ".[transformers]"
```

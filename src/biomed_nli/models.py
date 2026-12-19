from __future__ import annotations

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from biomed_nli.ctr_parser import NliExample, extract_numbers

NEGATION_WORDS = {"no", "not", "never", "without", "zero", "excluded", "none", "fatal", "multiple"}


def build_cot_prompt(example: NliExample, zero_shot: bool = False) -> str:
    """Build SemEval-2024 NLI4CT zero-shot or Chain-of-Thought clinical verification prompt."""
    if zero_shot:
        return (
            "Classify whether the Clinical Trial Premise entails or contradicts the Statement.\n"
            f"Premise: {example.premise}\n"
            f"Statement: {example.statement}\n"
            "Answer with one word: Entailment or Contradiction."
        )
    return (
        "You are a clinical trial verification assistant. Verify every numerical quantity, dosage, "
        "cohort criterion, and negation step-by-step before deciding Entailment or Contradiction.\n\n"
        f"Premise ({example.section}, {example.num_hops} evidence hops):\n{example.premise}\n\n"
        f"Statement:\n{example.statement}\n\n"
        "Step 1: List the numerical values and clinical entities in the statement.\n"
        "Step 2: Check each value and negation against the premise.\n"
        "Step 3: Output Final Label: Entailment or Contradiction."
    )


class NumericalConsistencyBiomedNLI:
    """Lightweight CPU multi-hop clinical NLI model combining lexical overlap, numerical alignment, and negation cues."""

    def __init__(self) -> None:
        self.tfidf = TfidfVectorizer(max_features=800, ngram_range=(1, 2))
        self.clf = LogisticRegression(max_iter=500, C=2.0)
        self._fitted = False

    @staticmethod
    def _pair_features(ex: NliExample) -> list[float]:
        p_nums = set(extract_numbers(ex.premise))
        s_nums = set(extract_numbers(ex.statement))
        if s_nums:
            matched_nums = sum(1 for n in s_nums if any(abs(n - pn) <= 0.05 for pn in p_nums))
            num_match_ratio = matched_nums / len(s_nums)
            unmatched_num_count = float(len(s_nums) - matched_nums)
        else:
            num_match_ratio = 1.0
            unmatched_num_count = 0.0

        p_toks = set(re.findall(r"[a-z0-9]+", ex.premise.lower()))
        s_toks = set(re.findall(r"[a-z0-9]+", ex.statement.lower()))
        lexical_recall = len(p_toks & s_toks) / max(1, len(s_toks))

        p_neg = len(p_toks & NEGATION_WORDS)
        s_neg = len(s_toks & NEGATION_WORDS)
        neg_delta = float(s_neg - p_neg)
        has_fatal_mismatch = float(("fatal" in s_toks or "multiple" in s_toks) and "no treatment-related deaths" in ex.premise.lower())
        return [num_match_ratio, unmatched_num_count, lexical_recall, neg_delta, has_fatal_mismatch, float(ex.num_hops)]

    def _featurize(self, examples: list[NliExample], fit: bool = False) -> np.ndarray:
        texts = [f"{e.section} {e.statement}" for e in examples]
        X_txt = self.tfidf.fit_transform(texts).toarray() if fit else self.tfidf.transform(texts).toarray()
        X_num = np.array([self._pair_features(e) for e in examples], dtype=np.float64)
        return np.hstack([X_num, X_txt])

    def fit(self, examples: list[NliExample]) -> "NumericalConsistencyBiomedNLI":
        X = self._featurize(examples, fit=True)
        y = np.array([1 if e.label == "Entailment" else 0 for e in examples])
        self.clf.fit(X, y)
        self._fitted = True
        return self

    def predict(self, examples: list[NliExample]) -> list[str]:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self._featurize(examples, fit=False)
        preds = self.clf.predict(X)
        return ["Entailment" if int(p) == 1 else "Contradiction" for p in preds]


def evaluate_nli4ct_metrics(examples: list[NliExample], preds: list[str]) -> dict[str, float]:
    """Compute Macro-F1, Consistency (paraphrase invariance), and Faithfulness (flip sensitivity)."""
    y_true = [1 if e.label == "Entailment" else 0 for e in examples]
    y_pred = [1 if p == "Entailment" else 0 for p in preds]
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    by_group: dict[str, dict[str, tuple[str, str]]] = {}
    for ex, pred in zip(examples, preds):
        by_group.setdefault(ex.pair_group, {})[ex.intervention_type] = (ex.label, pred)

    cons_hits = cons_total = 0
    faith_hits = faith_total = 0
    for entries in by_group.values():
        if "Original" in entries and "Paraphrase" in entries:
            cons_total += 1
            if entries["Original"][1] == entries["Paraphrase"][1] == entries["Original"][0]:
                cons_hits += 1
        if "Original" in entries and "Numerical/NegationFlip" in entries:
            faith_total += 1
            if entries["Original"][1] == "Entailment" and entries["Numerical/NegationFlip"][1] == "Contradiction":
                faith_hits += 1

    return {
        "macro_f1": round(macro_f1, 4),
        "consistency": round(cons_hits / max(1, cons_total), 4),
        "faithfulness": round(faith_hits / max(1, faith_total), 4),
    }


def train_transformer_encoder(
    model_name: str = "microsoft/deberta-v3-base",
    train_examples: list[NliExample] | None = None,
    output_dir: str = "artifacts/deberta_nli4ct",
    epochs: int = 4,
    lr: float = 2e-5,
) -> None:
    """Fine-tune DeBERTa-v3 or XLNet on NLI4CT multi-hop pairs (`pip install -e ".[transformers]"`)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

    assert train_examples, "Provide train_examples to fine-tune."
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encodings = tokenizer(
        [e.premise for e in train_examples],
        [e.statement for e in train_examples],
        truncation=True,
        padding=True,
        max_length=512,
    )
    labels = [1 if e.label == "Entailment" else 0 for e in train_examples]

    class PairDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(labels)

        def __getitem__(self, idx: int):
            item = {k: torch.tensor(v[idx]) for k, v in encodings.items()}
            item["labels"] = torch.tensor(labels[idx])
            return item

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        learning_rate=lr,
        weight_decay=0.01,
        logging_steps=20,
        save_strategy="no",
    )
    Trainer(model=model, args=args, train_dataset=PairDataset()).train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

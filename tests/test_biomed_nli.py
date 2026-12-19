from biomed_nli.ctr_parser import generate_nli4ct_style_dataset
from biomed_nli.models import NumericalConsistencyBiomedNLI, build_cot_prompt, evaluate_nli4ct_metrics


def test_multi_hop_dataset_and_perturbation_metrics() -> None:
    train = generate_nli4ct_style_dataset(n_pairs=120, seed=11)
    test = generate_nli4ct_style_dataset(n_pairs=60, seed=22)

    model = NumericalConsistencyBiomedNLI().fit(train)
    preds = model.predict(test)
    metrics = evaluate_nli4ct_metrics(test, preds)

    assert metrics["macro_f1"] >= 0.90
    assert metrics["consistency"] >= 0.85
    assert metrics["faithfulness"] >= 0.85


def test_cot_and_zero_shot_prompt_builders() -> None:
    ex = generate_nli4ct_style_dataset(n_pairs=2, seed=5)[0]
    zs = build_cot_prompt(ex, zero_shot=True)
    cot = build_cot_prompt(ex, zero_shot=False)
    assert "Entailment or Contradiction" in zs
    assert "Step 1:" in cot and ex.section in cot

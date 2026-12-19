from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

SectionName = Literal["Eligibility", "Interventions", "Results", "Adverse Events"]
Label = Literal["Entailment", "Contradiction"]

SECTIONS: tuple[SectionName, ...] = ("Eligibility", "Interventions", "Results", "Adverse Events")
NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|%|months?|years?|patients?|cycles?)?\b", re.IGNORECASE)


@dataclass
class ClinicalTrialReport:
    trial_id: str
    sections: dict[SectionName, list[str]]

    def serialize_hops(self, section: SectionName, hop_indices: list[int]) -> str:
        lines = self.sections.get(section, [])
        chosen = [lines[i] for i in hop_indices if 0 <= i < len(lines)]
        return f"[{self.trial_id} | {section}] " + " ".join(chosen)


@dataclass
class NliExample:
    example_id: str
    section: SectionName
    statement: str
    premise: str
    num_hops: int
    label: Label
    intervention_type: str = "Original"
    pair_group: str = ""


def extract_numbers(text: str) -> list[float]:
    return [float(m.group(1)) for m in NUM_RE.finditer(text)]


def generate_nli4ct_style_dataset(n_pairs: int = 180, seed: int = 42) -> list[NliExample]:
    """Generate realistic multi-hop clinical trial entailment/contradiction pairs with perturbation variants."""
    rng = np.random.default_rng(seed)
    drugs = ["Paclitaxel", "Pembrolizumab", "Tamoxifen", "Trastuzumab", "Carboplatin", "Olaparib"]
    cohorts = ["HER2-positive breast cancer", "triple-negative breast cancer", "stage III NSCLC", "metastatic melanoma"]
    ae_terms = ["grade 3 neutropenia", "severe fatigue", "peripheral neuropathy", "febrile neutropenia"]

    examples: list[NliExample] = []
    for i in range(n_pairs):
        trial_id = f"NCT{100000 + i}"
        drug = str(rng.choice(drugs))
        cohort = str(rng.choice(cohorts))
        ae = str(rng.choice(ae_terms))
        min_age = int(rng.integers(18, 45))
        dose_mg = int(rng.choice([50, 75, 100, 150, 200, 250]))
        n_patients = int(rng.integers(40, 260))
        orr_pct = int(rng.integers(22, 74))
        ae_pct = int(rng.integers(6, 38))
        section = SECTIONS[i % len(SECTIONS)]

        ctr = ClinicalTrialReport(
            trial_id=trial_id,
            sections={
                "Eligibility": [
                    f"Inclusion: patients aged at least {min_age} years with histologically confirmed {cohort}.",
                    "Inclusion: ECOG performance status 0 or 1 and adequate organ function.",
                    f"Exclusion: prior treatment with {drug} within 6 months of enrollment.",
                ],
                "Interventions": [
                    f"Cohort A received oral {drug} at {dose_mg} mg once daily in 21-day cycles.",
                    f"Total enrolled population in Cohort A was {n_patients} patients.",
                    "Dose reduction by 25% was permitted for grade 3 hematologic toxicity.",
                ],
                "Results": [
                    f"Among {n_patients} evaluable patients treated with {drug}, objective response rate was {orr_pct}%.",
                    f"Median progression-free survival reached {round(orr_pct / 5.5, 1)} months.",
                    "Response assessments followed RECIST v1.1 criteria every 6 weeks.",
                ],
                "Adverse Events": [
                    f"Treatment-related {ae} occurred in {ae_pct}% of the {n_patients} patients receiving {drug}.",
                    "No treatment-related deaths were observed during the primary follow-up window.",
                    f"Discontinuation due to adverse events occurred in {max(2, ae_pct // 3)}% of participants.",
                ],
            },
        )

        hops = [0, 1, 2] if (i % 2 == 0) else [0, 1]
        premise = ctr.serialize_hops(section, hops)

        if section == "Eligibility":
            ent_stmt = f"Patients aged at least {min_age} years with {cohort} and no recent {drug} therapy are eligible."
            con_stmt = f"Patients under {min_age} years with prior {drug} therapy within 6 months are strictly excluded from {cohort} only if age exceeds {min_age + 25} years."
            para_stmt = f"Eligible {cohort} participants must be {min_age} years or older without {drug} exposure in the prior 6 months."
        elif section == "Interventions":
            ent_stmt = f"Cohort A enrolled {n_patients} patients who received {drug} at {dose_mg} mg daily."
            con_stmt = f"Cohort A enrolled {n_patients + 60} patients receiving {drug} at {dose_mg + 75} mg daily without dose adjustments."
            para_stmt = f"A total of {n_patients} participants in Cohort A were administered {dose_mg} mg of {drug}."
        elif section == "Results":
            ent_stmt = f"The {drug} arm of {n_patients} patients achieved an objective response rate of {orr_pct}%."
            con_stmt = f"The {drug} arm of {n_patients} patients reported an objective response rate of {min(98, orr_pct + 24)}%."
            para_stmt = f"In the primary trial results, {orr_pct}% of the {n_patients} evaluable {drug} patients achieved an objective response."
        else:
            ent_stmt = f"Treatment-related {ae} was recorded in {ae_pct}% of {drug} patients with zero treatment-related deaths."
            con_stmt = f"Treatment-related {ae} occurred in {ae_pct + 25}% of {drug} patients with multiple fatal events."
            para_stmt = f"Among patients on {drug}, {ae_pct}% experienced {ae} and no fatal treatment-related events occurred."

        group_id = f"grp-{i:04d}"
        examples.append(NliExample(f"ex-{i:04d}-ent", section, ent_stmt, premise, len(hops), "Entailment", "Original", group_id))
        examples.append(NliExample(f"ex-{i:04d}-con", section, con_stmt, premise, len(hops), "Contradiction", "Numerical/NegationFlip", group_id))
        examples.append(NliExample(f"ex-{i:04d}-para", section, para_stmt, premise, len(hops), "Entailment", "Paraphrase", group_id))

    return examples

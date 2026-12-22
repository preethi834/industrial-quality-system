"""Smart questions (step 8a): cause-symptom Bayesian network and expected information gain."""

from iqs_diagnosis.bayes.eig import (
    QuestionScore,
    entropy_bits,
    mutual_information,
    rank_questions,
    score_question,
)
from iqs_diagnosis.bayes.network import CauseSymptomNetwork, Evidence, fit_network

__all__ = [
    "CauseSymptomNetwork",
    "Evidence",
    "QuestionScore",
    "entropy_bits",
    "fit_network",
    "mutual_information",
    "rank_questions",
    "score_question",
]

"""Inference helpers for the locally stored SpeechBrain ECAPA-TDNN accent model."""
from __future__ import annotations

import re
from functools import lru_cache
from math import exp, isfinite
from pathlib import Path

from common.exceptions import AccentModelError
from resources.accent_definitions import ACCENT_CATEGORIES

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
MODEL_LABEL_MAP = {
    "england": "British",
    "us": "American",
    "canada": "Canadian",
    "australia": "Australian",
    "indian": "Indian",
    "scotland": "Scottish",
    "ireland": "Irish",
    "african": "African",
    "malaysia": "Malaysian",
    "newzealand": "New Zealand",
    "southatlandtic": "South Atlantic",
    "bermuda": "Bermudan",
    "philippines": "Philippine",
    "hongkong": "Hong Kong",
    "wales": "Welsh",
    "singapore": "Singaporean",
}
LABEL_PATTERN = re.compile(r"""^\s*['"]([^'"]+)['"]\s*=>\s*(\d+)\s*$""")
MODEL_FILES = ("hyperparams.yaml", "label_encoder.ckpt", "embedding_model.ckpt", "classifier.ckpt")
COSINE_SCORE_SCALE = 10.0


def _cosine_scores_to_probabilities(raw_scores: list[float]) -> list[float]:
    if not raw_scores or any(not isfinite(score) for score in raw_scores):
        raise AccentModelError("The accent model returned invalid cosine scores.")

    peak = max(raw_scores)
    weights = [exp((score - peak) * COSINE_SCORE_SCALE) for score in raw_scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def _read_labels(path: Path) -> list[str]:
    indexed_labels: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LABEL_PATTERN.fullmatch(line)
        if match:
            label, index = match.group(1).strip().lower(), int(match.group(2))
            if label != "starting_index":
                indexed_labels[index] = label
    if not indexed_labels or sorted(indexed_labels) != list(range(len(indexed_labels))):
        raise AccentModelError(f"The accent model label encoder is invalid: {path}")
    return [indexed_labels[index] for index in range(len(indexed_labels))]


@lru_cache(maxsize=1)
def _load_model(model_dir: str):
    directory = Path(model_dir)
    missing = [name for name in MODEL_FILES if not (directory / name).is_file()]
    if missing:
        raise AccentModelError(
            f"Accent model files are missing from {directory}: {', '.join(missing)}."
        )

    try:
        from speechbrain.inference.classifiers import EncoderClassifier
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy
    except ImportError as exc:
        raise AccentModelError(
            "The local accent model needs SpeechBrain, PyTorch, and torchaudio. "
            "Install the project requirements and try again."
        ) from exc

    local_path = str(directory.resolve()).replace("\\", "/")
    try:
        return EncoderClassifier.from_hparams(
            source=local_path,
            hparams_file="hyperparams.yaml",
            overrides={"pretrained_path": local_path},
            local_strategy=LocalStrategy.NO_LINK,
            fetch_config=FetchConfig(allow_network=False),
            run_opts={"device": "cpu"},
        )
    except Exception as exc:
        raise AccentModelError(
            f"Could not load the local ECAPA-TDNN accent model from {directory}: {exc}"
        ) from exc


def _aggregate_probabilities(labels: list[str], probabilities: list[float]) -> dict[str, float]:
    if len(labels) != len(probabilities) or not labels:
        raise AccentModelError("The accent model returned an invalid number of class scores.")

    scores = {accent: 0.0 for accent in ACCENT_CATEGORIES}
    for label, probability in zip(labels, probabilities):
        accent = MODEL_LABEL_MAP.get(label.strip().lower(), "Other")
        scores[accent] += max(0.0, float(probability))

    total = sum(scores.values())
    if total <= 0:
        raise AccentModelError("The accent model returned no usable class probabilities.")
    scores = {accent: round(score / total, 6) for accent, score in scores.items()}
    top = max(scores, key=scores.get)
    scores[top] = round(scores[top] + 1 - sum(scores.values()), 6)
    return scores


def predict_accent(audio_path: Path | str, model_dir: Path | str = MODEL_DIR) -> tuple[str, float, dict[str, float], dict[str, float]]:
    """Run the local audio classifier and return its mapped and native-class probabilities."""
    directory = Path(model_dir).resolve()
    classifier = _load_model(str(directory))

    try:
        labels = _read_labels(directory / "label_encoder.ckpt")
        classifier.hparams.label_encoder.expect_len(len(labels))
        import torch

        with torch.inference_mode():
            raw_scores, _, _, _ = classifier.classify_file(Path(audio_path).resolve().as_posix())
            cosine_scores = raw_scores.reshape(-1).cpu().tolist()
            probabilities = _cosine_scores_to_probabilities(cosine_scores)
    except AccentModelError:
        raise
    except (OSError, UnicodeError) as exc:
        raise AccentModelError(f"Could not read the local accent model labels: {exc}") from exc
    except Exception as exc:
        raise AccentModelError(f"Accent inference failed for the audio: {exc}") from exc

    if len(probabilities) != len(labels):
        raise AccentModelError(
            f"The model returned {len(probabilities)} scores for {len(labels)} accent labels."
        )
    model_scores = {
        label: round(float(probability), 6)
        for label, probability in zip(labels, probabilities)
    }
    scores = _aggregate_probabilities(labels, probabilities)
    predicted = max(scores, key=scores.get)
    return predicted, scores[predicted], scores, model_scores

"""Evaluate a validation-selected model or a baseline on PTB-XL.

Per-class thresholds are chosen to maximize F1 on validation and then applied
unchanged to the test split. Metrics go to --output, and the raw
validation and test scores go to the .npz file beside it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from offbeat.data import LABELS, SAMPLES, SAMPLE_RATE
from offbeat.metrics import evaluate, ranking_metrics, thresholds_for_f1
from offbeat.models import ECGClassifier
from offbeat.train import get_device, load_split, loader, normalization, predict, positive_integer


def waveform_features(signals):
    """
    Per-lead mean, standard deviation, peak-to-peak range, and log band powers.
    Seven features for each of the 12 leads.
    """
    bands = ((0.5, 4), (4, 8), (8, 15), (15, 40))
    frequencies = np.fft.rfftfreq(signals.shape[-1], 1 / SAMPLE_RATE)
    features = []

    # Iterate over chunks of 256 records
    for x in np.array_split(signals, max(1, (len(signals) + 255) // 256)):
        # Power spectrum, summed over each band's frequency bins
        power = np.abs(np.fft.rfft(x, axis=-1)) ** 2 / x.shape[-1] ** 2
        band_powers = [np.log1p(power[..., (frequencies >= lo) & (frequencies < hi)].sum(-1))
                       for lo, hi in bands]
        features.append(np.concatenate([x.mean(-1), x.std(-1), np.ptp(x, axis=-1), *band_powers], 1))

    return np.concatenate(features)


def examples(labels, scores, thresholds, ecg_ids):
    """First record by ECG ID with a fully correct label set, and first with any error."""
    predicted = scores >= thresholds
    exact = (predicted == labels).all(1)
    result = {}

    for name, mask in (("success", exact), ("failure", ~exact)):
        indices = np.flatnonzero(mask)

        if len(indices) == 0:
            result[name] = None
            continue

        index = indices[np.argmin(ecg_ids[indices])]
        result[name] = {
            "ecg_id": int(ecg_ids[index]),
            "actual": [label for label, positive in zip(LABELS, labels[index]) if positive],
            "predicted": [label for label, positive in zip(LABELS, predicted[index]) if positive],
            "scores": dict(zip(LABELS, scores[index].tolist())),
        }

    return result


def subgroups(meta, scores, thresholds):
    age, sex = meta["ages"], meta["sexes"]

    # Male is 0, Female is 1 for sex
    groups = {"male": sex == 0, "female": sex == 1, "under_18": age < 18,
              "18_to_49": (age >= 18) & (age < 50),
              "50_to_69": (age >= 50) & (age < 70), "70_plus": age >= 70}

    if "noise_flags" in meta:
        flags = meta["noise_flags"]
        groups.update(noise_flag=flags, no_noise_flag=~flags)

    return {group: evaluate(meta["labels"][mask], scores[mask], thresholds)
            for group, mask in groups.items() if mask.any()}


def patient_interval(meta, scores, draws, comparison=None):
    """
    Percentile 95% interval of test macro-AUROC over patient-level resamples.

    Draws that miss a class are skipped. With comparison scores, the interval
    of the paired difference on the same draws is returned as well.
    """

    # Group record indices into one block per patient.
    _, index = np.unique(meta["patients"], return_inverse=True)
    order = index.argsort()
    blocks = np.split(order, np.flatnonzero(np.diff(index[order])) + 1)
    rng = np.random.default_rng(413)
    aucs = []
    differences = []

    for _ in range(draws):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        result = ranking_metrics(meta["labels"][rows], scores[rows])

        if result["classes_with_auroc"] == len(LABELS):
            aucs.append(result["macro_auroc"])
            if comparison is not None:
                other = ranking_metrics(meta["labels"][rows], comparison[rows])
                differences.append(result["macro_auroc"] - other["macro_auroc"])

    interval = {"draws": len(aucs), "percentile_95": np.percentile(aucs, (2.5, 97.5)).tolist()
                if aucs else None}

    if differences:
        interval["paired_difference_95"] = np.percentile(differences, (2.5, 97.5)).tolist()

    return interval


def load_model(checkpoint, device):
    """Loads a model checkpoint file"""
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = ECGClassifier(**state["model"]).to(device)
    model.load_state_dict(state["weights"])

    return model, state


def run(args):
    if args.samples != SAMPLES and not args.checkpoint:
        raise ValueError("Short-input experiments require a checkpoint")

    val_x, val_meta = load_split(args.data, "validation")
    test_x, test_meta = load_split(args.data, "test")
    batch = args.batch_size
    device = get_device(args.device, args.threads)

    if args.checkpoint:
        model, state = load_model(args.checkpoint, device)
        norm = normalization(args.data, device)

        # Validation is always scored on complete records, so short-input runs reuse
        # the full-length thresholds.
        val_scores, _ = predict(model, loader(val_x, val_meta, batch), norm, device)
        test_scores, _ = predict(model, loader(test_x, test_meta, batch),
                                 norm, device, samples=args.samples)
        config = state["model"] | {"epoch": state["epoch"],
                                   "checkpoint": str(args.checkpoint)}
    else:
        train_x, train_meta = load_split(args.data, "train")
    
        if args.baseline == "prevalence":
            # Every record gets the training prevalence of each class.
            prior = train_meta["labels"].mean(0)
            val_scores = np.broadcast_to(prior, (len(val_x), len(LABELS)))
            test_scores = np.broadcast_to(prior, (len(test_x), len(LABELS)))
            config = {"model": "prevalence"}
        else:
            x = waveform_features(train_x)
            val_features = waveform_features(val_x)
            # Choose the inverse regularization strength C on validation macro-AUROC.
            best_auc = -np.inf
            trials = {}

            for c in (0.01, 0.1, 1.0, 10.0):
                clf = make_pipeline(StandardScaler(), OneVsRestClassifier(
                    LogisticRegression(C=c, max_iter=1000)))
                clf.fit(x, train_meta["labels"])
                scores = clf.predict_proba(val_features)
                auc = ranking_metrics(val_meta["labels"], scores)["macro_auroc"]
                trials[c] = auc

                if auc > best_auc:
                    best_auc, best_c, best_model, val_scores = auc, c, clf, scores

            test_scores = best_model.predict_proba(waveform_features(test_x))
            config = {"model": "logistic", "C": best_c, "validation_search": trials}

    thresholds = thresholds_for_f1(val_meta["labels"], val_scores)
    result = {
        "configuration": config, "samples": args.samples,
        "thresholds": dict(zip(LABELS, thresholds)),
        "validation": evaluate(val_meta["labels"], val_scores, thresholds),
        "test": evaluate(test_meta["labels"], test_scores, thresholds),
        "examples": examples(test_meta["labels"], test_scores, thresholds, test_meta["ecg_ids"]),
        "subgroups": subgroups(test_meta, test_scores, thresholds),
    }

    if args.bootstrap:
        comparison = None

        if args.compare_checkpoint:
            other, _ = load_model(args.compare_checkpoint, device)
            comparison, _ = predict(other, loader(test_x, test_meta, batch),
                                    norm, device, samples=args.samples)
            result["comparison_checkpoint"] = str(args.compare_checkpoint)

        result["patient_bootstrap"] = patient_interval(
            test_meta, test_scores, args.bootstrap, comparison
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Raw scores let later analyses (seed averages, paired bootstrap) skip inference.
    np.savez(args.output.with_suffix(".npz"), validation=np.asarray(val_scores, dtype=np.float32),
             test=np.asarray(test_scores, dtype=np.float32), thresholds=np.asarray(thresholds),
             validation_ecg_ids=val_meta["ecg_ids"], test_ecg_ids=test_meta["ecg_ids"])

    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(config, "test macro-AUROC", result["test"]["macro_auroc"], flush=True)

    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--baseline", choices=("prevalence", "logistic"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--samples", type=int, choices=(250, 500, SAMPLES), default=SAMPLES)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--threads", type=positive_integer, default=4)
    parser.add_argument("--batch-size", type=positive_integer, default=64)
    parser.add_argument("--bootstrap", type=int, default=0)
    parser.add_argument("--compare-checkpoint", type=Path)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    if args.compare_checkpoint and not (args.checkpoint and args.bootstrap):
        parser.error("--compare-checkpoint requires --checkpoint and a positive --bootstrap")
    return args


if __name__ == "__main__":
    run(parse_args())

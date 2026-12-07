"""Extract and plot the Transformer's CLS attention over time for test ECGs.

Token ``i`` summarizes input samples starting at ``8 * i`` (the stem has stride 8)
with a 31-sample receptive field. Two summaries are saved for each record:

* ``cls``: the CLS query's attention to every signal token, per layer and head.
* ``rollout``: attention rollout (Abnar and Zuidema, 2020). Head-averaged attention
  of each layer is mixed with the identity to account for residual connections,
  renormalized, and multiplied across layers. The CLS row gives the share of the
  final CLS representation traced back to each token.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from offbeat.data import LABELS
from offbeat.evaluate import load_model
from offbeat.figures import attention as plot_attention
from offbeat.train import get_device, load_split, loader, normalization, predict, transform


@torch.inference_mode()
def cls_attention(model, signals, norm, device):
    """Return scores, per-layer/head CLS attention and rollout for raw signals (mV)."""
    model.eval()
    logits, attention = model(transform(torch.as_tensor(signals, device=device), norm),
                              return_attention=True)
    attention = attention.float().cpu()                      # (layers, batch, heads, 1+N, 1+N)
    mean = attention.mean(2)                                 # (layers, batch, 1+N, 1+N)
    identity = torch.eye(mean.shape[-1])
    rollout = identity.expand_as(mean[0]).clone()
    for layer in mean:
        # Half attention, half identity for the residual path, rows renormalized.
        mixed = 0.5 * layer + 0.5 * identity
        mixed = mixed / mixed.sum(-1, keepdim=True)
        rollout = mixed @ rollout
    cls = attention[:, :, :, 0, 1:].permute(1, 0, 2, 3)      # (batch, layers, heads, N)
    # CLS row over signal tokens only, rescaled to sum to one.
    roll = rollout[:, 0, 1:]
    roll = roll / roll.sum(-1, keepdim=True)
    return logits.sigmoid().cpu().numpy(), cls.numpy(), roll.numpy()


def choose_examples(meta, scores, per_class):
    """Pick the most confident true-positive single-label test records per class."""
    labels = meta["labels"]
    single = labels.sum(1) == 1
    chosen = []
    for k in range(len(LABELS)):
        candidates = np.flatnonzero(single & (labels[:, k] == 1))
        order = candidates[np.argsort(-scores[candidates, k], kind="stable")]
        chosen.extend(order[:per_class].tolist())
    return chosen


def run(args):
    device = get_device(args.device, args.threads)
    model, _ = load_model(args.checkpoint, device)
    if model.model != "transformer":
        raise ValueError("Attention maps require a Transformer checkpoint")
    norm = normalization(args.data, device)
    test_x, test_meta = load_split(args.data, "test")
    if args.ecg_ids:
        lookup = {int(e): i for i, e in enumerate(test_meta["ecg_ids"])}
        missing = [e for e in args.ecg_ids if e not in lookup]
        if missing:
            raise ValueError(f"ECG IDs not in the test split: {missing}")
        indices = [lookup[e] for e in args.ecg_ids]
    else:
        scores, _ = predict(model, loader(test_x, test_meta, 64), norm, device)
        indices = choose_examples(test_meta, scores, args.per_class)
    signals = np.asarray(test_x[indices])
    scores, cls, rollout = cls_attention(model, signals, norm, device)
    thresholds = np.asarray(args.thresholds) if args.thresholds else np.full(len(LABELS), 0.5)
    ecg_ids = test_meta["ecg_ids"][indices]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, ecg_ids=ecg_ids, scores=scores, cls=cls, rollout=rollout,
             labels=test_meta["labels"][indices], thresholds=thresholds)
    if args.figure:
        plot_attention(args.output, args.data, args.figure)
    return ecg_ids


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--ecg-ids", type=int, nargs="*")
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument("--thresholds", type=float, nargs=5,
                        help="Validation thresholds in label order (default 0.5)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--threads", type=int, default=4)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

"""Train a neural classifier and select its checkpoint on validation AUROC."""
import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from offbeat.data import LABELS, SAMPLE_RATE, SAMPLES
from offbeat.metrics import ranking_metrics
from offbeat.models import ECGClassifier

AUGMENTATIONS = ("crop", "scale", "noise", "wander")
MIN_CROP = 250  # 2.5 s at 100 Hz
# Crop lengths lie on a 0.1 s grid (250, 260, ..., 1000). A small set of shapes lets
# accelerator kernels be compiled once and reused instead of once per batch.
CROP_STEP = 10
# Noise and wander maxima in millivolts. Each record draws its noise SD and wander
# amplitude uniformly from zero up to these values. transform() divides them by
# each lead's SD so they are added in standardized units.
NOISE_MV = 0.05
WANDER_MV = 0.3


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------

def load_split(data, split):
    # Copy-on-write memory map: records load on demand, and torch.from_numpy gets a
    # writable array without copying the split.
    signals = np.load(data / f"{split}_signals.npy", mmap_mode="c")
    with np.load(data / f"{split}_metadata.npz") as source:
        metadata = dict(source)
    return signals, metadata


def loader(signals, metadata, batch_size, shuffle=False, indices=None):
    dataset = TensorDataset(torch.from_numpy(signals), torch.from_numpy(metadata["labels"]))
    if indices is not None:
        dataset = Subset(dataset, indices.tolist())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def normalization(data, device):
    with np.load(data / "normalization.npz") as stats:
        # Shaped (1, 12, 1) to broadcast over batch and time.
        return tuple(torch.as_tensor(stats[key], device=device)[None, :, None]
                     for key in ("mean", "std"))


def patient_subset(metadata, fraction, seed):
    """Indices of a label-stratified random subset of whole training patients.

    Patients are grouped by the set of superclasses across all of their records, and
    the same fraction of patients is drawn from every group (at least one per
    group), so class balance is kept and no patient is split. The draw depends only
    on ``seed``.
    """
    if not 0 < fraction <= 1:
        raise ValueError("The training fraction must be in (0, 1]")
    if fraction == 1:
        return np.arange(len(metadata["labels"]))
    records = defaultdict(list)
    for index, patient in enumerate(metadata["patients"]):
        records[int(patient)].append(index)
    strata = defaultdict(list)
    for patient, indices in sorted(records.items()):
        signature = tuple(metadata["labels"][indices].max(0).astype(int))
        strata[signature].append(patient)
    rng = np.random.default_rng(seed)
    chosen = []
    for signature in sorted(strata):
        patients = strata[signature]
        count = max(1, round(fraction * len(patients)))
        chosen.extend(rng.choice(patients, size=count, replace=False).tolist())
    return np.sort(np.concatenate([records[patient] for patient in chosen]))


# -----------------------------------------------------------------------------
# Augmentation
# -----------------------------------------------------------------------------

def crop_length(maximum):
    """Uniform length on the crop grid from MIN_CROP to ``maximum`` samples."""
    return MIN_CROP + CROP_STEP * random.randint(0, (maximum - MIN_CROP) // CROP_STEP)


def transform(x, norm, augmentation=(), noise_mv=NOISE_MV, wander_mv=WANDER_MV):
    """Standardize raw signals (mV) per lead, then apply the named augmentations."""
    x = (x - norm[0]) / norm[1]
    if "crop" in augmentation:
        # One length for the whole batch so it stays a single tensor, and a random
        # start for each ECG. All leads of a record share the same window.
        duration = crop_length(x.shape[-1])
        starts = torch.randint(x.shape[-1] - duration + 1, (len(x), 1), device=x.device)
        indices = starts + torch.arange(duration, device=x.device)
        x = x.gather(2, indices[:, None, :].expand(-1, x.shape[1], -1))
    shape = (len(x), 1, 1)  # One draw per record, shared across leads and time.
    if "scale" in augmentation:
        x = x * (0.9 + 0.2 * torch.rand(shape, device=x.device))  # U(0.9, 1.1)
    if "noise" in augmentation:
        sigma = noise_mv * torch.rand(shape, device=x.device)
        x = x + sigma * torch.randn_like(x) / norm[1]
    if "wander" in augmentation:
        # Baseline wander: a 0.1-0.5 Hz sinusoid with a random phase for each lead.
        t = torch.arange(x.shape[-1], device=x.device) / SAMPLE_RATE
        amplitude = wander_mv * torch.rand(shape, device=x.device)
        frequency = 0.1 + 0.4 * torch.rand(shape, device=x.device)
        phase = 2 * math.pi * torch.rand((len(x), x.shape[1], 1), device=x.device)
        x = x + amplitude * torch.sin(2 * math.pi * frequency * t + phase) / norm[1]
    return x


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------

@torch.inference_mode()
def predict(model, batches, norm, device, loss=None, samples=None):
    """Return sigmoid scores and the mean loss per record (0 without ``loss``).

    With ``samples`` set, each record is cut to its central ``samples`` samples.
    """
    model.eval()
    all_scores = []
    total = 0.0
    for x, y in batches:
        if samples is not None:
            start = (x.shape[-1] - samples) // 2
            x = x[..., start:start + samples]
        logits = model(transform(x.to(device), norm))
        all_scores.append(logits.sigmoid().cpu().numpy())
        if loss is not None:
            total += loss(logits, y.to(device)).item() * len(x)
    return np.concatenate(all_scores), total / len(batches.dataset)


def get_device(name, threads):
    torch.set_num_threads(threads)
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Also seeds CUDA and MPS generators.


def train(args):
    """Train one model and keep the checkpoint with the best validation macro-AUROC.

    Writes ``config.json``, ``history.csv`` (one row per epoch), ``best.pt`` and,
    once training ends, ``summary.json`` to ``args.run``.
    """
    seed_everything(args.seed)
    started = time.time()
    device = get_device(args.device, args.threads)
    train_signals, train_meta = load_split(args.data, "train")
    val_signals, val_meta = load_split(args.data, "validation")
    subset = patient_subset(train_meta, args.train_fraction, args.fraction_seed)
    labels = train_meta["labels"][subset]
    batches = loader(train_signals, train_meta, args.batch_size, shuffle=True,
                     indices=None if args.train_fraction == 1 else subset)
    val_batches = loader(val_signals, val_meta, args.batch_size)
    norm = normalization(args.data, device)
    positives = labels.sum(0)
    if (positives == 0).any():
        raise ValueError("All labels need at least one positive example in training")
    # pos_weight = negatives / positives, so each class's positives and negatives
    # carry equal total weight in the BCE loss.
    weights = torch.as_tensor((len(labels) - positives) / positives, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights)
    model_config = {key: getattr(args, key) for key in ("model", "width", "layers", "dropout")}
    model = ECGClassifier(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Linear warmup over one epoch, then a cosine decay to zero over the remaining
    # steps. rate(step) scales the base learning rate, and the schedule steps once
    # per batch.
    warmup = len(batches)
    steps = args.epochs * len(batches)

    def rate(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup + 1) / max(1, steps - warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    args.run.mkdir(parents=True, exist_ok=False)
    params = sum(p.numel() for p in model.parameters())
    config = vars(args) | {
        "parameters": params, "device_used": str(device), "torch": torch.__version__,
        "pos_weight": dict(zip(LABELS, weights.tolist())),
        "train_records": int(len(subset)),
        "train_patients": int(len(np.unique(train_meta["patients"][subset]))),
        "crop_grid": [MIN_CROP, SAMPLES, CROP_STEP],
    }
    (args.run / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    print(f"{args.model}: {params:,} parameters on {device}, {len(subset):,} training records, "
          f"{len(batches)} batches/epoch", flush=True)
    best, best_epoch, epoch = -math.inf, 0, 0
    fields = ("epoch", "train_loss", "validation_loss", "validation_auroc", "lr", "seconds")
    with (args.run / "history.csv").open("w", newline="") as handle:
        history = csv.DictWriter(handle, fieldnames=fields)
        history.writeheader()
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            total = 0.0
            for batch, (x, y) in enumerate(batches, start=1):
                optimizer.zero_grad(set_to_none=True)
                logits = model(transform(x.to(device), norm, args.augment,
                                         args.noise_mv, args.wander_mv))
                loss = loss_fn(logits, y.to(device))
                loss.backward()
                if args.clip_norm:
                    nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
                optimizer.step()
                schedule.step()
                total += loss.item() * len(x)
                if args.log_every and batch % args.log_every == 0:
                    print(f"epoch {epoch} batch {batch}/{len(batches)} loss={loss.item():.4f}", flush=True)
            lr = optimizer.param_groups[0]["lr"]
            scores, val_loss = predict(model, val_batches, norm, device, loss_fn)
            auc = ranking_metrics(val_meta["labels"], scores)["macro_auroc"]
            if auc is None or not math.isfinite(val_loss):
                raise ValueError("Validation needs positives and negatives and a finite loss")
            row = dict(zip(fields, (epoch, total / len(batches.dataset), val_loss, auc, lr,
                                    round(time.time() - epoch_start, 1))))
            history.writerow(row)
            handle.flush()
            print(row, flush=True)
            if auc > best:
                best, best_epoch = auc, epoch
                # Write to a temporary file first so an interrupted save cannot
                # leave a corrupt best.pt.
                temporary = args.run / "best.tmp"
                torch.save({"model": model_config, "weights": model.state_dict(),
                            "epoch": epoch, "validation_auroc": auc}, temporary)
                temporary.replace(args.run / "best.pt")
            # Early stopping: no validation improvement for args.patience epochs.
            if epoch - best_epoch >= args.patience:
                break
    summary = {"best_epoch": best_epoch, "best_validation_auroc": best, "epochs_run": epoch,
               "stopped_early": epoch < args.epochs, "minutes": round((time.time() - started) / 60, 2)}
    # Written last: its presence marks a completed run.
    (args.run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------

def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", choices=("transformer", "cnn", "bilstm"), default="transformer")
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=128)
    parser.add_argument("--layers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--epochs", type=positive_integer, default=50)
    parser.add_argument("--patience", type=positive_integer, default=5)
    parser.add_argument("--batch-size", type=positive_integer, default=64)
    parser.add_argument("--seed", type=int, default=413)
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of training patients to use (label-stratified)")
    parser.add_argument("--fraction-seed", type=int, default=413,
                        help="Seed for the training subset, fixed across training seeds")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=positive_integer, default=4)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--augment", nargs="*", choices=AUGMENTATIONS, default=list(AUGMENTATIONS))
    parser.add_argument("--noise-mv", type=float, default=NOISE_MV)
    parser.add_argument("--wander-mv", type=float, default=WANDER_MV)
    parser.add_argument("--clip-norm", type=float, default=0.0,
                        help="Gradient-norm clipping threshold (0 disables)")
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())

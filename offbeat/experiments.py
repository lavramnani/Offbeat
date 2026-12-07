"""Run the experiment stages. Every stage can be resumed.

Stages, in dependency order:

  search      12 Transformer configurations sampled from the proposal's grid
  baselines   learning-rate grid for the CNN and BiLSTM baselines
  select      pick each neural model's configuration by validation macro-AUROC
  final       3 seeds per neural model, plus prevalence and logistic baselines;
              test evaluation at 10, 5 and 2.5 s (thresholds fit at 10 s)
  ablation    selected Transformer without each augmentation, and with none
  fraction    Transformer and CNN on 10, 25 and 50% of training patients
  attention   CLS attention maps from the first final Transformer seed

Model selection uses validation data only. search and baselines never read
the test split. A training run counts as finished when its summary.json exists.
An unfinished directory is moved aside and retrained. An evaluation is skipped when
its output JSON exists.

Example: python -m offbeat.experiments search baselines select final
Dry run: python -m offbeat.experiments all --quick --root /tmp/offbeat-dry
"""
import argparse
import itertools
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# The search space
GRID = {"lr": (3e-4, 1e-3, 3e-3), "layers": (2, 4), "width": (64, 128), "dropout": (0.0, 0.1, 0.3)}
PROPOSAL = {"lr": 1e-3, "layers": 4, "width": 128, "dropout": 0.1}
SEARCH_SIZE = 12
SEARCH_SEED = 413
SEEDS = (413, 414, 415)
BASELINE_WIDTH = 128
BASELINE_DROPOUT = 0.1  # Used only between the BiLSTM's two layers
# Augmentations kept in each ablation run
ABLATIONS = {"none": [], "no-crop": ["scale", "noise", "wander"], "no-scale": ["crop", "noise", "wander"],
             "no-noise": ["crop", "scale", "wander"], "no-wander": ["crop", "scale", "noise"]}
FRACTIONS = (0.1, 0.25, 0.5)
LENGTHS = (500, 250)  # Short-input test lengths in samples (5 s and 2.5 s)
STAGES = ("search", "baselines", "select", "final", "ablation", "fraction", "attention")


def search_plan():
    """The proposal configuration plus 11 others drawn without replacement."""
    keys = list(GRID)
    grid = [dict(zip(keys, values)) for values in itertools.product(*GRID.values())]
    others = [config for config in grid if config != PROPOSAL]
    return [PROPOSAL] + random.Random(SEARCH_SEED).sample(others, SEARCH_SIZE - 1)


def config_name(config):
    return (f"lr{config['lr']:g}-L{config['layers']}-w{config['width']}-d{config['dropout']:g}"
            if config["model"] == "transformer" else f"lr{config['lr']:g}-w{config['width']}")


class Runner:
    """Runs each job as a subprocess with its own log and skips finished work."""

    def __init__(self, args):
        self.args = args
        self.root = args.root
        self.logs = args.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    def python(self, module, arguments, log):
        command = [sys.executable, "-m", f"offbeat.{module}", "--data", str(self.args.data),
                   "--device", self.args.device, *map(str, arguments)]
        started = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {module} -> {log.name}", flush=True)

        with log.open("w") as handle:
            handle.write(" ".join(command) + "\n")
            handle.flush()
            result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)

        if result.returncode:
            raise RuntimeError(f"{module} failed; see {log}")
        
        print(f"    done in {(time.time() - started) / 60:.1f} min", flush=True)

    def train(self, run, config, seed=413, augment=None, fraction=1.0):
        """Train unless run already holds a finished run. Return its directory."""
        if (run / "summary.json").exists():
            return run

        if run.exists():
            aside = run.with_name(run.name + ".incomplete")
            shutil.rmtree(aside, ignore_errors=True)
            run.rename(aside)
            print(f"    moved unfinished {run} to {aside}", flush=True)

        arguments = ["--run", run, "--model", config["model"], "--width", config["width"],
                     "--layers", config.get("layers", 4), "--dropout", config["dropout"],
                     "--lr", config["lr"], "--seed", seed,
                     "--train-fraction", fraction * self.args.fraction_scale]

        if self.args.epochs:
            arguments += ["--epochs", self.args.epochs]

        if augment is not None:
            arguments += ["--augment", *augment]

        run.parent.mkdir(parents=True, exist_ok=True)
        self.python("train", arguments, self.logs / f"{run.parent.name}-{run.name}.log")

        return run

    def evaluate(self, output, source, samples=1000, extra=()):
        key = "--baseline" if source in ("prevalence", "logistic") else "--checkpoint"
        target = source if key == "--baseline" else Path(source) / "best.pt"
        # Reuse an evaluation only if it is newer than the checkpoint it scored
        if output.exists() and (key == "--baseline" or output.stat().st_mtime >= target.stat().st_mtime):
            return output

        output.parent.mkdir(parents=True, exist_ok=True)
        self.python("evaluate", [key, target, "--output", output, "--samples", samples, *extra],
                    self.logs / f"eval-{output.parent.name}-{output.stem}.log")

        return output

    def search(self):
        plan = search_plan()
        (self.root / "search").mkdir(parents=True, exist_ok=True)
        (self.root / "search" / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")

        for i, config in enumerate(plan, 1):
            config = {"model": "transformer", **config}
            self.train(self.root / "search" / f"t{i:02d}-{config_name(config)}", config)

    def baselines(self):
        for model in ("cnn", "bilstm"):
            for lr in GRID["lr"]:
                config = {"model": model, "width": BASELINE_WIDTH, "dropout": BASELINE_DROPOUT, "lr": lr}
                self.train(self.root / "baselines" / f"{model}-{config_name(config)}", config)

    def select(self):
        selection = {}

        for model, folder in (("transformer", "search"), ("cnn", "baselines"), ("bilstm", "baselines")):
            trials = []
            for run in sorted((self.root / folder).glob("*/summary.json")):
                config = json.loads((run.parent / "config.json").read_text())

                if config["model"] != model:
                    continue

                summary = json.loads(run.read_text())
                trials.append({"run": str(run.parent), "validation_auroc": summary["best_validation_auroc"],
                               "best_epoch": summary["best_epoch"], "epochs_run": summary["epochs_run"],
                               "parameters": config["parameters"],
                               **{k: config[k] for k in ("model", "lr", "layers", "width", "dropout")}})

            expected = SEARCH_SIZE if model == "transformer" else len(GRID["lr"])

            if len(trials) != expected:
                raise RuntimeError(f"{model}: {len(trials)} of {expected} tuning runs finished")

            best = max(trials, key=lambda trial: trial["validation_auroc"])  # First wins ties
            selection[model] = {"selected": best, "trials": trials}

        (self.root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        for model, item in selection.items():
            chosen = item["selected"]
            print(f"{model}: {Path(chosen['run']).name} (validation AUROC {chosen['validation_auroc']:.4f})")

    def selected(self, model):
        path = self.root / "selection.json"

        if not path.exists():
            raise RuntimeError("Run the select stage first")

        chosen = json.loads(path.read_text())[model]["selected"]
        return {k: chosen[k] for k in ("model", "lr", "layers", "width", "dropout")}, Path(chosen["run"])

    def seed_runs(self, model):
        """Seed 413 reuses the tuning run; the other seeds train anew."""
        config, tuning_run = self.selected(model)
        runs = {SEEDS[0]: tuning_run}

        for seed in SEEDS[1:]:
            runs[seed] = self.train(self.root / "final" / f"{model}-s{seed}", config, seed=seed)
        return runs

    def final(self):
        manifest = {"seeds": list(SEEDS), "models": {}}
        evals = self.root / "final" / "eval"

        for model in ("transformer", "cnn", "bilstm"):
            manifest["models"][model] = {}
            for seed, run in self.seed_runs(model).items():
                name = f"{model}-s{seed}"
                outputs = {"1000": self.evaluate(evals / name / "test.json", run)}

                for samples in LENGTHS:
                    outputs[str(samples)] = self.evaluate(evals / name / f"{samples}.json", run, samples)

                manifest["models"][model][str(seed)] = {"run": str(run),
                                                        **{k: str(v) for k, v in outputs.items()}}
        for baseline in ("prevalence", "logistic"):
            manifest["models"][baseline] = {"-": {"1000": str(self.evaluate(
                evals / baseline / "test.json", baseline))}}

        (self.root / "final" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def ablation(self):
        config, full = self.selected("transformer")
        manifest = {"all": {"run": str(full)}}

        for name, augment in ABLATIONS.items():
            manifest[name] = {"run": str(self.train(self.root / "ablation" / f"{name}-s{SEEDS[0]}",
                                                    config, augment=augment)), "augment": augment}

        for name, item in manifest.items():
            item["test"] = str(self.evaluate(self.root / "ablation" / "eval" / f"{name}.json", item["run"]))

        (self.root / "ablation" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def fraction(self):
        manifest = {}
        for model in ("transformer", "cnn"):
            config, full = self.selected(model)
            manifest[model] = {"1.0": {"run": str(full)}}

            for fraction in FRACTIONS:
                manifest[model][str(fraction)] = {"run": str(self.train(
                    self.root / "fraction" / f"{model}-f{fraction:g}-s{SEEDS[0]}", config, fraction=fraction))}

            for fraction, item in manifest[model].items():
                config_path = Path(item["run"]) / "config.json"
                item["train_records"] = json.loads(config_path.read_text())["train_records"]
                item["test"] = str(self.evaluate(
                    self.root / "fraction" / "eval" / f"{model}-f{fraction}.json", item["run"]))

        (self.root / "fraction" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def attention(self):
        _, run = self.selected("transformer")
        evaluation = self.root / "final" / "eval" / f"transformer-s{SEEDS[0]}" / "test.json"

        if not evaluation.exists():
            raise RuntimeError("Run the final stage first")

        thresholds = json.loads(evaluation.read_text())["thresholds"]
        output = self.root / "final" / "attention.npz"
        figure = self.args.figures / "attention.png"
        figure.parent.mkdir(parents=True, exist_ok=True)
        self.python("attention", ["--checkpoint", Path(run) / "best.pt", "--output", output,
                                  "--figure", figure, "--thresholds", *thresholds.values()],
                    self.logs / "attention.log")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stages", nargs="+", choices=STAGES + ("all",))
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--quick", action="store_true",
                        help="Pipeline check: 1 epoch on 2%% of training patients per run")
    args = parser.parse_args(argv)

    args.epochs = 1 if args.quick else None
    args.fraction_scale = 0.02 if args.quick else 1.0

    if args.quick:
        if args.root == parser.get_default("root"):
            parser.error("--quick needs its own --root so it cannot mix with real runs")
        args.figures = args.root / "figures"

    runner = Runner(args)
    stages = STAGES if "all" in args.stages else [s for s in STAGES if s in args.stages]

    for stage in stages:
        print(f"== {stage}", flush=True)
        getattr(runner, stage)()


if __name__ == "__main__":
    main()

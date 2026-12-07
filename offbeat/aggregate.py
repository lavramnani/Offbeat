"""Collect finished experiment stages into results files and LaTeX tables.

Outputs (sections whose stage has not run yet are skipped):

* results/benchmark.json: every number used in the README and report.
* results/summary.md: the same tables in Markdown, for reading and the README.
* report/generated.tex: LaTeX table and number macros ("\\Gen..."). The paper
  loads it with "\\InputIfFileExists" so that no result is typed by hand.

Seed statistics are the mean and sample standard deviation (n - 1) over training
seeds. The paired bootstrap resamples test patients (all of a patient's records
together) and compares seed-averaged macro-AUROC between two models on the same
draws, so it measures test-sample uncertainty for the trained models.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from offbeat.data import LABELS

MODELS = {"transformer": "Offbeat (CNN + Transformer)", "cnn": "CNN + mean pooling",
          "bilstm": "CNN + BiLSTM", "logistic": "Logistic regression",
          "prevalence": "Training prevalence"}
SHORT = {"transformer": "Offbeat", "cnn": "CNN + pooling", "bilstm": "CNN + BiLSTM",
         "logistic": "Logistic regression", "prevalence": "Prevalence"}
ORDER = ("prevalence", "logistic", "cnn", "bilstm", "transformer")
GROUPS = {"male": "Male", "female": "Female", "under_18": "Under 18", "18_to_49": "18--49",
          "50_to_69": "50--69", "70_plus": "70+", "noise_flag": "Noise flag",
          "no_noise_flag": "No noise flag"}
ABLATION_NAMES = {"all": "All augmentations", "no-crop": "Without crop", "no-scale": "Without scaling",
                  "no-noise": "Without noise", "no-wander": "Without wander", "none": "No augmentation"}


def read(path):
    return json.loads(Path(path).read_text())


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n": len(values)}


def fmt(item, digits=3, tex=False):
    if item is None or item.get("mean") is None:
        return "--"
    text = f"{item['mean']:.{digits}f}"
    if item.get("std") is not None:
        text += (r" $\pm$ " if tex else " ± ") + f"{item['std']:.{digits}f}"
    return text


def macro_auroc(labels, scores):
    return np.mean([roc_auc_score(labels[:, k], scores[:, k]) for k in range(labels.shape[1])])


def final_results(root, data, draws):
    """Summarize every model of the final stage.

    Covers seed statistics, per-class and subgroup results, input lengths, training
    curves and the paired bootstrap.
    """
    manifest = read(root / "final" / "manifest.json")
    result = {"seeds": manifest["seeds"], "models": {}}

    for model, runs in manifest["models"].items():
        evaluations = {seed: {length: read(path) for length, path in item.items() if length != "run"}
                       for seed, item in runs.items()}
        full = [e["1000"] for e in evaluations.values()]  # Complete records, one per seed

        entry = {
            "seeds": len(full),
            "test": {key: stats([e["test"][key] for e in full])
                     for key in ("macro_auroc", "macro_ap", "macro_f1", "exact_match")},
            "validation_macro_auroc": stats([e["validation"]["macro_auroc"] for e in full]),
            "per_class": {label: {
                "positives": full[0]["test"]["per_class"][label]["positives"],
                "auroc": stats([e["test"]["auroc"][label] for e in full]),
                "ap": stats([e["test"]["ap"][label] for e in full]),
                "threshold": stats([e["thresholds"][label] for e in full]),
                **{key: stats([e["test"]["per_class"][label][key] for e in full])
                   for key in ("f1", "sensitivity", "specificity")}} for label in LABELS},
            "subgroups": {group: {
                "records": full[0]["subgroups"][group]["records"],
                "classes": min(e["subgroups"][group]["classes_with_auroc"] for e in full),
                "macro_auroc": stats([e["subgroups"][group]["macro_auroc"] for e in full]),
                "hyp_auroc": stats([e["subgroups"][group]["auroc"]["HYP"] for e in full])}
                for group in GROUPS if group in full[0]["subgroups"]},
            "examples": full[0]["examples"],
        }

        lengths = sorted({length for e in evaluations.values() for length in e}, key=int)

        if len(lengths) > 1:
            entry["lengths"] = {length: {key: stats([e[length]["test"][key] for e in evaluations.values()])
                                         for key in ("macro_auroc", "macro_f1")} for length in lengths}
        first = next(iter(runs.values()))

        # Classical baselines have no training run, configuration or history
        if "run" in first:
            config = read(Path(first["run"]) / "config.json")
            entry["parameters"] = config["parameters"]
            entry["configuration"] = {k: config[k] for k in ("lr", "width", "layers", "dropout",
                                                             "batch_size", "augment")}
            entry["training"] = [{**read(Path(item["run"]) / "summary.json"),
                                  "history": read_history(Path(item["run"]) / "history.csv"), "seed": seed}
                                 for seed, item in runs.items()]
        result["models"][model] = entry

    result["paired_bootstrap"] = paired_bootstrap(manifest, data, draws)
    return result


def read_history(path):
    with path.open() as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def seed_scores(manifest, model, ecg_ids):
    scores = []
    for item in manifest["models"][model].values():
        saved = np.load(Path(item["1000"]).with_suffix(".npz"))

        if not np.array_equal(saved["test_ecg_ids"], ecg_ids):
            raise ValueError(f"Test order differs for {item['1000']}")

        scores.append(saved["test"])
    return scores


def paired_bootstrap(manifest, data, draws):
    """Bootstrap CIs for seed-mean macro-AUROC and for paired differences vs. Offbeat."""
    with np.load(data / "test_metadata.npz") as meta:
        labels, patients, ecg_ids = meta["labels"], meta["patients"], meta["ecg_ids"]

    neural = [m for m in ("transformer", "cnn", "bilstm") if m in manifest["models"]]

    if "transformer" not in neural:
        return None

    scores = {m: seed_scores(manifest, m, ecg_ids) for m in neural}

    # Group record indices into one block per patient
    _, index = np.unique(patients, return_inverse=True)
    order = index.argsort(kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(index[order])) + 1)
    rng = np.random.default_rng(413)
    samples = {m: [] for m in neural}

    for _ in range(draws):
        rows = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        y = labels[rows]

        # AUROC needs both positives and negatives of every class in the draw
        if (y.sum(0) == 0).any() or (y.sum(0) == len(y)).any():
            continue
    
        # All models are scored on the same draw, which makes the differences paired
        for m in neural:
            samples[m].append(np.mean([macro_auroc(y, s[rows]) for s in scores[m]]))

    point = {m: float(np.mean([macro_auroc(labels, s) for s in scores[m]])) for m in neural}
    result = {"draws": len(samples["transformer"]), "unit": "patient", "seed_mean_macro_auroc": {
        m: {"point": point[m], "ci95": np.percentile(samples[m], (2.5, 97.5)).tolist()} for m in neural}}

    for other in neural[1:]:
        difference = np.asarray(samples["transformer"]) - np.asarray(samples[other])
        result[f"transformer_minus_{other}"] = {
            "point": point["transformer"] - point[other],
            "ci95": np.percentile(difference, (2.5, 97.5)).tolist(),
            "fraction_positive": float((difference > 0).mean())}

    return result


def tuning_results(root):
    selection = read(root / "selection.json")
    return {model: {"selected": Path(item["selected"]["run"]).name, "trials": [
        {**trial, "run": Path(trial["run"]).name} for trial in item["trials"]]}
        for model, item in selection.items()}


def ablation_results(root):
    manifest = read(root / "ablation" / "manifest.json")
    rows = {}

    for name, item in manifest.items():
        evaluation = read(item["test"])

        # The full-augmentation run (all) has no "augment" entry in the manifest.
        rows[name] = {"augment": item.get("augment", ["crop", "scale", "noise", "wander"]),
                      "validation_macro_auroc": read(Path(item["run"]) / "summary.json")["best_validation_auroc"],
                      "test_macro_auroc": evaluation["test"]["macro_auroc"],
                      "test_macro_f1": evaluation["test"]["macro_f1"]}

    for row in rows.values():
        row["test_delta_vs_all"] = row["test_macro_auroc"] - rows["all"]["test_macro_auroc"]
    return rows


def fraction_results(root):
    manifest = read(root / "fraction" / "manifest.json")
    return {model: {fraction: {
        "train_records": item["train_records"],
        "validation_macro_auroc": read(Path(item["run"]) / "summary.json")["best_validation_auroc"],
        "test_macro_auroc": read(item["test"])["test"]["macro_auroc"]}
        for fraction, item in sorted(items.items(), key=lambda kv: float(kv[0]))}
        for model, items in manifest.items()}


def table(name, caption, label, columns, header, rows):
    """LaTeX table wrapped in a "\\newcommand" so the report can place it by name."""
    def escape(cell):
        return cell.replace("%", r"\%")

    header = [escape(cell) for cell in header]
    body = "\n".join(" & ".join(escape(cell) for cell in row) + r" \\" for row in rows)

    return (f"\\newcommand{{\\{name}}}{{\n\\begin{{table}}[t]\n\\centering\n\\small\n"
            f"\\setlength{{\\tabcolsep}}{{4pt}}\n\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n{' & '.join(header)} \\\\\n"
            f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}}}\n")


def markdown(key, title, header, rows):
    """Return (key, text). The key names the README section the table fills."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return key, f"### {title}\n\n" + "\n".join(lines) + "\n"


def number(name, value, digits=3):
    return f"\\newcommand{{\\{name}}}{{{value:.{digits}f}}}\n" if value is not None else ""


def render(results):
    """Return the LaTeX macros, the Markdown summary and the README blocks.

    Each section is rendered only when its results exist, so partial studies work.
    """
    tex = ["% Generated by python -m offbeat.aggregate. Do not edit by hand.\n"]
    md = [(None, "# Offbeat results summary\n"), (None, "*Generated by `python -m offbeat.aggregate`.*\n")]
    cohort = results.get("cohort")

    if cohort:
        header = ["Split", "ECGs", "Patients", *LABELS, "Multi-label"]
        rows = [[split.capitalize(), f"{c['records']:,}", f"{c['patients']:,}",
                 *(f"{c['positives'][l]:,}" for l in LABELS), f"{c['multilabel_records']:,}"]
                for split, c in cohort.items()]
        tex.append(table("GenSplitTable", "Records, patients and positive labels by split after "
                         "filtering. Labels can co-occur.", "tab:cohort", "lrrrrrrrr", header, rows))
        md.append(markdown("cohort", "Cohort", header, rows))

    exploration = results.get("exploration")
    if exploration:
        per_class = exploration["per_class"]
        header = ["Statistic", *LABELS]
        rows = [["Records", *(f"{per_class[l]['records']:,}" for l in LABELS)],
                ["Only this class", *(f"{per_class[l]['only_this_class_fraction']:.0%}" for l in LABELS)],
                ["Median age (years)", *(f"{per_class[l]['median_age']:.0f}" for l in LABELS)],
                ["Male", *(f"{per_class[l]['male_fraction']:.0%}" for l in LABELS)],
                ["Noise flag", *(f"{per_class[l]['noise_flag_fraction']:.0%}" for l in LABELS)]]
        md.append(markdown("eda", "Class statistics (all retained records; ages above 89 excluded)",
                           header, rows))

    tuning = results.get("tuning")
    if tuning:
        header = ["Learning rate", "Layers", "Width", "Dropout", "Parameters", "Best epoch", "Validation AUROC"]
        rows = [[f"{t['lr']:g}", str(t["layers"]), str(t["width"]), f"{t['dropout']:g}",
                 f"{t['parameters']:,}", str(t["best_epoch"]), f"{t['validation_auroc']:.4f}"
                 + (" *" if t["run"] == tuning["transformer"]["selected"] else "")]
                for t in sorted(tuning["transformer"]["trials"], key=lambda t: -t["validation_auroc"])]
        tex.append(table("GenSearchTable", "Transformer random search, sorted by validation macro-AUROC. "
                         "The asterisk marks the selected configuration.", "tab:search", "rrrrrrr",
                         header, [[c.replace("*", "$^*$") for c in row] for row in rows]))
        md.append(markdown("search", "Transformer search (validation)", header, rows))
        header = ["Model", "Learning rate", "Parameters", "Best epoch", "Validation AUROC"]
        rows = [[SHORT[m], f"{t['lr']:g}", f"{t['parameters']:,}", str(t["best_epoch"]),
                 f"{t['validation_auroc']:.4f}" + (" *" if t["run"] == tuning[m]["selected"] else "")]
                for m in ("cnn", "bilstm") for t in tuning[m]["trials"]]
        tex.append(table("GenBaselineTuningTable", "Learning-rate selection for the neural baselines "
                         "by validation macro-AUROC. The asterisk marks the selection.", "tab:baseline-tuning",
                         "lrrrr", header, [[c.replace("*", "$^*$") for c in row] for row in rows]))
        md.append(markdown("baselines", "Baseline learning rates (validation)", header, rows))

    final = results.get("final")
    if final:
        models = [m for m in ORDER if m in final["models"]]
        header = ["Model", "Parameters", "Macro-AUROC", "Macro-AP", "Macro-F1", "Exact match"]
        rows = [[SHORT[m],
                 f"{final['models'][m]['parameters']:,}" if "parameters" in final["models"][m] else "--",
                 *(fmt(final["models"][m]["test"][k], tex=True) for k in
                   ("macro_auroc", "macro_ap", "macro_f1", "exact_match"))] for m in models]
        tex.append(table("GenMainTable", f"Test results on complete ECGs, mean $\\pm$ standard deviation "
                         f"over {len(final['seeds'])} training seeds for neural models. F1 and exact match "
                         "use validation-selected thresholds. AP is average precision.",
                         "tab:main", "lrrrrr", header, rows))

        # Markdown tables use a plain ± in place of the LaTeX one
        md.append(markdown("main", "Main test results", header,
                           [[c.replace(r" $\pm$ ", " ± ") for c in r] for r in rows]))

        offbeat = final["models"].get("transformer")
        if offbeat:
            keys = ("auroc", "ap", "f1", "sensitivity", "specificity")
            header = ["Class", "Positives", "AUROC", "AP", "F1", "Sensitivity", "Specificity", "Threshold"]
            rows = [[label, str(c["positives"]), *(fmt(c[k], tex=True) for k in keys),
                     f"{c['threshold']['mean']:.2f}"] for label, c in offbeat["per_class"].items()]
            # AP is left out of the LaTeX table to fit the page width. It stays in the JSON and Markdown
            tex.append(table("GenClassTable", "Offbeat by superclass (mean $\\pm$ standard deviation over "
                             "seeds). Thresholds are fit on validation.", "tab:class", "lrrrrrr",
                             [h for h in header if h != "AP"], [r[:3] + r[4:] for r in rows]))
            md.append(markdown("per_class", "Offbeat per class", header,
                               [[c.replace(r" $\pm$ ", " ± ") for c in r] for r in rows]))
            groups = offbeat["subgroups"]
            header = ["Group", "ECGs",
                      *(SHORT[m] for m in ("cnn", "bilstm", "transformer") if m in final["models"]),
                      "Offbeat HYP"]
            rows = [[GROUPS[g], str(item["records"]),
                     *(fmt(final["models"][m]["subgroups"][g]["macro_auroc"], tex=True)
                       for m in ("cnn", "bilstm", "transformer") if m in final["models"]),
                     fmt(item["hyp_auroc"], tex=True)] for g, item in groups.items()]
            tex.append(table("GenGroupTable", "Test macro-AUROC by sex, age and signal quality (mean $\\pm$ "
                             "standard deviation over seeds).", "tab:groups",
                             "lr" + "r" * (len(header) - 2), header, rows))
            md.append(markdown("groups", "Subgroups (test macro-AUROC)", header,
                               [[c.replace(r" $\pm$ ", " ± ") for c in r] for r in rows]))
            lengths = [m for m in ("cnn", "bilstm", "transformer") if "lengths" in final["models"].get(m, {})]

            if lengths:
                keys = sorted(final["models"][lengths[0]]["lengths"], key=int)
                header = ["Model", *(f"{int(k) / 100:g} s" for k in keys)]
                rows = [[SHORT[m], *(fmt(final["models"][m]["lengths"][k]["macro_auroc"], tex=True)
                                     for k in keys)]
                        for m in lengths]
                tex.append(table("GenLengthTable", "Test macro-AUROC for central crops of each duration, with "
                                 "thresholds and weights fixed (mean $\\pm$ standard deviation over seeds).",
                                 "tab:lengths", "l" + "r" * len(keys), header, rows))
                md.append(markdown("lengths", "Input length (test macro-AUROC)", header,
                                   [[c.replace(r" $\pm$ ", " ± ") for c in r] for r in rows]))

            header = ["Outcome (ECG ID)", "Reference", "Predicted", *LABELS]
            rows = [[f"{kind.capitalize()} ({ex['ecg_id']})", ", ".join(ex["actual"]),
                     ", ".join(ex["predicted"]), *(f"{ex['scores'][l]:.3f}" for l in LABELS)]
                    for kind, ex in offbeat["examples"].items() if ex]
            tex.append(table("GenExampleTable", "One exact match and one incorrect label set from the test "
                             "fold (first training seed).", "tab:examples", "lll" + "r" * 5, header, rows))
            md.append(markdown("examples", "Test examples (first seed)", header, rows))

            # Number macros quoted in the report text
            tex.append(number("GenOffbeatAUROC", offbeat["test"]["macro_auroc"]["mean"]))
            tex.append(number("GenOffbeatAUROCStd", offbeat["test"]["macro_auroc"]["std"]))
            tex.append(number("GenOffbeatAP", offbeat["test"]["macro_ap"]["mean"]))
            tex.append(number("GenOffbeatFOne", offbeat["test"]["macro_f1"]["mean"]))

        for m, name in (("cnn", "CNN"), ("bilstm", "BiLSTM"), ("logistic", "Logistic")):
            if m in final["models"]:
                tex.append(number(f"Gen{name}AUROC", final["models"][m]["test"]["macro_auroc"]["mean"]))

        bootstrap = final.get("paired_bootstrap")
        if bootstrap:
            rows = []
            for other, name in (("cnn", "CNN"), ("bilstm", "BiLSTM")):
                item = bootstrap.get(f"transformer_minus_{other}")
                if item:
                    tex.append(number(f"GenDiff{name}", item["point"], 4))
                    tex.append(number(f"GenDiff{name}Low", item["ci95"][0], 4))
                    tex.append(number(f"GenDiff{name}High", item["ci95"][1], 4))
                    rows.append([f"Offbeat − {MODELS[other]}", f"{item['point']:+.4f}",
                                 f"[{item['ci95'][0]:+.4f}, {item['ci95'][1]:+.4f}]",
                                 f"{item['fraction_positive']:.3f}"])
            ci = bootstrap["seed_mean_macro_auroc"]["transformer"]["ci95"]
            tex.append(number("GenOffbeatLow", ci[0]))
            tex.append(number("GenOffbeatHigh", ci[1]))
            md.append(markdown("bootstrap", f"Paired patient bootstrap ({bootstrap['draws']} draws, "
                               "seed-mean macro-AUROC)",
                               ["Comparison", "Difference", "95% interval", "Share of draws > 0"], rows))
    ablation = results.get("ablation")

    if ablation:
        header = ["Training augmentation", "Validation AUROC", "Test AUROC", "Change vs. all"]
        rows = [[ABLATION_NAMES[n], f"{r['validation_macro_auroc']:.4f}", f"{r['test_macro_auroc']:.4f}",
                 f"{r['test_delta_vs_all']:+.4f}"] for n, r in ablation.items()]
        tex.append(table("GenAblationTable", "Augmentation ablation for the selected Offbeat configuration "
                         "(one seed).", "tab:ablation", "lrrr", header, rows))
        md.append(markdown("ablation", "Augmentation ablation (seed 413)", header, rows))
    fractions = results.get("fraction")

    if fractions:
        keys = sorted({k for items in fractions.values() for k in items}, key=float)
        header = ["Model", *(f"{float(k):.0%}" for k in keys)]
        rows = [[SHORT[m], *(f"{items[k]['test_macro_auroc']:.4f}" if k in items else "--" for k in keys)]
                for m, items in fractions.items()]
        tex.append(table("GenFractionTable", "Test macro-AUROC by share of training patients, using one seed. "
                         "Subsets keep whole patients and the class balance.", "tab:fraction",
                         "l" + "r" * len(keys), header, rows))
        md.append(markdown("fraction", "Training-set size (test macro-AUROC)", header, rows))

    # README blocks are the Markdown tables without their "###" headings
    blocks = {key: text.split("\n\n", 1)[1] for key, text in md if key}
    return "".join(tex), "\n".join(text for _, text in md), blocks


def update_readme(path, blocks):
    """Replace each "<!-- results:KEY -->" ... "<!-- /results:KEY -->" span in place."""
    text = path.read_text()
    filled = []
    for key, table in blocks.items():
        start, end = f"<!-- results:{key} -->", f"<!-- /results:{key} -->"
        if start in text and end in text:
            head, rest = text.split(start, 1)
            _, tail = rest.split(end, 1)
            text = f"{head}{start}\n{table}{end}{tail}"
            filled.append(key)

    path.write_text(text)
    return filled


def collect(root, data, eda, draws):
    """Gather every section whose experiment stage has finished."""
    results = {}
    if (data / "summary.json").exists():
        results["cohort"] = read(data / "summary.json")
    if eda.exists():
        results["exploration"] = read(eda)
    sections = {"tuning": (root / "selection.json", lambda: tuning_results(root)),
                "final": (root / "final" / "manifest.json", lambda: final_results(root, data, draws)),
                "ablation": (root / "ablation" / "manifest.json", lambda: ablation_results(root)),
                "fraction": (root / "fraction" / "manifest.json", lambda: fraction_results(root))}

    for name, (marker, build) in sections.items():
        if marker.exists():
            results[name] = build()
            print(f"{name}: collected", flush=True)
        else:
            print(f"{name}: skipped ({marker} not found)", flush=True)

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--eda", type=Path, default=Path("results/eda.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tex", type=Path, default=Path("report/generated.tex"))
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--readme", type=Path, help="Fill the README's <!-- results:KEY --> sections")
    args = parser.parse_args(argv)

    results = collect(args.root, args.data, args.eda, args.draws)
    tex, md, blocks = render(results)
    args.results.mkdir(parents=True, exist_ok=True)
    args.tex.parent.mkdir(parents=True, exist_ok=True)
    (args.results / "benchmark.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (args.results / "summary.md").write_text(md)
    args.tex.write_text(tex)

    if args.readme:
        print(f"README sections filled: {', '.join(update_readme(args.readme, blocks)) or 'none'}")
    print(f"wrote {args.results / 'benchmark.json'}, {args.results / 'summary.md'}, {args.tex}")


if __name__ == "__main__":
    main()

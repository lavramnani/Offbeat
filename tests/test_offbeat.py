"""Unit and smoke tests. Run from the project root: python -m unittest discover tests"""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from offbeat import attention, data, evaluate, metrics, train  # noqa: E402
from offbeat.models import ECGClassifier  # noqa: E402


def count(model):
    return sum(p.numel() for p in model.parameters())


class ParameterCounts(unittest.TestCase):
    def test_proposal_counts(self):
        transformer = ECGClassifier("transformer", 128, 4)
        self.assertEqual(count(transformer), 939_461)
        self.assertEqual(count(transformer.stem), 129_216)
        self.assertEqual(transformer.cls.numel() + transformer.positions.numel(), 16_256)
        self.assertEqual(count(transformer.encoder), 793_088)
        self.assertEqual(count(transformer.head), 901)
        self.assertEqual(count(ECGClassifier("bilstm", 128)), 789_957)
        self.assertEqual(count(ECGClassifier("cnn", 128)), 129_861)

    def test_bilstm_shape(self):
        lstm = ECGClassifier("bilstm", 128).encoder
        self.assertEqual((lstm.num_layers, lstm.hidden_size, lstm.bidirectional), (2, 128, True))


class Masking(unittest.TestCase):
    def test_padded_matches_direct(self):
        # A padded batch with lengths must match running each record at its own length.
        torch.manual_seed(0)
        x = torch.randn(3, 12, 1000)
        lengths = torch.tensor([1000, 500, 250])
        for name in ("transformer", "cnn", "bilstm"):
            model = ECGClassifier(name, 64, 2).eval()
            with torch.no_grad():
                padded = model(x, lengths)
                direct = torch.stack([model(x[i:i + 1, :, :int(n)])[0]
                                      for i, n in enumerate(lengths)])
            self.assertLess(float((padded - direct).abs().max()), 1e-4, name)

    def test_too_long_input(self):
        # 1008 samples give 126 tokens plus CLS, one more than the 126 learned positions.
        with self.assertRaises(ValueError):
            ECGClassifier("transformer", 32, 1)(torch.randn(1, 12, 1008))


class Attention(unittest.TestCase):
    def test_attention_weights(self):
        torch.manual_seed(0)
        model = ECGClassifier("transformer", 64, 2).eval()
        x = torch.randn(2, 12, 1000)
        lengths = torch.tensor([1000, 400])
        with torch.no_grad():
            logits, weights = model(x, lengths, return_attention=True)
            plain = model(x, lengths)
        self.assertTrue(torch.allclose(logits, plain, atol=1e-6))
        self.assertEqual(tuple(weights.shape), (2, 2, 4, 126, 126))  # layers, batch, heads, 1 + 125
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2, 2, 4, 126), atol=1e-5))
        # 400 samples -> 50 valid tokens; keys 51.. (after CLS) are padding.
        self.assertLess(float(weights[:, 1, :, :, 51:].abs().max()), 1e-7)
        with self.assertRaises(ValueError):
            ECGClassifier("cnn", 32)(x, return_attention=True)

    def test_rollout_normalized(self):
        torch.manual_seed(0)
        model = ECGClassifier("transformer", 32, 1)
        norm = (torch.zeros(1, 12, 1), torch.ones(1, 12, 1))
        scores, cls, rollout = attention.cls_attention(model, np.random.randn(2, 12, 1000)
                                                       .astype(np.float32), norm, torch.device("cpu"))
        self.assertEqual(scores.shape, (2, 5))
        self.assertEqual(cls.shape, (2, 1, 4, 125))
        np.testing.assert_allclose(rollout.sum(1), 1, rtol=1e-5)


class Augmentation(unittest.TestCase):
    norm = (torch.zeros(1, 12, 1), torch.full((1, 12, 1), 0.2))

    def test_no_augmentation_is_standardization(self):
        x = torch.randn(4, 12, 1000)
        torch.testing.assert_close(train.transform(x, self.norm), x / 0.2)

    def test_crop_grid(self):
        random.seed(0)
        lengths = {train.crop_length(1000) for _ in range(5000)}
        self.assertEqual(lengths, set(range(250, 1001, 10)))
        x = torch.randn(8, 12, 1000)
        out = train.transform(x, self.norm, ["crop"])
        self.assertIn(out.shape[-1], lengths)
        # Each row is a contiguous window of the standardized input.
        for row, source in zip(out, x / 0.2):
            match = [s for s in range(1000 - out.shape[-1] + 1)
                     if torch.equal(source[:, s:s + out.shape[-1]], row)]
            self.assertEqual(len(match), 1)

    def test_magnitudes_in_millivolts(self):
        torch.manual_seed(0)
        x = torch.zeros(3000, 12, 500)
        noise = train.transform(x, self.norm, ["noise"]) * 0.2      # back to mV
        sigma = noise.std(dim=(1, 2))
        self.assertLessEqual(float(sigma.max()), train.NOISE_MV * 1.02)
        # sigma ~ U(0, NOISE_MV), so its mean is NOISE_MV / 2.
        self.assertAlmostEqual(float(sigma.mean()), train.NOISE_MV / 2, delta=0.003)
        wander = train.transform(x[:500], self.norm, ["wander"]) * 0.2
        self.assertLessEqual(float(wander.abs().max()), train.WANDER_MV + 1e-6)
        self.assertGreater(float(wander.abs().max()), 0.9 * train.WANDER_MV)

    def test_scale_range(self):
        x = torch.ones(2000, 12, 50)
        ratio = train.transform(x, (torch.zeros(1, 12, 1), torch.ones(1, 12, 1)), ["scale"])[:, 0, 0]
        self.assertGreaterEqual(float(ratio.min()), 0.9)
        self.assertLessEqual(float(ratio.max()), 1.1)


class TrainingSubset(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        patients = np.repeat(np.arange(400), rng.integers(1, 4, 400))
        labels = (rng.random((len(patients), 5)) < 0.3).astype(np.float32)
        self.meta = {"patients": patients, "labels": labels}

    def test_whole_patients_and_determinism(self):
        subset = train.patient_subset(self.meta, 0.25, 7)
        np.testing.assert_array_equal(subset, train.patient_subset(self.meta, 0.25, 7))
        chosen = set(self.meta["patients"][subset])
        expected = np.flatnonzero(np.isin(self.meta["patients"], list(chosen)))
        np.testing.assert_array_equal(np.sort(subset), expected)
        self.assertAlmostEqual(len(chosen) / 400, 0.25, delta=0.05)
        self.assertTrue((self.meta["labels"][subset].sum(0) > 0).all())

    def test_full_and_invalid(self):
        np.testing.assert_array_equal(train.patient_subset(self.meta, 1.0, 0),
                                      np.arange(len(self.meta["labels"])))
        with self.assertRaises(ValueError):
            train.patient_subset(self.meta, 0, 0)


class SearchPlan(unittest.TestCase):
    def test_plan(self):
        from offbeat.experiments import GRID, PROPOSAL, search_plan
        plan = search_plan()
        self.assertEqual(len(plan), 12)
        self.assertEqual(plan[0], PROPOSAL)
        self.assertEqual(len({tuple(c.values()) for c in plan}), 12)
        self.assertEqual(plan, search_plan())  # Deterministic.
        for config in plan:
            for key, values in GRID.items():
                self.assertIn(config[key], values)


class Metrics(unittest.TestCase):
    def test_against_sklearn(self):
        rng = np.random.default_rng(0)
        y = (rng.random((500, 5)) < 0.3).astype(float)
        s = np.clip(y * 0.3 + rng.random((500, 5)), 0, 1)
        result = metrics.ranking_metrics(y, s)
        self.assertAlmostEqual(result["macro_auroc"], roc_auc_score(y, s, average="macro"))
        thresholds = metrics.thresholds_for_f1(y, s)
        for k, t in enumerate(thresholds):
            best = f1_score(y[:, k], s[:, k] >= t)
            for other in np.unique(s[:, k]):
                self.assertLessEqual(f1_score(y[:, k], s[:, k] >= other), best + 1e-12)
        evaluation = metrics.evaluate(y, s, thresholds)
        for k, label in enumerate(data.LABELS):
            row = evaluation["per_class"][label]
            self.assertEqual(row["tp"] + row["fp"] + row["tn"] + row["fn"], 500)
            self.assertAlmostEqual(row["f1"], f1_score(y[:, k], s[:, k] >= thresholds[k]))

    def test_constant_scores(self):
        y = np.eye(5)[np.arange(20) % 5]
        self.assertEqual(metrics.ranking_metrics(y, np.full((20, 5), 0.2))["macro_auroc"], 0.5)


def write_csv(path, header, rows):
    import csv
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


class LabelMapping(unittest.TestCase):
    def test_load_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_csv(root / "scp_statements.csv", ["", "diagnostic", "diagnostic_class"],
                      [["NORM", "1.0", "NORM"], ["IMI", "1.0", "MI"], ["LVH", "1.0", "HYP"],
                       ["SR", "", ""], ["NDT", "1.0", "STTC"]])
            fields = ["ecg_id", "patient_id", "age", "sex", "scp_codes", "strat_fold", "filename_lr",
                      "static_noise", "burst_noise", "baseline_drift", "electrodes_problems"]
            rows = [
                [1, "10.0", "50", "0", "{'NORM': 100.0, 'SR': 0.0}", 1, "a", "", "", "", ""],
                [2, "11.0", "60", "1", "{'IMI': 0.0, 'LVH': 50.0}", 9, "b", "", "", "", ""],  # likelihood 0 kept
                [3, "12.0", "70", "1", "{'SR': 0.0}", 10, "c", "", "", "", ""],               # no diagnostic
                [4, "13.0", "300", "0", "{'NDT': 100.0}", 10, "d", "", "", "", ""],
            ]
            write_csv(root / "ptbxl_database.csv", fields, rows)
            records, excluded = data.load_metadata(root)
            self.assertEqual(records["train"][0][1], [1, 0, 0, 0, 0])
            self.assertEqual(records["validation"][0][1], [0, 1, 0, 0, 1])
            self.assertEqual(records["test"][0][1], [0, 0, 1, 0, 0])
            self.assertEqual(excluded, {"train": 0, "validation": 0, "test": 1})
            self.assertEqual(data.age_years("300"), 90.0)
            rows.append([5, "10.0", "50", "0", "{'NORM': 100.0}", 2, "e", "", "", "", ""])
            write_csv(root / "ptbxl_database.csv", fields, rows)
            with self.assertRaises(ValueError):
                data.load_metadata(root)  # patient 10 in folds 1 and 2


def synthetic_prepared(root, records=(160, 60, 60)):
    """Write a tiny prepared dataset whose label 0 is detectable from the signal."""
    rng = np.random.default_rng(0)
    root.mkdir(parents=True)
    for split, n in zip(("train", "validation", "test"), records):
        labels = (rng.random((n, 5)) < 0.4).astype(np.float32)
        labels[:5] = np.eye(5)
        signals = rng.normal(0, 0.2, (n, 12, 1000)).astype(np.float32)
        signals[labels[:, 0] == 1, 1] += 0.5
        np.save(root / f"{split}_signals.npy", signals)
        np.savez(root / f"{split}_metadata.npz", labels=labels, patients=np.arange(n) // 2 + n * 10,
                 ecg_ids=np.arange(n) + 1, ages=rng.uniform(10, 90, n), sexes=rng.integers(0, 2, n),
                 noise_flags=rng.random(n) < 0.2)
    np.savez(root / "normalization.npz", mean=np.zeros(12, np.float32), std=np.full(12, 0.2, np.float32))


class Reporting(unittest.TestCase):
    def test_update_readme(self):
        from offbeat.aggregate import update_readme
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "README.md"
            path.write_text("a\n<!-- results:main -->\nold\n<!-- /results:main -->\nb\n"
                            "<!-- results:other -->\nkeep\n<!-- /results:other -->\n")
            filled = update_readme(path, {"main": "| x |\n", "absent": "| y |\n"})
            self.assertEqual(filled, ["main"])
            expected = ("a\n<!-- results:main -->\n| x |\n<!-- /results:main -->\nb\n"
                        "<!-- results:other -->\nkeep\n<!-- /results:other -->\n")
            self.assertEqual(path.read_text(), expected)
            update_readme(path, {"main": "| x |\n"})
            self.assertEqual(path.read_text(), expected)  # Idempotent.

    def test_architecture_figure(self):
        from offbeat.figures import architecture
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "architecture.png"
            architecture(output)
            self.assertGreater(output.stat().st_size, 10_000)


class EndToEnd(unittest.TestCase):
    """Tiny CPU run of training, evaluation, bootstrap and attention on synthetic data."""

    def test_train_evaluate_attention(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            prepared = tmp / "prepared"
            synthetic_prepared(prepared)
            for model in ("transformer", "cnn", "bilstm"):
                args = train.build_parser().parse_args(
                    ["--data", str(prepared), "--run", str(tmp / model), "--model", model,
                     "--width", "32", "--layers", "1", "--epochs", "2", "--batch-size", "32",
                     "--device", "cpu", "--train-fraction", "0.5"])
                summary = train.train(args)
                self.assertEqual(summary["epochs_run"], 2)
                config = json.loads((tmp / model / "config.json").read_text())
                self.assertLess(config["train_records"], 160)
                history = (tmp / model / "history.csv").read_text().splitlines()
                self.assertEqual(len(history), 3)
                self.assertTrue(history[0].endswith("lr,seconds"))
                result = evaluate.run(evaluate.parse_args(
                    ["--data", str(prepared), "--checkpoint", str(tmp / model / "best.pt"),
                     "--output", str(tmp / model / "test.json"), "--device", "cpu"]))
                self.assertIsNotNone(result["test"]["macro_auroc"])
                scores = np.load(tmp / model / "test.npz")
                self.assertEqual(scores["test"].shape, (60, 5))
            short = evaluate.run(evaluate.parse_args(
                ["--data", str(prepared), "--checkpoint", str(tmp / "transformer" / "best.pt"),
                 "--output", str(tmp / "t250.json"), "--samples", "250", "--device", "cpu",
                 "--bootstrap", "20", "--compare-checkpoint", str(tmp / "cnn" / "best.pt")]))
            self.assertEqual(short["samples"], 250)
            self.assertIn("paired_difference_95", short["patient_bootstrap"])
            for baseline in ("prevalence", "logistic"):
                result = evaluate.run(evaluate.parse_args(
                    ["--data", str(prepared), "--baseline", baseline,
                     "--output", str(tmp / f"{baseline}.json")]))
                if baseline == "prevalence":
                    self.assertEqual(result["test"]["macro_auroc"], 0.5)
            ids = attention.run(attention.build_parser().parse_args(
                ["--data", str(prepared), "--checkpoint", str(tmp / "transformer" / "best.pt"),
                 "--output", str(tmp / "attention.npz"), "--figure", str(tmp / "attention.png"),
                 "--device", "cpu"]))
            self.assertEqual(len(ids), 5)
            self.assertTrue((tmp / "attention.png").stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()

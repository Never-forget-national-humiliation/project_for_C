"""CPU only. Random tiny fixtures, no EEG files and no external publication."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import numpy as np
import torch

from archive_experiment import pack, publish, receipt, verify_zip
from src.data.seed_dataset import SEEDTrials
from src.data.seed_protocol import LABELS, SUBJECTS, GROUPS, plan, prepare_view, sha256, audit
from src.training.evidence import dump, verify, read
from src.training.train_loso import execute, options
from src.training.controls import VARIANTS, WINDOW, network

torch.set_num_threads(1)


def fixture(path, sessions=(1,)):
    rows = [(s, z, t) for s in SUBJECTS for z in sessions for t in range(1, 16)]
    sub, ses, trial = np.array(rows).T
    lengths = trial % 3 + 6
    x = np.random.default_rng(123).normal(size=(len(trial), 8, 62, 5)).astype("f")
    x[np.arange(8) >= lengths[:, None]] = 0
    np.savez(path, X=x, files=np.asarray([f"{s}_{z}" for s, z in zip(sub, ses)]),
             subject=sub, session=ses, trial=trial, lengths=lengths, cache_version=[3],
             y=np.array(LABELS)[trial-1])


class Protocol(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "fixture.npz"
        fixture(self.cache)
        self.out = self.root / "_smoke" / "unit"

    def exercise(self, variant, formal=False, joint=False):
        out = self.out / variant
        out.mkdir(parents=True)
        flags = ["--out", str(out), "--device", "cpu", "--variant", variant, "--batch-size", "16",
                 "--fixed-length", "6", "--d-model", "8", "--gcn-hidden", "2", "--t-layers", "1"]
        if not formal:
            flags += ["--debug", "--subjects", "1"]
        if joint:
            flags.append("--joint")
        if variant == "Duration":
            flags += ["--view", "full"]
        if variant == "R3":
            flags += ["--lambda-temporal", "0.1", "--temporal-scale", "row"]
        args = options(flags)
        base = prepare_view(SEEDTrials(self.cache), args.view, 6, 123)
        with (out / "run.log").open("w", encoding="utf-8") as stream, redirect_stdout(stream):
            with patch("src.training.evidence.code_sha", return_value="1"*40):
                execute(args, base, {"trials": 675, "cache_sha256": sha256(self.cache), "windows": 152730, "version": 3}, out)
        verify(out, sealing=True, smoke=not formal)
        verify(out, smoke=not formal)
        return out

    def test_statistics_and_screening(self):
        from analyze_codex_repair_results import pair_stats, holm
        from analyze_controls import analyze
        x = np.array([.1 + .2] * 15)
        self.assertEqual(pair_stats(x, np.full(15, .3))["ties"], 15)
        self.assertEqual(holm([.02, .001, .8]), [.04, .003, .8])
        with self.assertRaises(FileNotFoundError):
            analyze(self.root, "controls", [2024], "1", False)

    def test_split(self):
        for joint in (False, True):
            splits = plan([1, 2, 3], joint=joint)
            self.assertEqual(len(splits), 75 if joint else 15)
            all_test = []
            for fold in splits.values():
                self.assertEqual(fold["val_subjects"], [fold["subject"] % 15 + 1])
                all_test.extend(fold["test"])
                for uid in fold["val"] + fold["train"]:
                    s, _, t = map(int, uid.split("_"))
                    self.assertNotEqual(s, fold["subject"])
                    self.assertNotIn(t, fold["held_clips"])
            self.assertEqual(len(set(all_test)), 675)
            self.assertEqual(len(all_test), 675)
        for g in GROUPS:
            self.assertEqual({LABELS[t-1] for t in g}, {0, 1, 2})

    def test_views_and_audit(self):
        fixture(self.cache, [1, 2, 3])
        base = SEEDTrials(self.cache)
        expected = {(s, z, t): (f, y, n) for s, z, t, f, y, n in zip(
            base.subject, base.session, base.trial, base.files, base.y, base.lengths)}
        with patch("src.data.seed_protocol.raw_index", side_effect=lambda _: expected.copy()):
            self.assertEqual(audit(self.cache, None, expected_windows=(int(base.lengths.sum()), 6, 8))["trials"], 675)
            expected[1, 1, 1] = ("1_1", 2, 6)
            with self.assertRaises(ValueError):
                audit(self.cache, None, expected_windows=(int(base.lengths.sum()), 6, 8))
        original = base.X[1].copy()
        prepare_view(base, "fixed", 6, 0)
        np.testing.assert_array_equal(base.X[1], original[1:7])
        self.assertTrue(base.window_mask.all())
        base = prepare_view(SEEDTrials(self.cache), "noise", 6, 111)
        other = SEEDTrials(self.cache)
        other.y[:] = 0
        other.X[other.window_mask] = 999
        prepare_view(other, "noise", 6, 111)
        np.testing.assert_array_equal(other.X, base.X)
        self.assertTrue((other.X[~other.window_mask] == 0).all())

    def test_full_size_padding(self):
        x = torch.randn(1, 265, 62, 5)
        mask = torch.arange(265)[None, :] < 185
        base = SEEDTrials(self.cache)
        with torch.no_grad():
            for name in VARIANTS:
                flags = ["--out", "unit", "--variant", name]
                if name == "R3":
                    flags += ["--lambda-temporal", ".1"]
                net = network(options(flags), base).eval()
                padded = net(x, time_mask=mask)
                exact = net(x[:, :185], time_mask=mask[:, :185])
                self.assertTrue(torch.allclose(padded, exact, atol=1e-5, rtol=1e-4), name)
                self.assertTrue(torch.isfinite(net(x[:, :180])).all(), name)

    def test_models(self):
        base = SEEDTrials(self.cache)
        for variant in ["B0", "B1", "Duration", *VARIANTS]:
            with self.subTest(variant=variant):
                out = self.exercise(variant, joint=variant == "B0")
                if variant == "R3":
                    diagnostics = json.loads((out / "epochs.jsonl").read_text())["first_batch"]
                    self.assertGreater(diagnostics["temporal_graph_grad"], 0)
                if variant in VARIANTS:
                    torch.manual_seed(11)
                    flags = ["--variant", variant, "--out", "unit"]
                    if variant == "R3":
                        flags += ["--lambda-temporal", "0.1"]
                    model = network(options(flags), base)
                    if variant == "B2":
                        ref = model.gcns[0][0].state_dict()
                    for k, v in model.gcns[0][0].state_dict().items():
                        self.assertTrue(torch.equal(ref[k], v))
                with self.assertRaises(ValueError):
                    verify(out)

    @unittest.skipUnless(os.getenv("TEST_LIBEER"), "Set TEST_LIBEER=1 for optional upstream tests")
    def test_libeer(self):
        for name in WINDOW:
            with self.subTest(name=name):
                self.exercise(name)

    def test_archive(self):
        self.out = self.root / "test"
        out = self.exercise("Duration", formal=True)
        (out / ".env").write_text("dummy")
        (out / "raw.mat").write_text("dummy")
        a, b = self.root / "a.zip", self.root / "b.zip"
        pack(out, a)
        pack(out, b)
        self.assertEqual(sha256(a), sha256(b))
        import zipfile
        with zipfile.ZipFile(a) as z:
            self.assertNotIn(".env", z.namelist())
            self.assertNotIn("raw.mat", z.namelist())

        def fake(*args):
            if args[:2] == ("release", "view"):
                return '{"assets":[]}'
            if args[0] == "api":
                return "true" if args[-1] == ".permissions.push" else "1"*40
            if args[:2] == ("release", "download"):
                (Path(args[-1]) / "evidence.zip").write_bytes(a.read_bytes())
            return ""
        with patch("archive_experiment.gh", side_effect=fake), redirect_stdout(io.StringIO()):
            publish(out)
            receipt(out, remote=True)
        with self.assertRaises(ValueError):
            verify_zip(a, "seed-v3-" + "f"*24, "1"*40, sha256(a))
        for name in ("weights/s01_g0.npz", "predictions.json", "epochs.jsonl", "run.log"):
            path = out / name
            saved = path.read_bytes()
            path.unlink()
            with self.assertRaises(ValueError):
                verify(out)
            path.write_bytes(saved + b" ")
            with self.assertRaises(ValueError):
                verify(out)
            path.write_bytes(saved)
        metrics = read(out / "metrics.json")
        metrics["mean_f1"] += 0.01
        dump(out / "metrics.json", metrics)
        with self.assertRaises(ValueError):
            verify(out, sealing=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

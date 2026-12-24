"""Host regressions. No Torch, compiler, network or NPU required."""

import importlib
import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/tla-kernels"
sys.path.insert(0, str(SKILL / "scripts"))
bench = importlib.import_module("bench")
measure = importlib.import_module("measure")
probe = importlib.import_module("probe")
tiles = importlib.import_module("tiles")


class Install(unittest.TestCase):
    def test_package(self):
        entry = (SKILL / "SKILL.md").read_text()
        _, meta, body = entry.split("---", 2)
        fields = dict(line.split(": ", 1) for line in meta.splitlines() if ": " in line)
        self.assertEqual(fields["name"], SKILL.name)
        self.assertTrue(0 < len(fields["description"]) <= 1024)
        self.assertEqual(json.loads((ROOT / "evals/evals.json").read_text())["skill_name"], SKILL.name)
        for ref in (SKILL / "references").glob("*.md"):
            self.assertIn(f"references/{ref.name}", body)
        for f in SKILL.rglob("*.py"):
            compile(f.read_text(), str(f), "exec")

    def test_portable_links(self):
        for file in ROOT.rglob("*.md"):
            body = re.sub(r"```.*?```", "", file.read_text(), flags=re.S)
            for link in re.findall(r"\[[^\]\n]+\]\(([^)]+)\)", body):
                if link.startswith(("https://", "#")):
                    continue
                target = (file.parent / link.split("#")[0]).resolve()
                self.assertTrue(target.is_file(), str(target))
                if file.is_relative_to(SKILL):
                    self.assertTrue(target.is_relative_to(SKILL))

    def test_probe_contract(self):
        def example(src, dst, index, mask=None, _semantic=None):
            pass

        mod = SimpleNamespace(simd=SimpleNamespace(vscatter=example))
        self.assertEqual(probe.describe(mod, "tla.simd.vscatter", False)["signature"], "(src, dst, index, mask=None)")
        self.assertIsNone(probe.describe(mod, "vbs", False))
        with self.assertRaises(ValueError):
            probe.lookup(mod, "__dict__")


class Scheduling(unittest.TestCase):
    def test_shapes(self):
        for op, shapes in bench.DEFAULTS.items():
            for shape in shapes:
                bench.validate(op, shape)
        for op, shape in [
            ("softmax", (127, 193)),
            ("gemm", (129, 511, 256)),
            ("gemm", (0, 64, 64)),
            ("topk", (127, 640, 8)),
            ("topk", (1, 64, 128)),
            ("projection", (64, 128, 64)),
            ("softmax", (2**26, 64)),
        ]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                bench.validate(op, shape)

    def test_tail_schedule(self):
        # Shape-only stand-in for the host binder. No Torch or device is needed.
        class Matrix:
            def __init__(self, shape):
                self.shape = shape

            def __getitem__(self, key):
                return Matrix((self.shape[0] - key.start, self.shape[1]))

            def new_empty(self, shape):
                return Matrix(shape)

            new_zeros = new_empty

        for m in (1, 15, 16, 17, 63, 65, 127, 129):
            calls = []

            def bind(kernel, grid, x, w, y, tasks, n, k, bm, bn, bk, *extra):
                calls.append((grid, x.shape, y.shape, tasks, bm))

            bench.bind_tail(None, (Matrix((m, 128)), Matrix((128, 128))), Matrix((m, 128)), m - m % 64, 4, "tla", bind)
            padded = (m % 64 + 15) // 16 * 16
            tasks = padded // 16 * 2
            self.assertEqual(calls, [(min(4, tasks), (padded, 128), (padded, 128), tasks, 16)])

    def test_footprint(self):
        result = tiles.estimate((1024, 1024, 1024), (128, 128, 64), 28)
        self.assertEqual((result["tasks"], result["waves"], result["last_wave"]), (64, 3, 8))
        self.assertEqual(result["l1_bytes"], 65536)
        self.assertFalse(tiles.estimate((129, 256, 256), (64, 64, 64), 8)["paired_k_eligible"])
        self.assertFalse(tiles.estimate((64, 64, 192), (64, 64, 64), 8)["paired_k_eligible"])
        with self.assertRaises(ValueError):
            tiles.estimate((1, 64, 64), (64, 64, 64), 0)

    def test_runtime_grid_and_k_guard(self):
        calls = []

        class Kernel:
            def __getitem__(self, grid):
                return lambda *args, **kw: calls.append((grid[0], args, kw))

        kernels = SimpleNamespace(gemm=Kernel(), paired_k=Kernel(), softmax=Kernel(), projection=Kernel())

        def run(op, shape, cores):
            device = {"cube": cores, "vector": cores * 2}
            with patch.object(bench.importlib, "import_module", return_value=kernels):
                launchers = list(bench.launches(op, shape, (), None, device, "tla"))
            for _, fn in launchers:
                fn()
            return launchers

        choices = run("gemm", (256, 256, 64), 3)
        self.assertTrue(all("paired" not in label for label, _ in choices))
        self.assertEqual([x[0] for x in calls], [3, 3])
        calls.clear()
        run("softmax", (29, 256), 5)
        self.assertEqual([x[0] for x in calls], [10, 10, 20, 20])
        self.assertEqual([x[1][-1] for x in calls], [False, True, False, True])
        calls.clear()
        run("projection", (64, 64, 128), 7)
        self.assertEqual(calls[0][0], 1)


class Timing(unittest.TestCase):
    def test_sequence(self):
        order = []

        def timer(fn, repeats, npu):
            order.append(fn)
            return 9 if fn == "base" else 6

        with patch.object(measure, "time_block", timer):
            out = measure.compare("base", "test", None, rounds=4)
        self.assertEqual(order, ["base", "test", "test", "base"] * 2)
        self.assertEqual(out["paired_speedup"], 1.5)
        self.assertTrue(out["meets_target"])

    def test_reversal(self):
        result = measure.paired([2, 0.9] * 4, [1] * 8)
        self.assertGreater(result["paired_speedup"], 1.1)
        self.assertFalse(result["meets_target"])
        for invalid in ([0, 1], [1], [1, float("nan")], [1, float("inf")]):
            with self.assertRaises(ValueError):
                measure.paired(invalid, [1, 1])


if __name__ == "__main__":
    unittest.main()

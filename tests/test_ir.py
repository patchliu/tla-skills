"""Check the text-stage exporter. Optionally audit the actual GEMM lowering."""

import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/tla-kernels/scripts"
sys.path.insert(0, str(SCRIPTS))
from ir import save_ir


class Export(unittest.TestCase):
    def test_fresh_text_only(self):
        kernel = SimpleNamespace(asm={"ttir": "module {}", "ttadapter": b"adapter", "npubin": b"binary"})
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "ir"
            self.assertEqual(save_ir(kernel, root), ["ttir", "ttadapter"])
            self.assertEqual({p.name for p in root.iterdir()}, {"ttir.mlir", "ttadapter.mlir"})
            self.assertEqual((root / "ttadapter.mlir").read_text(), "adapter")
            with self.assertRaises(FileExistsError):
                save_ir(kernel, root)

    def test_missing_stages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "ir"
            with self.assertRaisesRegex(ValueError, "npubin"):
                save_ir(SimpleNamespace(asm={"npubin": b"ok"}), root)
            self.assertFalse(root.exists())
            self.assertEqual(save_ir(SimpleNamespace(asm={"ttir": "module {}"}), root), ["ttir"])


@unittest.skipUnless(os.getenv("TLA_EXAMPLE_IR"), "set TLA_EXAMPLE_IR to a GEMM --ir-dir")
class GemmLowering(unittest.TestCase):
    def test_first_k_only(self):
        # Target the printed TTAdapter form of the documented toolchain.
        root = Path(os.environ["TLA_EXAMPLE_IR"])
        checked = 0
        for line in (root / "index.jsonl").read_text().splitlines():
            entry = json.loads(line)
            if entry["kernel"] not in ("gemm", "paired_k"):
                continue
            params = entry["constexpr"]
            if params["K"] <= params["BK"]:
                continue
            with self.subTest(folder=entry["folder"]):
                text = (root / entry["folder"] / "ttadapter.mlir").read_text()
                constants = dict(re.findall(r"(%\w+) = arith.constant (true|false)\b", text))
                ops = [line for line in text.splitlines() if "hivm.hir.mmadL1 " in line]
                self.assertGreaterEqual(len(ops), 2)
                flags = [op.split("ins(")[1].split(",")[2].strip() for op in ops]
                self.assertEqual([constants.get(f) for f in flags], ["true"] + ["false"] * (len(ops) - 1))
                checked += 1
        self.assertGreater(checked, 0, "include at least one multi-K GEMM")


if __name__ == "__main__":
    unittest.main()

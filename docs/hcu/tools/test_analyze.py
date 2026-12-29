"""Mutation tests on throwaway copies. Never modify the evidence directory."""

from pathlib import Path
import tempfile
import unittest

from analyze import timing

SOURCE = Path(__file__).resolve().parents[1] / "evidence/S3/raw"


class OrderTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("forward-0.log", "reverse-0.log"):
            (self.root / name).write_bytes((SOURCE / name).read_bytes())
        self.reverse = self.root / "reverse-0.log"

    def analyze(self):
        return timing(self.root, 0, "S3", 1769)

    def test_original(self):
        self.assertEqual(len(self.analyze()), 12)

    def test_forward_as_reverse(self):
        self.reverse.write_bytes((self.root / "forward-0.log").read_bytes())
        with self.assertRaisesRegex(ValueError, "reverse.*TIME"):
            self.analyze()

    def test_late_swap(self):
        lines = self.reverse.read_text().splitlines()
        lines[-2:] = reversed(lines[-2:])
        self.reverse.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "reverse.*TIME"):
            self.analyze()

    def test_tag_phase(self):
        log = self.reverse.read_text()
        self.reverse.write_text(
            log.replace("TIME 1 1 ", "TIME 1 x ")
            .replace("TIME 1 0 ", "TIME 1 1 ")
            .replace("TIME 1 x ", "TIME 1 0 ")
        )
        with self.assertRaisesRegex(ValueError, "reverse.*TIME"):
            self.analyze()

    def test_truncated(self):
        self.reverse.write_text("\n".join(self.reverse.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "reverse.*TIME"):
            self.analyze()

    def test_nonfinite(self):
        self.reverse.write_text(self.reverse.read_text().rsplit(" ", 1)[0] + " inf\n")
        with self.assertRaisesRegex(ValueError, "reverse.*TIME"):
            self.analyze()


class DeviceCounterTest(unittest.TestCase):
    def test_reject_pilot_wave_contamination(self):
        import csv
        from extended import validate

        base = SOURCE.parents[1]
        with (base / "S6/extra/lanes-1769-0/out.csv").open() as f:
            bad = next(csv.DictReader(f))
        with (base / "S1/pmc.csv").open() as f:
            ref = next(csv.DictReader(f))
        with self.assertRaisesRegex(ValueError, "SQ_WAVES"):
            validate(bad, 1, 1769, 0, ref)
        bad["SQ_WAVES"] = "53070"
        bad["SQ_ACTIVE_INST_VALU"] = ref["SQ_ACTIVE_INST_VALU"]
        bad["SQ_INSTS_VMEM_RD"] = ref["SQ_INSTS_VMEM_RD"]
        with self.assertRaisesRegex(ValueError, "SQ_INSTS_VMEM_WR"):
            validate(bad, 1, 1769, 0, ref)

    def test_store_models(self):
        from diagnostics import predict

        for mode, delta in [(0, 159120), (1, 720)]:

            def writes(v):
                return predict(v, 1769, mode)["SQ_INSTS_VMEM_WR"]

            self.assertEqual(writes(8) - writes(9), delta)
            self.assertEqual(writes(11) - writes(12), 159210)

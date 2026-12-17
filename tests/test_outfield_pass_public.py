"""The published decision and label logic can be checked without the match archives."""
from pathlib import Path
import subprocess
import sys
import unittest

STUDY = Path(__file__).resolve().parents[1] / "results" / "outfield_pass_20261217"


class OutfieldPassPublication(unittest.TestCase):
    def test_aggregate_evidence(self):
        subprocess.run([sys.executable, "-B", "verify_public.py"], cwd=STUDY, check=True)

    def test_phase3_synthetic_cases(self):
        subprocess.run([sys.executable, "-B", "test_phase3.py"], cwd=STUDY / "phase3", check=True)


if __name__ == "__main__":
    unittest.main()

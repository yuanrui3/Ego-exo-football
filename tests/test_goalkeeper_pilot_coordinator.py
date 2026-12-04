import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import psutil

from src import goalkeeper_pilot_coordinator as co


class CoordinatorSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def test_refuses_live_duplicate_and_replaces_stale_lock(self):
        co.init_run(self.run_dir, smoke=True)
        run = co.Run(self.run_dir)
        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            proc = psutil.Process(sleeper.pid)
            co.atomic_json(run.lock_path, {"pid": sleeper.pid, "create_time": proc.create_time()})
            with self.assertRaises(co.LockHeld):
                run.acquire()
        finally:
            sleeper.kill()
            sleeper.wait()
        run.acquire()
        lock = json.loads(run.lock_path.read_text())
        self.assertEqual(lock["pid"], psutil.Process().pid)
        events = [json.loads(line)["event"] for line in run.log_path.read_text().splitlines()]
        self.assertIn("stale_lock_replaced", events)
        run.release()
        self.assertFalse(run.lock_path.exists())

    def test_registration_tamper_is_detected(self):
        co.init_run(self.run_dir, smoke=True)
        run = co.Run(self.run_dir)
        co.verify_registration(run)
        protocol = json.loads((self.run_dir / "protocol_registered.json").read_text())
        protocol["evaluator"]["primary_dt"] = 0.02
        co.atomic_json(self.run_dir / "protocol_registered.json", protocol)
        with self.assertRaises(co.IntegrityError):
            co.verify_registration(run)

    def test_init_refuses_existing_run_directory(self):
        co.init_run(self.run_dir, smoke=True)
        with self.assertRaises(FileExistsError):
            co.init_run(self.run_dir, smoke=True)


if __name__ == "__main__":
    unittest.main()

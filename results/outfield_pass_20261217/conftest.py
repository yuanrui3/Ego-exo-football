"""Standalone historical scripts need separate processes and local research archives.

Many use the same module names. Avoid loading these into the application's
pytest import path. The public regression suite invokes the standalone
Phase 3 tests and offline verifier in independent Python processes.
"""
from pathlib import Path

collect_ignore = [str(p) for p in Path(__file__).parent.iterdir() if p.is_dir()]

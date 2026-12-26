"""Source/frozen child dispatch contracts for number provenance."""

from __future__ import annotations

import unittest

from rubik_engine.runs.number_provenance_worker import WORKER_LAUNCH, worker_command


class NumberProvenanceWorkerCommandTests(unittest.TestCase):
    def test_source_mode_uses_import_launcher(self):
        self.assertEqual(worker_command("python", frozen=False), ["python", "-c", WORKER_LAUNCH])

    def test_frozen_mode_uses_explicit_rubik_subcommand(self):
        self.assertEqual(worker_command("rubik.exe", frozen=True), ["rubik.exe", "number-provenance"])


"""Offline smoke test for the one-pass kappa sweep (no Grid2Op required)."""
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from causal36.common import save_json, write_csv_no_header
from causal36.evaluate import evaluate_kappa_sweep


class KappaSweepTest(unittest.TestCase):
    def test_sweep_saves_separate_reports_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            n = 4
            save_json(out / "grid_metadata.json", {"n_line": n})
            matrix_dir = out / "causal_results_csv" / "mask_0.5"
            matrix_dir.mkdir(parents=True)
            B = np.array([
                [0.0, 0.0, 0.0, 0.0],
                [0.9, 0.0, 0.0, 0.0],
                [0.2, 0.7, 0.0, 0.0],
                [0.0, 0.1, 0.8, 0.0],
            ])
            for line_id in range(n):
                write_csv_no_header(
                    matrix_dir / f"causal_B_anomaly_F{line_id:04d}.csv", B
                )
            trace_dir = out / "test_cascade_data"
            trace_dir.mkdir()
            histories = [[0, 1, 2], [1, 2, 3], [0, 2, 3], [2, 3, 1]]
            (trace_dir / "cascades.jsonl").write_text(
                "\n".join(json.dumps({"failures": x}) for x in histories),
                encoding="utf-8",
            )
            output = StringIO()
            with redirect_stdout(output):
                summary = evaluate_kappa_sweep(
                    out, mask=0.5, fractions=[0.25, 0.5, 0.75],
                    progress_every=2, progress_seconds=0.1,
                )
            self.assertEqual(len(summary["results"]), 3)
            self.assertIn("Progress", output.getvalue())
            for kappa in (0.25, 0.5, 0.75):
                self.assertTrue((out / f"evaluation_mask_0.5_kappa_{kappa:g}.json").exists())
            self.assertTrue((out / "evaluation_sweep_mask_0.5.json").exists())
            self.assertTrue((out / "evaluation_sweep_mask_0.5.csv").exists())
            self.assertTrue((out / "evaluation_sweep_mask_0.5.png").exists())
            self.assertTrue(all(0 <= r["micro_hit_rate"] <= 1 for r in summary["results"]))
            self.assertTrue(all("random_hit_rate_candidate_matched" in r for r in summary["results"]))


if __name__ == "__main__":
    unittest.main()

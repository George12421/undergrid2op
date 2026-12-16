"""Offline full-flow test: synthetic anomalies -> fitted CSV -> evaluation.
NOT a Grid2Op AC-physics integration test.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from causal36.common import save_json, write_csv_no_header, read_square_matrix
from causal36.fit import fit_all
from causal36.evaluate import evaluate


class SyntheticPipelineTest(unittest.TestCase):
    def test_fit_and_evaluate_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            n = 4
            save_json(output / "grid_metadata.json", {"n_line": n})
            adjacency = np.ones((n,n)) - np.eye(n)
            write_csv_no_header(output/"physical_line_topology.csv", adjacency)
            (output / "anomaly_data_npz").mkdir()
            rng = np.random.default_rng(2024)
            B = np.array([[0.,0.12,0.,0.], [0.,0.,-0.3,0.],
                          [0.,0.,0.,0.2],[-0.15,0.,0.,0.]])
            E = rng.laplace(size=(n,400))
            X = np.linalg.solve(np.eye(n)-B, E)
            # both outage conditions use varied synthetic anomaly data
            for k in (0,1):
                np.savez_compressed(output/"anomaly_data_npz"/f"anomaly_F{k:04d}.npz",
                                    anomalyMatrix=X + .0001*rng.standard_normal(X.shape))
            result = fit_all(output,[1.0,0.3],iterations=40,threshold=.01,seed=2024,min_samples=12)
            self.assertEqual(sum(v["status"]=="ok" for v in result.values()),2)
            for k in (0,1):
                read_square_matrix(output/"causal_results_csv"/"mask_0.3"/
                                   f"causal_B_anomaly_F{k:04d}.csv", n)
            test_dir = output/"test_cascade_data"
            test_dir.mkdir()
            with (test_dir/"cascades.jsonl").open("w",encoding="utf-8") as stream:
                for history in ([0,2,1], [1,0,3], [0,3]):
                    stream.write(json.dumps({"failures": history})+"\n")
            report = evaluate(output,mask=.3,fraction=.5,seed=2025)
            self.assertGreater(report["evaluated_transitions"],0)
            self.assertTrue(0 <= report["micro_hit_rate"] <=1)


if __name__ == '__main__':
    unittest.main()

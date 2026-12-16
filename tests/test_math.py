import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import laplace
from scipy.linalg import inv

from causal36.common import line_adjacency, line_graph, check_non_islanding, anomaly, read_square_matrix, write_csv_no_header
from causal36.sampling import lhs_sample, allocate_balancing
from causal36.fit import sparse_ica, unmixing_to_b, apply_physical_mask
from causal36.cpath import cpath_predict, intervene_on_previous_failures, path_effects


class TestPhysicsAndCausality(unittest.TestCase):
    def test_line_adjacency_keeps_parallel_lines(self):
        meta = dict(n_sub=3, line_or_to_subid=[0,0,1], line_ex_to_subid=[1,1,2])
        A = line_adjacency(meta)
        self.assertEqual(A.shape, (3,3))
        self.assertEqual(A[0,1], 1)
        self.assertTrue(check_non_islanding(line_graph(meta), 0))
        self.assertFalse(check_non_islanding(line_graph(meta), 2))

    def test_lhs(self):
        s = lhs_sample(100, seed=11)
        self.assertEqual(s.shape, (100,2))
        self.assertTrue(np.all((s[:,0] >=0.9) & (s[:,0] <=1.1)))
        self.assertTrue(np.all((s[:,1] >=0) & (s[:,1] <=1)))

    def test_balancing(self):
        p = np.array([25.,25.,10.]); lo=np.zeros(3); hi=np.full(3,100.)
        ans = allocate_balancing(20., p, lo, hi, np.array([1,1,0],bool))
        np.testing.assert_allclose(ans, [35.,35.,10.])
        self.assertIsNone(allocate_balancing(500., p, lo, hi, np.array([1,1,0],bool)))

    def test_anomaly_equation_and_orientation(self):
        class Obs: pass
        a, b = Obs(), Obs()
        a.p_or=[20.,-40.]; b.p_or=[0.,-50.]
        np.testing.assert_allclose(anomaly(a,b,[100.,100.]), [-0.2,0.1])
        B = np.zeros((4,4))
        B[1,0] = .6  # line 0 -> line 1
        B[2,1] = -.5 # line 1 -> line 2
        B[2,0] = .1
        B[3,2] = 0.2
        effects = path_effects(B,0,max_hops=3)
        self.assertAlmostEqual(effects[1],.6)
        self.assertAlmostEqual(effects[2],-.2)
        self.assertAlmostEqual(effects[3],-.04)
        candidates, scores = cpath_predict(B,[0],top_fraction=.5)
        self.assertEqual(candidates,[1,2])
        altered = intervene_on_previous_failures(B,[1,0])
        self.assertTrue(np.allclose(altered[1],0))

    def test_mask_and_headerless_csv(self):
        B = np.array([[0., .7],[-.2,0.]])
        A = np.zeros((2,2))
        np.testing.assert_allclose(apply_physical_mask(B,A,.5),B*.5)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'b.csv'
            write_csv_no_header(p,B)
            np.testing.assert_allclose(read_square_matrix(p,2),B)

    def test_sparse_ica_output_consistency(self):
        rng=np.random.default_rng(47)
        n=4
        B=np.array([[0,.2,0,0],[0,0,-.2,0],[0,0,0,.13],[-.13,0,0,0]])
        E=rng.laplace(size=(n,450))
        X = np.linalg.solve(np.eye(n)-B,E)
        W, info = sparse_ica(X, steps=60)
        self.assertEqual(W.shape,(n,n))
        learned, quality = unmixing_to_b(W)
        self.assertEqual(learned.shape, (n,n))
        self.assertTrue(np.isfinite(learned).all())
        self.assertTrue(np.allclose(learned.diagonal(),0.))
        self.assertGreaterEqual(quality['B_nonzero'],0)


if __name__ == '__main__':
    unittest.main()

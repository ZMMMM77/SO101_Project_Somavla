import unittest
import numpy as np
from vla.temporal import TemporalEnsemble


class TemporalTest(unittest.TestCase):
    def test_fractional_and_window(self):
        te = TemporalEnsemble()
        for k, t in enumerate([0, 1.5, 3, 7.5, 8, 10]):
            seq = np.arange(50)[:, None] + t + np.arange(6) + k
            out = te.update(int(t*1e8), seq)
            self.assertEqual(te.ready, k >= 4)
            np.testing.assert_allclose(out[0], t+np.arange(6)+np.mean(range(max(0,k-4), k+1)))
        self.assertEqual(len(out), 41)

    def test_expired_and_invalid(self):
        te = TemporalEnsemble()
        a = np.ones((50,6))
        te.update(0, a)
        np.testing.assert_array_equal(te.update(5_000_000_000, 2*a), 2*a)
        self.assertFalse(te.ready)
        with self.assertRaises(ValueError):
            te.update(5_000_000_000, a)
        with self.assertRaises(ValueError):
            te.update(6_000_000_000, a*np.nan)

    def test_ten_hz(self):
        te = TemporalEnsemble()
        x = np.random.default_rng(42).normal(size=(10,50,6))
        for i,c in enumerate(x):
            out = te.update(i*100_000_000, c)
            np.testing.assert_allclose(out[0], np.mean([x[i-j,j] for j in range(min(5,i+1))],axis=0))


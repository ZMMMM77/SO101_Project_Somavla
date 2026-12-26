import unittest
import numpy as np
from vla.action_queue import sample, PERIOD, MAX_AGE, PreviewQueue


class QueueTest(unittest.TestCase):
    def test_frame_age(self):
        x = np.arange(50)[:, None]*np.ones((1,6))
        np.testing.assert_allclose(sample(x,3*PERIOD),3)
        np.testing.assert_allclose(sample(x,MAX_AGE),7.5)
        self.assertIsNone(sample(x,MAX_AGE+1))
        self.assertIsNone(sample(x,-1))
        self.assertIsNone(sample(x[:2],PERIOD+1))

    def test_replacement(self):
        q = PreviewQueue()
        q.worker = object()  # exercise producer without the timer
        x = np.zeros((10,6))
        q.replace(10,x)
        q.replace(20,x+1)
        np.testing.assert_equal(q.plan[1],x+1)
        with self.assertRaises(ValueError):
            q.replace(19,x)
        q.replace(30,None)
        self.assertIsNone(q.plan)


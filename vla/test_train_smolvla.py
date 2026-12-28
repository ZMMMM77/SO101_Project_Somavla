import unittest

import numpy as np

from vla.compare_checkpoints import errors
from vla.train_smolvla import split_episodes


class TrainingPlanTest(unittest.TestCase):
    def test_holds_out_one_episode_of_each_position(self):
        training, held_out = split_episodes(56, exclude=range(6))
        self.assertEqual(held_out, [15, 25, 35, 45, 55])
        self.assertEqual(len(training), 45)
        self.assertFalse(set(training) & {*held_out, *range(6)})

    def test_small_or_wrong_selection(self):
        self.assertEqual(split_episodes(6), (list(range(6)), []))
        self.assertEqual(split_episodes(20, holdout_every=0)[1], [])
        with self.assertRaisesRegex(ValueError, "not \\[6\\]"):
            split_episodes(6, exclude=[6])
        with self.assertRaisesRegex(ValueError, "No episodes"):
            split_episodes(2, exclude=[0, 1])

    def test_errors_ignore_padding(self):
        recorded = np.zeros((50, 6))
        predicted = np.ones((50, 6))
        predicted[5:] = 100
        padded = np.arange(50) >= 5
        result = errors(predicted, recorded, padded, np.full(6, 3.0))
        self.assertEqual(result["arm_first_second"], 1.0)
        self.assertEqual(result["arm_full"], 1.0)
        self.assertEqual(result["arm_if_still"], 3.0)


if __name__ == "__main__":
    unittest.main()

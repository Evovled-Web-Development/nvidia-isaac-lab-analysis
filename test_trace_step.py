import unittest
from trace_step import State, step


class TransitionTests(unittest.TestCase):
    def test_rate(self):
        self.assertAlmostEqual(step(State(1, .2, -.5, 1), 1).reward, .95 / 60)

    def test_reset_keeps_failure(self):
        t = step(State(-3.1), 17)
        self.assertTrue(t.terminated)
        self.assertFalse(t.truncated)
        self.assertAlmostEqual(t.reward, -2 / 60)
        self.assertEqual(t.before_reset.x, -3.1)
        self.assertEqual(t.next_obs.x, 0)

    def test_timeout(self):
        self.assertFalse(step(State(), 299).truncated)
        t = step(State(1), 300)
        self.assertTrue(t.truncated)
        self.assertFalse(t.terminated)
        self.assertEqual(t.next_obs.x, 0)

    def test_continuing_row(self):
        state = State(2, 1.7)
        self.assertEqual(step(state, 3).next_obs, state)

    def test_one_second(self):
        for d in (1, 2, 4):
            self.assertAlmostEqual(step(State(), 1, d).reward * (120 // d), 1)

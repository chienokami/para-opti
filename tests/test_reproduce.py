import unittest
import numpy as np
from reproduce import objective, audit, verify_integrity

class BenchmarkTests(unittest.TestCase):
    def test_initial_condition_excluded(self):
        obs = {'pressure': np.ones((2,3))*1e5, 'velocity': np.ones((2,3))}
        p = obs['pressure'].copy(); q = obs['velocity'].copy()
        p[:,0] = 1e12; q[:,0] = 1e-20
        self.assertEqual(objective(p,q,obs), 0)

    def test_decade_flux_error(self):
        obs = {'pressure': np.ones((2,3))*1e5, 'velocity': np.ones((2,3))}
        self.assertAlmostEqual(objective(obs['pressure'], obs['velocity']*10, obs), 1)

    def test_released_results(self):
        verify_integrity()
        summary, *_ = audit()
        self.assertEqual(summary['active_calls_including_training'], 373)
        self.assertLess(summary['active_objective'], 1e-4)

if __name__ == '__main__':
    unittest.main()

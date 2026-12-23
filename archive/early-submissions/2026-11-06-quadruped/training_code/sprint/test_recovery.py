"""Deterministic recovery schedule tests, including the actual JIT/vmap code path."""
import unittest

import jax
import jax.numpy as jp
import numpy as np
import torch

from command_curriculum import sprint_command
from return_targets import timeout_values


class RecoveryTests(unittest.TestCase):
    def command(self, kind, age, rate=0.0, previous=None):
        cruise = jp.array([6.2, 0.0, 0.0])
        return np.asarray(sprint_command(cruise, age, 100, 250, kind, rate,
                                        cruise if previous is None else jp.array(previous), .02))

    def test_stop_hold_restart(self):
        np.testing.assert_allclose(self.command(0, 99), [6.2, 0, 0])
        np.testing.assert_allclose(self.command(0, 100), [0, 0, 0])
        np.testing.assert_allclose(self.command(0, 349), [0, 0, 0])
        np.testing.assert_allclose(self.command(0, 350), [6.2, 0, 0])

    def test_turn_and_downshift(self):
        np.testing.assert_allclose(self.command(1, 100), [2, 0, 0])
        np.testing.assert_allclose(self.command(2, 100), [6.2, 0, .25])
        np.testing.assert_allclose(self.command(3, 100), [6.2, 0, -.25])
        np.testing.assert_allclose(self.command(2, 151), [6.2, 0, 0])

    def test_ramp_crosses_old_gear_boundary(self):
        previous = [6.2, 0, 0]
        speeds = []
        for age in range(100, 350):
            previous = self.command(0, age, 2., previous)
            speeds.append(previous[0])
        self.assertTrue(any(3.8 < x < 4.02 for x in speeds))
        self.assertAlmostEqual(speeds[-1], 0., places=6)
        self.assertLessEqual(float(np.max(np.abs(np.diff(speeds)))), .040001)

    def test_sustained_unchanged(self):
        np.testing.assert_allclose(self.command(-1, 150), [6.2, 0, 0])

    def test_batch_compilation(self):
        f = jax.jit(jax.vmap(lambda k: sprint_command(jp.array([6.2, 0., 0.]), 100,
                     100, 250, k, 0., jp.array([6.2, 0., 0.]), .02)))
        out = np.asarray(f(jp.array([-1, 0, 1, 2, 3])))
        self.assertEqual(out.shape, (5, 3))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[:, 0], [6.2, 0, 2, 6.2, 6.2])

    def test_terminal_failure_does_not_poison_returns(self):
        def value(x):
            self.assertTrue(torch.isfinite(x).all())
            return x[:,0]
        final = torch.tensor([[7.,1.],[float('nan'),1.],[19.,1.]])
        result = timeout_values(value,final,torch.tensor([1.,0.,0.]))
        torch.testing.assert_close(result,torch.tensor([7.,0.,0.]))
        self.assertTrue(torch.isfinite(result).all())

    def test_timeout_uses_estimated_phase_of_final_actor_history(self):
        # The environment clock is .3/.4; the actual next policy phase is .8/.6.
        # A reset observation would have different history and must not be used.
        critic=torch.tensor([[1.,2.,.3,.4,1.],[1.,2.,.2,.3,1.]])
        actor=torch.tensor([[.8,.6],[.9,.1]])
        result=timeout_values(lambda x:x[:,-3],critic,torch.ones(2),
                              phase_fn=lambda x:x,final_actor=actor,closed=torch.tensor([True,False]))
        torch.testing.assert_close(result,torch.tensor([.8,.2]))


if __name__ == '__main__':
    unittest.main()

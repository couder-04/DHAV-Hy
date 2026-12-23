"""Integration regression: use the final state, never the reset state, for timeout value."""
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import jax.numpy as jp
import torch
import numpy as np
import constants as C
from env import MjxEnv


def main():
    C.SPRINT_CMD_PROB=1.0
    C.SPRINT_AT_FRONTIER_PROB=1.0
    C.SPRINT_TRANSITION_PROB=1.0
    C.SPRINT_YAW_PROB=0.0
    C.SPRINT_ABRUPT_PROB=1.0
    C.RSI_PROB=0.0
    env=MjxEnv(2,device='cpu',seed=90)
    env.set_level(1.0)
    env.reset()
    s=env.state
    dq=s.dx.qvel.at[:,jp.array(env.wheel_dofs)].set(40.0)
    expected=env._limit_action(jp.zeros(16),dq[0,6:22])
    env.state=s._replace(step=jp.zeros_like(s.step),dx=s.dx.replace(qvel=dq))
    env.step(torch.zeros(2,16))
    np.testing.assert_allclose(np.asarray(env.state.prev_act[0]),np.asarray(expected),atol=1e-6)
    np.testing.assert_allclose(np.asarray(env.state.hist[0,-1,41:57]),np.asarray(expected),atol=1e-6)
    s=env.state
    # Force a timeout on the same step as the first visible stop command.
    env.state=s._replace(step=jp.full_like(s.step,C.EPISODE_STEPS-1),
                         profile_step=s.run_steps-1,maneuver_kind=jp.zeros_like(s.maneuver_kind),
                         command_accel=jp.zeros_like(s.command_accel))
    _,reset_critic,_,_,terminated,truncated,metrics=env.step(torch.zeros(2,16))
    assert not terminated.any(), 'fixture fell before timeout'
    assert truncated.all(), 'fixture did not reach a timeout'
    final=metrics['terminal_critic_obs']
    final_actor=metrics['terminal_actor_obs'].reshape(2,C.HISTORY_LEN,C.ONE_STEP_OBS)
    assert torch.isfinite(final).all()
    assert torch.allclose(final[:,0],torch.zeros(2)), 'final-state stop command lost'
    assert torch.allclose(final_actor[:,-1,0],torch.zeros(2)), 'bootstrap actor history came from reset'
    assert (reset_critic[:,0]>4).all(), 'fixture reset was not a fresh high-speed command'
    assert not torch.allclose(final,reset_critic), 'timeout value would use the reset state'
    _,_,_,_,_,_,phase_metrics=env.step(torch.zeros(2,16),torch.tensor([[1.,0.],[1.,0.]]))
    torch.testing.assert_close(phase_metrics['phase_used'],torch.full((2,),.25))
    print('ACTION HISTORY, FINAL-STATE SEPARATION AND CONTROLLER-PHASE ALIGNMENT PASSED',flush=True)


if __name__=='__main__':
    main()

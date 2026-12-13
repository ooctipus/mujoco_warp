# Copyright 2026 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""The fused per-world Newton solve against the batched solve."""

import numpy as np
import warp as wp
from absl.testing import absltest
from absl.testing import parameterized

import mujoco_warp as mjw
from mujoco_warp import test_data
from mujoco_warp._src import solver_fused

_LEGGED = """
<mujoco>
  <option cone="pyramidal" solver="Newton" integrator="implicitfast" iterations="100" tolerance="1e-8"/>
  <worldbody>
    <geom type="plane" size="5 5 .1"/>
    <body pos="0 0 .33">
      <freejoint/>
      <geom type="box" size=".3 .15 .05" mass="10"/>
      <body pos=".25 .12 0">
        <joint axis="0 1 0" range="-.8 .8" damping=".5" frictionloss=".3"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.15" size=".03"/>
        <body pos="0 0 -.15">
          <joint axis="0 1 0" range="-1.5 .2" damping=".5" armature=".02"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.14" size=".025"/>
          <geom type="sphere" pos="0 0 -.14" size=".03"/>
        </body>
      </body>
      <body pos="-.25 .12 0">
        <joint axis="0 1 0" range="-.8 .8" damping=".5" frictionloss=".3"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.15" size=".03"/>
        <body pos="0 0 -.15">
          <joint axis="0 1 0" range="-.2 1.5" damping=".5" armature=".02"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.14" size=".025"/>
          <geom type="sphere" pos="0 0 -.14" size=".03"/>
        </body>
      </body>
      <body pos=".25 -.12 0">
        <joint axis="0 1 0" range="-.8 .8" damping=".5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.15" size=".03"/>
        <body pos="0 0 -.15">
          <joint axis="0 1 0" range="-1.5 .2" damping=".5"/>
          <geom type="sphere" pos="0 0 -.14" size=".03"/>
        </body>
      </body>
      <body pos="-.25 -.12 0">
        <joint axis="0 1 0" range="-.8 .8" damping=".5"/>
        <geom type="capsule" fromto="0 0 0 0 0 -.15" size=".03"/>
        <body pos="0 0 -.15">
          <joint axis="0 1 0" range="-.2 1.5" damping=".5"/>
          <geom type="sphere" pos="0 0 -.14" size=".03"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class SolverFusedTest(parameterized.TestCase):
  def tearDown(self):
    solver_fused.set_fused_solve(False)
    super().tearDown()

  @parameterized.parameters(True, False)
  def test_fused_matches_batched(self, warmstart):
    _, _, m, d = test_data.fixture(xml=_LEGGED, qpos_noise=0.3, qvel_noise=0.5, nworld=64)
    if not warmstart:
      m.opt.disableflags |= mjw.DisableBit.WARMSTART
    # Settle a few steps so the warmstart is meaningful and some worlds are in contact.
    for _ in range(5):
      mjw.step(m, d)

    solver_fused.set_fused_solve(False)
    mjw.forward(m, d)
    expected = {name: getattr(d, name).numpy().copy() for name in ("qacc", "qfrc_constraint", "solver_niter")}
    expected_force = d.efc.force.numpy().copy()
    nefc = d.nefc.numpy()
    self.assertGreater(int(nefc.max()), 0)

    solver_fused.set_fused_solve(True)
    self.assertTrue(solver_fused.supports_fused_solve(m, d))
    mjw.forward(m, d)
    wp.synchronize()

    scale = np.abs(expected["qacc"]).max(axis=1, keepdims=True) + 1.0
    np.testing.assert_allclose(d.qacc.numpy() / scale, expected["qacc"] / scale, atol=2e-4)
    np.testing.assert_allclose(d.qfrc_constraint.numpy() / scale, expected["qfrc_constraint"] / scale, atol=2e-3)
    for world in range(d.nworld):
      rows = nefc[world]
      force_scale = np.abs(expected_force[world, :rows]).max(initial=0.0) + 1.0
      np.testing.assert_allclose(
        d.efc.force.numpy()[world, :rows] / force_scale, expected_force[world, :rows] / force_scale, atol=2e-3
      )
    # Both solves iterate to the same tolerance; float rounding can shift the last iteration by one.
    self.assertLessEqual(np.abs(d.solver_niter.numpy() - expected["solver_niter"]).max(), 1)

  def test_unsupported_models_use_the_batched_solve(self):
    _, _, m, d = test_data.fixture(xml=_LEGGED.replace('cone="pyramidal"', 'cone="elliptic"'), nworld=2)
    solver_fused.set_fused_solve(True)
    self.assertFalse(solver_fused.supports_fused_solve(m, d))


if __name__ == "__main__":
  wp.init()
  absltest.main()

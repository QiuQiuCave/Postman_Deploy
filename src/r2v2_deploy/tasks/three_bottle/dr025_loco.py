"""Connect the DR025 sensor interface to the dual MuJoCo workflow."""

from importlib.util import module_from_spec, spec_from_file_location
import json

import mujoco
import numpy as np

from r2v2_description.model import BODY_JOINTS


class DR025Package:
    def __init__(self, directory, *, independent_arms=False):
        self.directory = directory
        self.independent_arms = independent_arms
        contract = json.loads((directory / 'interface_contract.json').read_text())
        manifest = json.loads((directory / 'manifest.json').read_text())
        if contract['interface_version'] != 'r2v2-loco-nolinvel-v1' or manifest['policy'] != 'policy.onnx':
            raise ValueError('Expected the DR025 NoLinVel reference package')
        spec = spec_from_file_location('dr025_reference_interface', directory / 'r2v2_loco_interface.py')
        reference = module_from_spec(spec)
        spec.loader.exec_module(reference)
        self.interface = reference.LocoInterface
        self.policy_sha256 = reference.sha256(directory / 'policy.onnx')
        if (self.policy_sha256 != contract['policy_sha256']
                or reference.sha256(directory / 'manifest.json') != contract['manifest_sha256']):
            raise ValueError('DR025 policy or manifest hash differs from the imported contract')

    def install(self, world):
        loco = DR025Loco(world, self.interface(self.directory, BODY_JOINTS, quaternion_order='wxyz'),
                         independent_arms=self.independent_arms)
        if not np.array_equal(loco.kp, world.native.kp[:14]) or not np.array_equal(loco.kd, world.native.kd[:14]):
            raise ValueError('DR025 and task leg/waist simulation gains differ')
        world.loco = loco


class DR025Loco:
    def __init__(self, world, interface, *, independent_arms):
        self.model = world.model
        self.base = world.base
        self.mapping = world.mapping
        self.interface = interface
        manifest = interface.manifest
        action_joints = [manifest['joint_names'][i] for i in manifest['action_joint_indices']]
        if tuple(action_joints) != BODY_JOINTS[:14]:
            raise ValueError('DR025 action joints must be the task leg and waist joints in order')
        order = interface.to_caller[:14]
        self.default = np.asarray(manifest['default_joint_pos'])[order]
        self.kp = np.asarray(manifest['stiffness'])[order]
        self.kd = np.asarray(manifest['damping'])[order]
        self.scale = float(manifest['action_scale'])
        self.held_arm_reference = np.asarray(manifest['default_joint_pos'])[interface.to_caller[14:]]
        self.independent_arms = independent_arms
        self.command = np.zeros(3)
        # Legacy callers still prepare a pose request. The DR025 contract fixes
        # all three pose inputs; the reference interface supplies them directly.
        self.pose_command = np.array([.82, 0.])
        self.q_des = self.default.copy()
        self.last_action = np.zeros(14, dtype=np.float32)
        self.velocity = np.empty(6)
        self.policy_steps = 0
        self.crouch = np.zeros(14)

    def blend_crouch(self, knee_bend):
        # A symmetric hip/knee/ankle reference changes the standing height
        # while leaving measured gravity, velocity and the actor's action history intact.
        blend = self.crouch[3] + np.clip(knee_bend - self.crouch[3], -.002, .002)
        self.crouch[:] = np.array([-.5, 0., 0., 1., -.5, 0.] * 2 + [0., 0.]) * blend

    def reset(self, data, previous_target=None):
        self.interface.reset()

    def observe(self, data):
        # The Reach controller is active. Start fresh on the next Loco entry.
        if self.interface.history:
            self.interface.reset()

    def act(self, data):
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.base, self.velocity, 1)
        joint_pos = data.qpos[self.mapping.qpos]
        joint_vel = data.qvel[self.mapping.dofs]
        joint_pos[:14] -= self.crouch
        if self.independent_arms:
            # The task uses a separate arm controller. Preserve the trained
            # held-arm context while sensing and controlling all 14 leg/waist joints.
            joint_pos[14:] = self.held_arm_reference
            joint_vel[14:] = 0.
        targets = self.interface.step(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            base_ang_vel=self.velocity[:3],
            base_quat=data.xquat[self.base],
            command=self.command,
        )
        self.q_des = targets['des_q'][:14] + self.crouch
        self.policy_steps += 1
        return self.q_des.copy()

"""Build a two-robot scene with the 509 pickup and placement contact areas."""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PREFIX = 'b_'


def xyz_text(values):
    return ' '.join(f'{value:.12g}' for value in values)


def match_pickup_table(world):
    """Use the receiving table's dimensions at the original pickup corner."""
    pickup = world.find("./body[@name='tabletop']")
    receiving = world.find("./body[@name='destination_table']")
    top = pickup.find("./geom[@name='lift_table_geom']")
    receiving_top = receiving.find("./geom[@name='destination_table_geom']")
    old_half = np.fromstring(top.get('size'), sep=' ')
    half = np.fromstring(receiving_top.get('size'), sep=' ')
    # Keep the low-X, high-Y corner and the top contact plane.
    offset = (half - old_half) * [1., -1., -1.]

    pickup_center_z = float(pickup.get('pos').split()[2])
    pickup_height = pickup_center_z + old_half[2]
    receiving_height = float(receiving.get('pos').split()[2]) + half[2]
    height_difference = pickup_height - receiving_height
    for leg_number in range(4):
        leg = pickup.find(f"./geom[@name='tabletop_leg_{leg_number}']")
        model_leg = receiving.find(f"./geom[@name='destination_tabletop_leg_{leg_number}']")
        position = np.fromstring(model_leg.get('pos'), sep=' ') + offset
        leg.set('pos', xyz_text(position))
        leg.set('size', model_leg.get('size'))
        if height_difference > 0.:
            # Identical legs sit on short risers at the higher pickup station.
            size = np.fromstring(model_leg.get('size'), sep=' ')
            size[2] = height_difference / 2.
            base = [*position[:2], height_difference / 2. - pickup_center_z]
            ET.SubElement(pickup, 'geom', name=f'tabletop_riser_{leg_number}', type='box',
                          size=xyz_text(size), pos=xyz_text(base),
                          rgba='0.30 0.33 0.34 1', friction=leg.get('friction'))

    # Keep the original contact box under the one-piece visual surface.
    # Separate collision panels cover the expanded sides, away from the crate.
    surface = {**top.attrib, 'name': 'lift_table_surface', 'size': receiving_top.get('size'),
               'pos': xyz_text(offset), 'contype': '0', 'conaffinity': '0', 'mass': '0'}
    ET.SubElement(pickup, 'geom', surface)
    top.set('rgba', '0 0 0 0')
    panels = (
        ('far_x', [old_half[0] + offset[0], 0., offset[2]], [offset[0], old_half[1], half[2]]),
        ('far_y', [offset[0], -old_half[1] + offset[1], offset[2]], [half[0], -offset[1], half[2]]),
    )
    for side, position, size in panels:
        ET.SubElement(pickup, 'geom', name=f'tabletop_extension_{side}', type='box',
                      size=xyz_text(size), pos=xyz_text(position), friction=top.get('friction'), rgba='0 0 0 0')


def build_scene(source: Path, destination: Path) -> None:
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find('compiler')
    compiler.set('meshdir', str((source.parent / compiler.get('meshdir')).resolve()))
    for texture in root.findall('./asset/texture'):
        if texture.get('file'):
            texture.set('file', str((source.parent / texture.get('file')).resolve()))
    world = root.find('worldbody')
    match_pickup_table(world)
    robot = deepcopy(world.find("body[@name='base_link']"))
    names = {node.get('name') for node in robot.iter() if 'name' in node.attrib}
    for node in robot.iter():
        if 'name' in node.attrib:
            node.set('name', PREFIX + node.get('name'))
    world.append(robot)
    for section in ('actuator', 'sensor', 'equality', 'contact'):
        parent = root.find(section)
        for node in list(parent):
            refs = [key for key, value in node.attrib.items() if key != 'name' and value in names]
            if not refs:
                continue
            duplicate = deepcopy(node)
            if 'name' in duplicate.attrib:
                duplicate.set('name', PREFIX + duplicate.get('name'))
            for key in refs:
                duplicate.set(key, PREFIX + duplicate.get(key))
            parent.append(duplicate)
    tree.write(destination, encoding='unicode')


def robot_geoms(model, base):
    bodies = {base}
    for body in range(base + 1, model.nbody):
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    return set(np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))))


class BottleView:
    """Map the legacy B controller's state and actuator channels to the shared world.

    The single-robot MjData is an observation buffer for the legacy policy and
    IK, which use local root indices and names. Only the shared model is stepped.
    """

    def __init__(self, world, shared):
        self.local = world
        self.shared = shared
        local_model = world.model
        model = shared.model
        self.qpos = np.full(local_model.nq, -1, dtype=int)
        self.qvel = np.full(local_model.nv, -1, dtype=int)
        first_prop = local_model.body('cargo_crate').jntadr[0]
        if local_model.joint('floating_base_joint').id != 0:
            raise ValueError('The legacy controller requires its floating base first')
        self.robot_qpos_end = int(local_model.jnt_qposadr[first_prop])
        self.robot_qvel_end = int(local_model.jnt_dofadr[first_prop])
        for joint in range(local_model.njnt):
            name = local_model.joint(joint).name
            prefixed = PREFIX + name if joint < first_prop else name
            target = model.joint(prefixed).id
            for address, mapping in [('jnt_qposadr', self.qpos), ('jnt_dofadr', self.qvel)]:
                source_indices = getattr(local_model, address)
                start = source_indices[joint]
                end = source_indices[joint + 1] if joint + 1 < local_model.njnt else len(mapping)
                offset = getattr(model, address)[target]
                mapping[start:end] = np.arange(offset, offset + end - start)
        self.actuators = np.array([
            model.actuator(PREFIX + local_model.actuator(i).name).id
            for i in range(local_model.nu)
        ])
        for indices in (self.qpos, self.qvel, self.actuators):
            if np.any(indices < 0) or len(np.unique(indices)) != len(indices):
                raise ValueError('B channel mapping must be complete and one-to-one')

    def spawn(self, xy, yaw, arms=None):
        local = self.local.data
        local.qpos[:2] = xy
        local.qpos[3:7] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        if arms is not None:
            local.qpos[self.local.mapping.qpos[14:]] = arms
            self.local.executed[14:] = arms
        self.shared.data.qpos[self.qpos[:self.robot_qpos_end]] = local.qpos[:self.robot_qpos_end]
        self.shared.data.qvel[self.qvel[:self.robot_qvel_end]] = local.qvel[:self.robot_qvel_end]
        mujoco.mj_forward(self.shared.model, self.shared.data)
        self.observe()
        self.local.sync()

    def observe(self):
        local = self.local.data
        shared = self.shared.data
        local.time = shared.time
        local.qpos[:] = shared.qpos[self.qpos]
        local.qvel[:] = shared.qvel[self.qvel]

    def apply(self):
        self.local.native.apply(self.local.data)
        self.local.hands.apply(self.local.data)
        self.shared.data.ctrl[self.actuators] = self.local.data.ctrl

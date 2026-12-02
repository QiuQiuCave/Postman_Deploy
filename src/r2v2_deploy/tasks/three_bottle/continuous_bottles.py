"""Forehand continuation from the physically completed Reach box placement."""
import numpy as np

from . import forehand_body_control, geometry, supported_placement, natural_idle, direct_empty_return, settled_seating, steady_carry, lift_posture_prior
from .repeat_pick_delivery import RepeatPickDelivery


class ContinuousBottles(RepeatPickDelivery):
    """Clear the idle arm before approaching the narrower receiving worktop."""

    def post_acquire_grip_delta(self):
        """One composed six-channel grasp target, shared by entry and holding."""
        key = str(self.index)
        delta = np.zeros(6)
        delta[0] = self.candidate.get('post_acquire_thumb_axial_delta_by_can', {}).get(key, self.candidate.get('first_post_acquire_thumb_axial_delta', 0.))
        delta[1:] = self.candidate.get('post_acquire_finger_offset_by_can', {}).get(key, self.candidate.get('first_post_acquire_finger_offset', 0.))
        individual = np.asarray(self.candidate.get('post_acquire_joint_delta_by_can', {}).get(key, [0.]*6), dtype=float)
        if individual.shape != (6,) or not np.isfinite(individual).all() or np.max(abs(individual)) > .12:
            raise ValueError('Individual post-grasp adjustment exceeds finite0.12rad/channel bound')
        delta += individual
        if not np.isfinite(delta).all():
            raise ValueError('Post-grasp hand target must be finite')
        return delta

    def post_acquire_grip(self):
        hand = self.s.hands.controllers[self.side]
        pose = self.original_closed_poses[self.side]+self.post_acquire_grip_delta()
        if np.any(pose < hand.lower) or np.any(pose > hand.upper):
            raise ValueError('Post-acquisition finger target outside original joint limits')
        hand.poses[1] = pose
        if hand.command == 1:
            hand.input.target_position = pose.tolist()

    def use_initial_recipe(self):
        return not self.completed or self.candidate.get('repeat_first_recipe', False)

    def pick_reference_path(self):
        reference = self.candidate.get('translated_first_reference_by_can', {}).get(str(self.index))
        if reference:
            return reference
        if self.candidate.get('repeat_first_recipe', False):
            return None
        return super().pick_reference_path()

    def enter(self, phase):
        if phase == 'EXTRACT' and str(self.index) in self.candidate.get('late_extract_seating_by_can', {}):
            self.late_extract_seating_start = None
        if (phase == 'TILT_DOWN' and not self.completed
                and self.candidate.get('first_pregrasp_yaw_align', False)
                and getattr(self, 'yaw_aligned_pick_index', None) != self.index):
            super().enter('PICK_STANCE_ALIGN')
            self.alignment_target = self.body_frame()[:2,3].copy()
            self.alignment_goals = self.s.held_goals().copy()
            self.alignment_yaw_target = np.deg2rad(self.candidate['first_pregrasp_align_target_deg'])
            self.alignment_yaw_parked = False
            self.stable_since = None
            return
        loaded_heading = self.candidate.get('loaded_heading_deg_by_can', {}).get(str(self.index))
        if phase in {'UPRIGHT', 'WALK_TO_SHELF'} and loaded_heading is not None:
            self.target_yaw = np.deg2rad(loaded_heading)
        seat = self.candidate.get('preclose_open_seat_local_by_can', {}).get(str(self.index))
        pose = self.candidate.get('preclose_open_seat_pose_by_can', {}).get(str(self.index))
        deferred_seat = self.index in self.candidate.get('open_seat_on_close_decision_cans', [])
        if (phase == 'CLOSE' and (seat is not None or pose is not None)
                and getattr(self, 'open_seated_index', None) != self.index
                and (not deferred_seat or getattr(self, '_open_seat_from_decision', False))):
            offset = np.array(seat if seat is not None else [0., 0., 0.], dtype=float)
            if np.linalg.norm(offset) > .012:
                raise ValueError('Open-hand seating offset exceeds12mm')
            super().enter('SEAT_OPEN')
            self.open_seat_target = self.from_goal.copy()
            self.open_seat_target[:3, 3] += self.from_goal[:3, :3] @ offset
            self.grasp_q = self.s.scratch.qpos[self.s.mapping.qpos[14:][self.side_index*7:(self.side_index+1)*7]].copy()
            if pose is not None:
                rotation = np.array(pose['rotation'], dtype=float)
                if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < .999:
                    raise ValueError('Open seating wrist rotation is not SO(3)')
                self.open_seat_target[:3, :3] = rotation
                self.open_seat_target[:3, 3] = self.object_frame()[:3, 3] - rotation @ np.array(pose['can_in_wrist'])
                if np.linalg.norm(self.open_seat_target[:3, 3] - self.from_goal[:3, 3]) > .03:
                    raise ValueError('Open-hand pose alignment exceeds30mm')
                self.grasp_q = np.array(pose['arm_prior'], dtype=float)
            self.open_seat_prior = self.grasp_q.copy()
            settled_seating.reset(self)
            self.commands[self.side_index] = 0
            return
        grip_extra = bool(np.any(self.post_acquire_grip_delta()))
        if (phase == 'EXTRACT' and self.acquired and grip_extra
                and self.index in self.candidate.get('tighten_on_extract_cans', [])):
            self.post_acquire_grip()
        tighten_at_shelf = self.candidate.get('grip_tighten_at_shelf_by_can', {}).get(str(self.index), self.candidate.get('first_grip_tighten_at_shelf', False))
        if (grip_extra and self.acquired and tighten_at_shelf
                and phase in {'SHELF_ALIGN', 'SHELF_TILTED_RAISE'}):
            self.post_acquire_grip()
        if grip_extra and phase == 'OPEN':
            self.s.hands.controllers[self.side].poses[1] = self.original_closed_poses[self.side].copy()
        cradle_at_shelf = self.candidate.get('first_cradle_at_shelf', False)
        cradle_entry = phase in {'SHELF_ALIGN', 'SHELF_TILTED_RAISE'} if cradle_at_shelf else phase == 'UPRIGHT'
        carry_tilt = self.candidate.get('held_cradle_tilt_deg_by_can', {}).get(str(self.index))
        legacy_cradle = (not self.completed and self.candidate.get('first_cradle_local_x_deg')
                         and not getattr(self, 'first_cradle_done', False))
        planned_cradle = carry_tilt is not None and self.index not in getattr(self, 'cradled_cans', [])
        if cradle_entry and (legacy_cradle or planned_cradle):
            angle = np.deg2rad(self.candidate.get('first_cradle_local_x_deg', 0.))
            if abs(angle) > np.deg2rad(20):
                raise ValueError('Cradle wrist rotation must remain within20deg')
            super().enter('GRIP_CRADLE')
            wrist = self.s.held_goals()[self.side_index].copy()
            center = self.object_frame()[:3, 3].copy()
            rotation = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)], [0., np.sin(angle), np.cos(angle)]])
            delta = wrist[:3, :3] @ rotation @ wrist[:3, :3].T
            if carry_tilt is not None:
                wanted = float(carry_tilt)
                if not np.isfinite(wanted) or not 0. <= wanted <= 20.:
                    raise ValueError('Held carry tilt target must be in0–20deg')
                axis = self.object_frame()[:3, 2]
                horizontal = axis[:2]/max(np.linalg.norm(axis[:2]), 1e-12)
                target_axis = np.r_[horizontal*np.sin(np.deg2rad(wanted)), np.cos(np.deg2rad(wanted))]
                delta = supported_placement.axis_rotation(axis, target_axis)
                if np.arccos(np.clip((np.trace(delta)-1)/2, -1., 1.)) > np.deg2rad(20.):
                    raise ValueError('Held carry uprighting exceeds20deg finite rotation')
            self.cradle_target = wrist.copy()
            self.cradle_target[:3, :3] = delta @ wrist[:3, :3]
            self.cradle_target[:3, 3] = center + delta @ (wrist[:3, 3] - center)
            self.cradle_torso_id = self.s.model.body('waist_pitch_link').id
            frame = np.eye(4)
            frame[:3, :3] = self.s.scratch.xmat[self.cradle_torso_id].reshape(3, 3)
            frame[:3, 3] = self.s.scratch.xpos[self.cradle_torso_id]
            self.cradle_from_body = np.linalg.inv(frame) @ wrist
            self.cradle_target_body = np.linalg.inv(frame) @ self.cradle_target
            self.ik_q[self.side_index*7:(self.side_index+1)*7] = self.s.scratch.qpos[self.s.mapping.qpos[14:][self.side_index*7:(self.side_index+1)*7]]
            if cradle_at_shelf:
                self.start_base_hold()
            return
        if phase == 'PROBE' and self.candidate.get('close_lift_m_by_can', {}).get(str(self.index)):
            self.grasp = self.close_lift_target.copy()
        if (phase == 'PREPARE_ABOVE' and self.completed
                and (self.candidate.get('repeat_grasp_height_delta_by_can')
                     or self.candidate.get('repeat_grasp_local_rotation_by_can'))):
            self.plan_grasp()
        fine_stance = (self.candidate.get('repeat_fine_stance', False) if self.completed
                       else self.candidate.get('first_fine_stance', False))
        if (phase == 'DESCEND' and fine_stance
                and getattr(self, 'aligned_pick_index', None) != self.index):
            super().enter('PICK_STANCE_ALIGN')
            crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            yaw = float(np.arctan2(crate[1, 0], crate[0, 0]))
            world_offset = self.candidate.get('fine_stance_offset_world_by_can', {}).get(str(self.index))
            if world_offset is None:
                offset = np.array(self.candidate['repeat_fine_stance_crate_offset'])
                world_offset = (geometry.rotation_z(yaw) @ offset)[:2]
            self.alignment_target = self.object_frame()[:2, 3] + np.asarray(world_offset)
            if not self.completed and np.linalg.norm(self.alignment_target-self.body_frame()[:2, 3]) > .04:
                raise ValueError('First raised-hand stance correction exceeds4cm')
            self.alignment_goals = self.s.held_goals().copy()
            self.alignment_yaw_target = None
            feet_offset = self.candidate.get('fine_stance_feet_offset_world_by_can', {}).get(str(self.index))
            self.alignment_feet_target = None
            if feet_offset is not None:
                self.alignment_feet_ids = [self.s.model.body(side+'_ankle_roll_link').id for side in ('left', 'right')]
                self.alignment_feet_target = self.object_frame()[:2, 3] + np.asarray(feet_offset)
                self.alignment_last_feet_xy = self.s.scratch.xpos[self.alignment_feet_ids, :2].mean(axis=0).copy()
                self.alignment_last_feet_time = float(self.s.data.time)
            self.alignment_brake_start = None
            self.stable_since = None
            return
        if phase == 'PREPARE_ABOVE' and self.candidate.get('pick_loco_hold', False):
            self.start_base_hold()
            self.first_hold_yaw = self.target_yaw
        if phase == 'BASE_APPROACH' and ((not self.completed and self.candidate.get('first_approach_pd', False)) or (self.completed and self.candidate.get('repeat_approach_pd', False))):
            self.start_base_hold()
            self.first_hold_xy = self.base_target.copy()
        if phase == 'PROBE' and not self.completed and self.candidate.get('repeat_match_first_torso', False):
            body = self.body_frame()
            crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            rotation = geometry.rotation_z(float(np.arctan2(crate[1, 0], crate[0, 0])))
            self.first_pick_yaw = float(np.arctan2(body[1, 0], body[0, 0]))
            self.first_pick_offset_crate = rotation.T @ (body[:3, 3]-self.object_frame()[:3, 3])
            self.first_pick_offset_crate[2] = 0.
            torso = self.s.model.body('waist_pitch_link').id
            self.first_pick_torso_crate = rotation.T @ self.s.scratch.xmat[torso].reshape(3, 3)
        if phase == 'CLOSE' and self.completed and self.candidate.get('repeat_pick_base_hold', False):
            self.start_base_hold()
        if phase == 'BASE_APPROACH' and self.completed and self.use_initial_recipe():
            self.approach_brake_start = None
            self.approach_yaw_parked = False
            self.first_pitch_start = float(self.s.data.time)
        if phase == 'BASE_APPROACH':
            self.approach_brake_retry = False
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and self.candidate.get('first_standing_base_hold',False):
            self.start_base_hold()
        if supported_placement.enter(self, phase, super().enter):
            return
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and 'first_shelf_height' in self.candidate:
            self.first_shelf_crouch_start=float(self.s.data.time)
        if phase=='RETURN' and self.completed and 'first_shelf_height' in self.candidate and hasattr(self,'first_shelf_crouch_start'):
            self.first_shelf_stand_start=float(self.s.data.time)
        if phase=='UPRIGHT' and self.use_initial_recipe() and self.candidate.get('first_transport_extracted_pose',False) and self.candidate.get('first_tilted_retract_s',0)>0:
            super().enter('CARRY_TILTED')
            body=self.body_frame()
            self.tilted_carry_from=np.linalg.inv(body)@self.from_goal
            self.tilted_carry_target=self.tilted_carry_from.copy()
            can_in_wrist=self.from_goal[:3,:3].T@(self.object_frame()[:3,3]-self.from_goal[:3,3])
            can_target=np.array([.37,.14,1.18-body[2,3]])
            self.tilted_carry_target[:3,3]=can_target-self.tilted_carry_target[:3,:3]@can_in_wrist
            self.first_transport_tilt_since=None
            if self.candidate.get('first_standing_base_hold',False):
                self.start_base_hold()
            return
        if phase in {'UPRIGHT','WALK_TO_SHELF'} and self.use_initial_recipe() and self.candidate.get('first_transport_extracted_pose',False):
            if grip_extra and self.acquired and not tighten_at_shelf:
                self.post_acquire_grip()
            if self.candidate.get('first_carry_keep_heading', False):
                body = self.body_frame()
                self.target_yaw = float(np.arctan2(body[1, 0], body[0, 0]))
            elif self.candidate.get('first_match_measured_posture', False):
                self.target_yaw = np.deg2rad(self.candidate['first_target_yaw_deg'])
            obj=self.object_frame()
            self.upright_yaw=float(np.arctan2(obj[1,0],obj[0,0]))
            self.object_to_hand=np.linalg.inv(obj)@self.s.held_goals()[self.side_index]
            super().enter('WALK_TO_SHELF')
            wanted_offset=geometry.rotation_z(self.target_yaw)[:2,:2]@self.carry_frame[:2,3]
            if not self.candidate.get('first_transport_standard_stand',False):
                self.walk_target[0]=self.shelf_x-wanted_offset[0]
            if 'first_transport_stand_y' in self.candidate:
                self.walk_target[1]=self.candidate['first_transport_stand_y']
            stand_y = self.candidate.get('transport_stand_y_by_can', {}).get(str(self.index))
            if stand_y is not None:
                self.walk_target[1] = float(stand_y)
            stand_x = self.candidate.get('transport_stand_x_by_can', {}).get(str(self.index))
            if stand_x is not None:
                self.walk_target[0] = float(stand_x)
            self.first_transport_tilt_since=None
            self.first_transport_approached=False
            self.loaded_exit_pending = False
            exit_y = self.candidate.get('loaded_exit_y_by_can', {}).get(str(self.index))
            if exit_y is not None:
                self.loaded_exit_final_target = self.walk_target.copy()
                self.walk_target = np.array([self.body_frame()[0, 3], float(exit_y)])
                self.loaded_exit_pending = True
            return
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and self.candidate.get('first_transport_extracted_pose',False):
            self.object_to_hand=np.linalg.inv(self.object_frame())@self.s.held_goals()[self.side_index]
        if phase=='RETURN' and self.completed and 'first_open_thumb' in self.candidate:
            hand=self.s.hands.controllers[self.side]
            hand.poses[0]=self.original_open_poses[self.side].copy()
            if hand.command==0:
                hand.input.target_position=hand.poses[0].tolist()
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and self.candidate.get('first_refresh_shelf_grip',False):
            self.object_to_hand=np.linalg.inv(self.object_frame())@self.s.held_goals()[self.side_index]
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and self.candidate.get('first_shelf_raise',False) and not getattr(self,'first_shelf_raised',False):
            super().enter('SHELF_RAISE')
            obj=self.object_frame()
            self.shelf_raise_relation=np.linalg.inv(obj)@self.from_goal
            target=obj.copy()
            top=self.s.scratch.geom_xpos[self.s.middle_geom,2]+self.s.model.geom_size[self.s.middle_geom,2]
            target[2,3]=max(float(obj[2,3]),float(top)+.15)
            self.shelf_raise_target=target@self.shelf_raise_relation
            return
        super().enter(phase)
        contact_seed = self.candidate.get('repeat_contact_seed_by_can', {}).get(str(self.index))
        if phase in {'CLOSE', 'PROBE', 'EXTRACT'} and contact_seed is not None:
            self.grasp_q = np.array(contact_seed, dtype=float).copy()
        if phase == 'CLOSE' and self.candidate.get('close_lift_m_by_can', {}).get(str(self.index)):
            self.close_lift_target = self.grasp.copy()
            self.close_lift_target[2, 3] += self.candidate['close_lift_m_by_can'][str(self.index)]
        if phase=='EXTRACT' and self.use_initial_recipe() and self.candidate.get('first_extract_orientation_feedback',False):
            self.extract_object_from=self.object_frame().copy()
            self.extract_object_upright=self.extract_object_from.copy()
            obj=self.extract_object_from
            self.extract_object_upright[:3,:3]=geometry.rotation_z(float(np.arctan2(obj[1,0],obj[0,0])))
        if self.use_initial_recipe() and self.candidate.get('first_fixed_palm_center',False) and phase in {'UPRIGHT','CARRY_RETRACT','WALK_TO_SHELF','SHELF_ALIGN'}:
            wrist=self.s.held_goals()[self.side_index]
            self.first_palm_center=wrist[:3,:3].T@(self.object_frame()[:3,3]-wrist[:3,3])
            self.first_palm_reseats=0
            self.first_palm_blend_start=None
        if self.use_initial_recipe() and self.candidate.get('first_fixed_grip_reference',False) and phase in {'UPRIGHT','CARRY_RETRACT','WALK_TO_SHELF','SHELF_ALIGN'}:
            self.first_relation_reseats=0
            self.first_relation_blend_start=None
            self.first_fixed_relation=np.linalg.inv(self.object_frame())@self.from_goal
            self.object_to_hand=self.first_fixed_relation.copy()
            if phase!='WALK_TO_SHELF':
                self.phase_target=self.object_goal@self.object_to_hand
        if phase=='CARRY_RETRACT' and self.use_initial_recipe() and 'first_carry_can_z' in self.candidate:
            self.object_goal[2,3]=self.candidate['first_carry_can_z']
            self.phase_target=self.object_goal@self.object_to_hand
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and 'first_shelf_align_z' in self.candidate:
            self.object_goal[2,3]=self.candidate['first_shelf_align_z']
            self.phase_target=self.object_goal@self.object_to_hand
        if phase=='SHELF_ALIGN' and self.use_initial_recipe() and 'first_shelf_y' in self.candidate:
            self.object_goal[1,3]=self.candidate['first_shelf_y']
            gid=self.s.middle_geom
            point=self.object_goal[:3,3]
            local=self.s.scratch.geom_xmat[gid].reshape(3,3).T@(point-self.s.scratch.geom_xpos[gid])
            if np.any(np.abs(local[:2])+.025>self.s.model.geom_size[gid,:2]):
                self.failure='First shelf target outside actual support footprint'
                return
            self.phase_target=self.object_goal@self.object_to_hand

    def plan_grasp(self):
        c=self.candidate
        if self.use_initial_recipe() and self.side == 'left' and 'first_grasp_crate_rotation' in c:
            box=self.s.scratch.xmat[self.s.crate_body].reshape(3,3)
            yaw=float(np.arctan2(box[1,0],box[0,0]))
            R=geometry.rotation_z(yaw)
            c['world_grasp_by_can'][str(self.index)]=dict(rotation=(R@np.array(c['first_grasp_crate_rotation'])).tolist(),can_to_wrist=(R@np.array(c['first_grasp_crate_offset'])).tolist())
            local_rotation = c.get('repeat_grasp_local_rotation_by_can', {}).get(str(self.index))
            if local_rotation is not None:
                pose = c['world_grasp_by_can'][str(self.index)]
                old_rotation = np.array(pose['rotation'])
                new_rotation = old_rotation @ np.array(local_rotation)
                pose['can_to_wrist'] = (new_rotation @ old_rotation.T @ np.array(pose['can_to_wrist'])).tolist()
                pose['rotation'] = new_rotation.tolist()
            height_delta = c.get('repeat_grasp_height_delta_by_can', {}).get(str(self.index), 0.)
            c['world_grasp_by_can'][str(self.index)]['can_to_wrist'][2] += height_delta
            c['first_approach_can_to_base']=(R@np.array(c['first_stance_crate_offset']))[:2].tolist()
            c['first_target_yaw_deg']=float(np.rad2deg(yaw)+c['first_heading_relative_crate_deg'])
            c['first_torso_rotation']=(R@np.array(c['first_torso_crate_rotation'])).tolist()
        result = super().plan_grasp()
        if not self.completed and c.get('first_measured_reference', False) and self.pick_reference_path():
            with np.load(self.pick_reference_path()) as reference:
                self.reference_shift = self.pregrasp_can_position - reference['bottle_position']
        if self.completed and c.get('repeat_first_recipe', False):
            # Parent planning selects its legacy per-can seed; replace it after
            # that selection when explicitly repeating the first recipe.
            self.grasp_q = np.array(c.get('repeat_grasp_seed_by_can', {}).get(str(self.index), c['can_seeds']['0'])).copy()
        return result

    def object_feedback(self, target):
        if self.use_initial_recipe() and self.candidate.get('first_fixed_palm_center',False) and hasattr(self,'first_palm_center'):
            wrist=self.s.held_goals()[self.side_index]
            relative_rotation=self.object_frame()[:3,:3].T@wrist[:3,:3]
            result=target.copy()
            result[:3,:3]=target[:3,:3]@relative_rotation
            center=self.first_palm_center
            if getattr(self,'first_palm_blend_start',None) is not None:
                progress=geometry.smoothstep(float(self.s.data.time)-self.first_palm_blend_start)
                center=self.first_palm_blend_from+progress*(center-self.first_palm_blend_from)
            result[:3,3]=target[:3,3]-result[:3,:3]@center
            return result
        if self.use_initial_recipe() and self.candidate.get('first_fixed_grip_reference',False) and hasattr(self,'first_fixed_relation'):
            relation=self.first_fixed_relation
            if getattr(self,'first_relation_blend_start',None) is not None:
                age=float(self.s.data.time)-self.first_relation_blend_start
                relation=geometry.mix_transform(self.first_relation_blend_from,relation,geometry.smoothstep(age))
            return target@relation
        return super().object_feedback(target)

    def late_extract_reference(self, wrist, rotation, elapsed, duration):
        """Seat the held can a few millimetres deeper only after rim clearance.

        Compose with the open-hand grasp trajectory; this changes the wrist
        reference smoothly and never writes robot or object physical state.
        """
        seating = self.candidate.get('late_extract_seating_by_can', {}).get(str(self.index))
        if seating is None:
            return wrist
        self.late_extract_seating_start=getattr(self,'late_extract_seating_start',None)
        offset = np.asarray(seating['offset_local_m'], dtype=float)
        start_ratio = float(seating.get('start_ratio', .65))
        if (offset.shape != (3,) or not np.isfinite(offset).all()
                or np.linalg.norm(offset) > .008 or not .5 <= start_ratio <= .85):
            raise ValueError('Late extraction seating exceeds8mm or established lift window')
        if (self.late_extract_seating_start is None and self.acquired
                and elapsed >= duration*start_ratio and self.bottom() > self.rim()+.025):
            self.late_extract_seating_start = float(self.s.data.time)
        if self.late_extract_seating_start is not None:
            amount = geometry.smoothstep((float(self.s.data.time)-self.late_extract_seating_start)
                                         / (duration*(1-start_ratio)))
            wrist = wrist.copy()
            wrist[:3,3] += rotation @ offset * amount
        return wrist

    def lift_goal_override(self, elapsed, duration):
        if (self.candidate.get('hold_open_seat_pose_through_grasp', False)
                and getattr(self, 'open_seated_index', None) == self.index
                and self.phase in {'CLOSE', 'PROBE', 'EXTRACT'}):
            target = self.open_seat_close_goal.copy()
            if self.phase != 'CLOSE':
                target[2, 3] += .035 if self.phase == 'PROBE' else .23
            self.grasp_q = lift_posture_prior.reference(self, elapsed, self.open_seat_close_arm)
            wrist = geometry.mix_transform(self.from_goal, target,
                                           geometry.smoothstep(elapsed / duration))
            if self.phase == 'EXTRACT':
                wrist = self.late_extract_reference(wrist, target[:3, :3], elapsed, duration)
            return wrist
        if self.phase == 'CLOSE' and self.candidate.get('close_lift_m_by_can', {}).get(str(self.index)):
            return geometry.mix_transform(self.from_goal, self.close_lift_target, geometry.smoothstep(elapsed/duration))
        seating = self.candidate.get('late_extract_seating_by_can', {}).get(str(self.index))
        if self.phase == 'EXTRACT' and seating is not None:
            target = self.grasp.copy()
            target[2,3] += .23
            wrist = geometry.mix_transform(self.from_goal,target,geometry.smoothstep(elapsed/duration))
            return self.late_extract_reference(wrist, self.grasp[:3, :3], elapsed, duration)
        if self.use_initial_recipe() and self.phase=='EXTRACT' and self.candidate.get('first_extract_orientation_feedback',False):
            target=self.grasp.copy()
            target[2,3]+=.23
            progress=geometry.smoothstep(elapsed/duration)
            wrist=geometry.mix_transform(self.from_goal,target,progress)
            obj=geometry.mix_transform(self.extract_object_from,self.extract_object_upright,progress)
            current=self.s.held_goals()[self.side_index]
            wrist[:3,:3]=obj[:3,:3]@self.object_frame()[:3,:3].T@current[:3,:3]
            return wrist
        return super().lift_goal_override(elapsed,duration)

    def control_valid(self, row, airborne_hold):
        if self.phase in {'SHELF_TILTED_LOWER','SHELF_SUPPORTED_STAND'}:
            # Same physical support rule as NaturalDelivery.SHELF_LOWER:
            # load transfer can legitimately remove hand contact before OPEN.
            support=self.s.shelf_support(row)
            return airborne_hold or support
        return super().control_valid(row,airborne_hold)

    def close_reference(self):
        reference = self.candidate.get('repeat_close_can_in_hand_by_can', {}).get(str(self.index))
        if reference is not None:
            return reference
        if self.use_initial_recipe() and self.candidate.get('first_close_can_in_hand'):
            return self.candidate['first_close_can_in_hand']
        if self.candidate.get('repeat_first_recipe', False):
            return None
        return super().close_reference()

    def standing_torso_reference(self):
        if self.candidate.get('native_torso_only', False):
            return None
        if (self.completed and self.candidate.get('repeat_match_first_torso', False)) or (not self.completed and self.candidate.get('first_match_measured_posture', False)):
            reference = getattr(self, 'first_pick_torso_crate', self.candidate.get('repeat_torso_crate_rotation'))
            if reference is not None:
                crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
                rotation = geometry.rotation_z(float(np.arctan2(crate[1, 0], crate[0, 0])))
                return (rotation @ np.array(reference)).tolist()
        if self.use_initial_recipe() and self.candidate.get('first_torso_native',False):
            return None
        if self.use_initial_recipe() and self.candidate.get('first_torso_rotation'):
            return self.candidate['first_torso_rotation']
        return super().standing_torso_reference()

    def torso_command(self, legs):
        if self.candidate.get('native_torso_only', False):
            return legs
        if self.completed and self.candidate.get('repeat_first_recipe', False) and self.candidate.get('first_torso_native', False) and not self.candidate.get('repeat_match_first_torso', False):
            return legs
        from .forehand_phases import PICK_PHASES
        target=self.candidate.get('first_fixed_waist')
        active=self.phase in PICK_PHASES-{'BASE_APPROACH'} | {'GRASP_SETTLE','UPRIGHT','CARRY_RETRACT'}
        if self.use_initial_recipe() and target is not None and active:
            s=self.s
            slots=np.array([12,13])
            if not getattr(self,'torso_servo_active',False):
                self.torso_command_q=s.scratch.qpos[s.mapping.qpos[slots]].copy()
            self.torso_command_q+=np.clip(np.array(target)-self.torso_command_q,-.004,.004)
            ids=s.mapping.joints[slots]
            legs[slots]=np.clip(self.torso_command_q+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[slots]]/s.native.kp[slots],s.model.jnt_range[ids,0]+.025,s.model.jnt_range[ids,1]-.025)
            self.torso_servo_active=True
            self.torso_release_start=None
            return legs
        return super().torso_command(legs)

    def start_base_hold(self):
        body=self.body_frame()
        self.first_hold_xy=body[:2,3].copy()
        self.first_hold_yaw=float(np.arctan2(body[1,0],body[0,0]))
        self.first_hold_integral=np.zeros(2)
        self.first_hold_twist=np.zeros(3)
        self.first_hold_time=float(self.s.data.time)
        self.first_hold_yaw_parked = False

    def idle_stance_hold_enabled(self):
        return bool(self.candidate.get('natural_idle_hold_stance', False)
                    or self.index in self.candidate.get('pick_stance_hold_cans', []))

    def base_hold_command(self, original):
        arrival_hold = False
        if (self.phase == 'WALK_TO_SHELF'
                and self.index in self.candidate.get('loaded_arrival_base_hold_cans', [])):
            target = np.asarray(self.walk_target)
            distance = np.linalg.norm(target-self.body_frame()[:2,3])
            key = (self.index, tuple(target))
            if distance < .065:
                if getattr(self, 'arrival_hold_key', None) != key:
                    self.start_base_hold()
                    self.first_hold_xy = target.copy()
                    self.first_hold_yaw = self.target_yaw
                    self.arrival_hold_key = key
                arrival_hold = True
            elif distance > .08:
                self.arrival_hold_key = None
        approach_hold = self.phase == 'BASE_APPROACH' and ((not self.completed and self.candidate.get('first_approach_pd', False)) or (self.completed and self.candidate.get('repeat_approach_pd', False)))
        standing_pick = self.candidate.get('pick_loco_hold', False) and self.phase in {'PREPARE_ABOVE','TILT_DOWN','DESCEND','CLOSE','PROBE','EXTRACT'}
        standing_pick = standing_pick or (self.idle_stance_hold_enabled()
            and natural_idle.active(self)
            and self.phase in {'REST_IDLE_ARM','PREPARE_ABOVE','TILT_DOWN','DESCEND','SEAT_OPEN','CLOSE','PROBE','EXTRACT'})
        pick_hold = self.completed and self.candidate.get('repeat_pick_base_hold', False) and self.phase in {'CLOSE','PROBE','EXTRACT'}
        if not self.use_initial_recipe() or not self.candidate.get('first_standing_base_hold',False) or not (approach_hold or standing_pick or pick_hold or (self.phase == 'GRIP_CRADLE' and self.candidate.get('first_cradle_at_shelf', False)) or arrival_hold or self.phase in {'CARRY_TILTED','SHELF_ALIGN','SHELF_LOWER','SHELF_TILTED_RAISE','SHELF_TILTED_ACROSS','SHELF_TILTED_ALIGN','SHELF_TILTED_LOWER','SHELF_SUPPORTED_STAND','OPEN','WITHDRAW','SETTLE'}):
            return original
        body=self.body_frame()
        now=float(self.s.data.time)
        dt=float(np.clip(now-self.first_hold_time,0,.04))
        self.first_hold_time=now
        error=body[:2,:2].T@(self.first_hold_xy-body[:2,3])
        velocity=body[:2,:2].T@self.s.scratch.qvel[:2]
        self.first_hold_integral=np.clip(self.first_hold_integral+dt*error,-.08,.08)
        wanted=np.zeros(3)
        damping=float(self.candidate.get('first_base_hold_damping',.6))
        integral_scale=float(self.candidate.get('first_base_hold_integral_scale',1.))
        gains=np.array([4.,2.5])
        if standing_pick:
            profile=self.candidate.get('pick_stance_feedback_by_can',{}).get(str(self.index),{})
            gains=np.broadcast_to(np.asarray(profile.get('gain',gains),dtype=float),(2,))
            damping=float(profile.get('damping',damping))
            integral_scale=float(profile.get('integral_scale',integral_scale))
            if (not np.isfinite(np.r_[gains,damping,integral_scale]).all()
                    or np.any(gains<0) or np.any(gains>8) or not 0<=damping<=3 or not 0<=integral_scale<=2):
                raise ValueError('Pick-stance feedback outside existing bounded control range')
        wanted[:2]=gains*error-damping*velocity+integral_scale*np.array([.8,.5])*self.first_hold_integral
        if (not arrival_hold and self.index not in self.candidate.get('pick_hold_no_speed_floor_cans', [])
                and abs(error[0])>.015 and wanted[0]*error[0]>0 and abs(velocity[0])<.04):
            floor=float(self.candidate.get('first_base_hold_forward_floor',.22)) if error[0]>0 else .17
            wanted[0]=np.sign(wanted[0])*max(abs(wanted[0]),floor)
        cap=float(self.candidate.get('first_base_hold_vx_cap',.28))
        if arrival_hold:
            cap = min(cap, .15)
        wanted[:2]=np.clip(wanted[:2],[-cap,-.12],[cap,.12])
        yaw=float(np.arctan2(body[1,0],body[0,0]))
        wanted[2]=np.clip(2*geometry.wrap_angle(self.first_hold_yaw-yaw)-.15*self.s.scratch.qvel[5],-.25,.25)
        yaw_control = self.candidate.get('loaded_yaw_control_by_can', {}).get(str(self.index), {})
        calibrated_standing = bool(yaw_control.get('standing_feedback', False)
                                   and not (pick_hold or approach_hold or standing_pick))
        if calibrated_standing:
            wanted[2] = forehand_body_control.loaded_heading_command(self, yaw_control,
                geometry.wrap_angle(self.first_hold_yaw-yaw), self.s.scratch.qvel[5], False)
        if pick_hold or approach_hold:
            wanted[2] = original[2]
        if standing_pick:
            error_yaw = geometry.wrap_angle(self.first_hold_yaw-yaw)
            if abs(error_yaw)<np.deg2rad(1.):
                self.first_hold_yaw_parked = True
            elif abs(error_yaw)>np.deg2rad(2.5):
                self.first_hold_yaw_parked = False
            rate = np.clip(2*error_yaw-.3*self.s.scratch.qvel[5], -.1, .1)
            wanted[2] = 0. if self.first_hold_yaw_parked else (min(.4,4*rate) if rate>0 else max(-.8,-.48+4*rate))
        if standing_pick and self.candidate.get('pick_hold_yaw_only', False):
            wanted[:2] = 0.
            self.first_hold_twist[:2] = 0.
        braking=(wanted*self.first_hold_twist<=0)|(np.abs(wanted)<np.abs(self.first_hold_twist))
        limits=np.where(braking,np.array([1.,.8,1.4]),np.array([.5,.4,.7]))*dt
        self.first_hold_twist+=np.clip(wanted-self.first_hold_twist,-limits,limits)
        if (standing_pick or calibrated_standing
                or (approach_hold and self.index in self.candidate.get('approach_native_yaw_feedback_cans', []))):
            # The local inverse yaw map is discontinuous: ramping its raw
            # input through -.4/-.2 produces the opposite physical turn.
            # Bound the desired rate above; keep XY acceleration smoothing.
            self.first_hold_twist[2] = wanted[2]
        if not approach_hold and np.linalg.norm(error)>.15:
            self.failure='Standing base hold exceeded15cm position envelope'
        return self.first_hold_twist.copy()

    def standing_height(self, default):
        height=self.candidate.get('first_shelf_height')
        if height is None:
            return default
        if not .76<=height<=.82:
            raise ValueError('First shelf posture outside existing native height range')
        now=float(self.s.data.time)
        if self.use_initial_recipe() and self.phase in {'SHELF_ALIGN','SHELF_LOWER','OPEN','WITHDRAW','SETTLE'}:
            return .82+(height-.82)*geometry.smoothstep((now-self.first_shelf_crouch_start)/2)
        if self.completed and hasattr(self,'first_shelf_stand_start') and now-self.first_shelf_stand_start<2:
            return height+(.82-height)*geometry.smoothstep((now-self.first_shelf_stand_start)/2)
        return default

    def standing_pitch(self):
        if (self.phase == 'GRIP_CRADLE'
                and ((not self.completed and self.candidate.get('continuous_first_cradle_pose', False))
                     or self.index in self.candidate.get('continuous_cradle_pose_cans', []))):
            # Preserve the extraction posture until the existing walking blend.
            return float(self.candidate['first_loco_pitch'])
        # Keep the same native pickup posture through a same-hand return.
        # Settling in that posture avoids a second pose-command change when
        # BASE_APPROACH hands over to the arm trajectory.
        if (self.index in self.candidate.get('continuous_pick_pitch_cans', [])
                and self.phase == 'BASE_APPROACH'):
            pitch = float(self.candidate['first_loco_pitch'])
            if not 0. <= pitch <= .12:
                raise ValueError('Continuous pickup pitch exceeds native posture range')
            return pitch
        # A small native Loco pitch request keeps the torso comfortable while
        # the idle arm is down. Blend from the actual preceding command, so
        # extraction-to-walking does not introduce a posture target jump.
        transport_pitch = self.candidate.get('transport_loco_pitch_by_can', {}).get(str(self.index))
        transport_phases = {'WALK_TO_SHELF', 'OPEN', 'WITHDRAW', 'SETTLE'} | supported_placement.PHASES
        if transport_pitch is not None and self.phase in transport_phases:
            target = float(transport_pitch)
            if not np.isfinite(target) or not 0. <= target <= .12:
                raise ValueError('Transport pitch must stay in the existing native0–0.12rad range')
            now = float(self.s.data.time)
            state = getattr(self, 'transport_pitch_state', None)
            if state is None or state['index'] != self.index:
                state = dict(index=self.index, start=now,
                             from_pitch=float(self.s.loco.pose_command[1]))
                self.transport_pitch_state = state
            u = natural_idle.blend((now-state['start'])/2.)
            return state['from_pitch']+u*(target-state['from_pitch'])
        from .forehand_phases import PICK_PHASES
        if self.use_initial_recipe() and self.phase in PICK_PHASES | {'GRASP_SETTLE','UPRIGHT','CARRY_RETRACT','PICK_STANCE_ALIGN'} and 'first_loco_pitch' in self.candidate:
            if not hasattr(self,'first_pitch_start'):
                self.first_pitch_start=float(self.s.data.time)
            return self.candidate['first_loco_pitch']*geometry.smoothstep((float(self.s.data.time)-self.first_pitch_start)/2)
        return super().standing_pitch()

    def configure_first_approach(self):
        offset=self.candidate.get('first_approach_can_to_base')
        if self.candidate.get('first_match_measured_posture', False):
            crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            yaw = float(np.arctan2(crate[1, 0], crate[0, 0]))
            offset = (geometry.rotation_z(yaw) @ np.array(self.candidate['repeat_can_base_offset_crate']))[:2]
            self.base_target = self.object_frame()[:2, 3] + offset
            self.target_yaw = yaw + np.deg2rad(self.candidate['first_matched_heading_relative_crate_deg'])
            self.first_stance_yaw = self.target_yaw
            self.first_approach_target = self.base_target.copy()
            self.first_approach_yaw = self.target_yaw
            self.pick_base = self.base_target.copy()
            return
        if offset is not None:
            self.base_target=self.object_frame()[:2,3]+np.array(offset)
            self.target_yaw=np.deg2rad(self.candidate['first_target_yaw_deg'])
            self.first_stance_yaw=self.target_yaw
        self.first_approach_target=self.base_target.copy()
        self.first_approach_yaw=self.target_yaw
        self.pick_base=self.base_target.copy()

    def __init__(self, world, candidate, output):
        super().__init__(world, candidate, output)
        self.original_closed_poses={side:hand.poses[1].copy() for side,hand in world.hands.controllers.items()}
        self.clear_arm_from=world.data.qpos[world.mapping.qpos[14:]].copy()
        self.clear_arm_target=self.clear_arm_from.copy()
        self.clear_arm_target[7:]=candidate['idle_tuck_joint_q']
        if 'initial_left_tuck_joint_q' in candidate:
            self.clear_arm_target[:7]=candidate['initial_left_tuck_joint_q']
        self.approach_brake_start=None
        self.configure_first_approach()
        self.enter('EMPTY_ARM_CLEAR')

    def check(self):
        row=super().check()
        if self.use_initial_recipe() and self.phase in {'REST_IDLE_ARM','GRIP_CRADLE','CARRY_TILTED','WALK_TO_SHELF','SHELF_TILTED_RAISE','SHELF_TILTED_ACROSS','SHELF_TILTED_ALIGN','SHELF_TILTED_LOWER'} and self.candidate.get('first_transport_extracted_pose',False):
            now=float(self.s.data.time)
            if row['object_tilt_deg']>30:
                if self.first_transport_tilt_since is None:
                    self.first_transport_tilt_since=now
                elif now-self.first_transport_tilt_since>.2:
                    self.failure='Extracted-pose transport exceeded30deg for0.2s'
            else:
                self.first_transport_tilt_since=None
        return row

    def solve_arms(self, goals):
        gain=self.candidate.get('first_wrist_feedback',0.)
        if gain and self.use_initial_recipe() and self.phase in {'DESCEND','CLOSE'}:
            goals=goals.copy()
            actual=self.s.held_goals()[self.side_index]
            correction=gain*(goals[self.side_index,:3,3]-actual[:3,3])
            norm=np.linalg.norm(correction)
            correction*=min(1.,.015/max(norm,1e-12))
            goals[self.side_index,:3,3]+=correction
        # The ordinary IK path also updates command_q. Preserve its active-arm
        # update, but give the inactive reference one writer rather than two
        # opposite per-step limits cancelling each other.
        previous = self.command_q.copy()
        command = super().solve_arms(goals)
        if (natural_idle.active(self) or (self.phase=='BASE_APPROACH'
                and direct_empty_return.continuing_idle(self) is not None)):
            idle = 1-self.side_index
            select = slice(idle*7,(idle+1)*7)
            self.command_q[select] = previous[select]
        return natural_idle.hold_idle(self, command)

    def decision(self):
        direct_empty_return.begin_early_fold(self)
        direct_empty_return.begin(self)
        direct_empty_return.advance_waypoint(self)
        if (self.phase == self.candidate.get('natural_idle_trigger_phase', 'WALK_TO_SHELF')
                and natural_idle.staged(self)
                and self.index not in getattr(self, 'natural_idle_lower_done', [])
                and not natural_idle.active(self)):
            # Wait until the first actual walking decision: preserve the final
            # successful EXTRACT action and lower the idle arm before walking.
            if self.acquired and self.candidate.get('natural_idle_precarry_original_tighten', False):
                self.post_acquire_grip()
            idle = 1-self.side_index
            self.natural_idle_lower_state = dict(index=self.index, start=float(self.s.data.time),
                resume_phase=self.phase, expects_hold=bool(self.acquired),
                q_from=self.s.scratch.qpos[self.s.mapping.qpos[14:][idle*7:(idle+1)*7]].tolist())
            self.natural_lower_active_goal = self.s.held_goals()[self.side_index].copy()
            if self.candidate.get('reuse_settled_idle_posture', False):
                target = np.asarray(self.candidate['natural_idle_joint_q_by_side'][('left','right')[idle]])
                actual = self.s.scratch.qpos[self.s.mapping.qpos[14:][idle*7:(idle+1)*7]]
                if np.max(abs(actual-target)) < .05:
                    self.natural_idle_lower_state['start'] -= self.candidate.get('natural_idle_lower_duration_s',12.)
                    self.natural_idle_lower_done = getattr(self,'natural_idle_lower_done',[])+[self.index]
                    self.milestones.append(dict(time_s=float(self.s.data.time),bottle=self.index,
                        event='idle_arm_already_settled_no_repeated_lowering',side=('left','right')[idle]))
            if self.idle_stance_hold_enabled():
                # Retain the physically reached heading, rather than the old
                # approach-input target, while the idle arm moves.
                self.start_base_hold()
                offset=self.candidate.get('pick_stance_hold_offset_world_by_can',{}).get(str(self.index))
                if offset is not None:
                    self.first_hold_xy=self.object_frame()[:2,3]+np.asarray(offset)
                heading=self.candidate.get('pick_stance_hold_heading_deg_by_can',{}).get(str(self.index))
                if heading is not None:
                    self.first_hold_yaw=np.deg2rad(heading)
            if self.candidate.get('natural_idle_background_lowering', False):
                self.milestones.append(dict(time_s=float(self.s.data.time),bottle=self.index,
                    event='idle_arm_lowering_overlaps_pickup',side=('left','right')[idle]))
            else:
                super().enter('REST_IDLE_ARM')
        if natural_idle.update_background_lowering(self):
            return
        if self.phase == 'REST_IDLE_ARM':
            now = float(self.s.data.time)
            age = now-self.natural_idle_lower_state['start']
            goals = np.array([self.body_frame()@T for T in self.park])
            goals[self.side_index] = self.natural_lower_active_goal
            self.send(goals, np.zeros(3))
            actual = self.s.held_goals()[self.side_index]
            ep = np.linalg.norm(actual[:3,3]-self.natural_lower_active_goal[:3,3])
            er = np.degrees(np.arccos(np.clip((np.trace(actual[:3,:3].T@self.natural_lower_active_goal[:3,:3])-1)/2,-1,1)))
            idle = 1-self.side_index
            side = ('left','right')[idle]
            target = np.array(self.candidate['natural_idle_joint_q_by_side'][side])
            eq = np.max(abs(self.s.scratch.qpos[self.s.mapping.qpos[14:][idle*7:(idle+1)*7]]-target))
            if age>=self.candidate.get('natural_idle_lower_duration_s',8.) and ep<.008 and er<8 and eq<.05 and (not self.natural_idle_lower_state['expects_hold']
                       or (self.held_since is not None and now-self.held_since>.2)):
                self.natural_idle_lower_done = getattr(self,'natural_idle_lower_done',[])+[self.index]
                self.park[idle] = np.linalg.inv(self.body_frame())@self.s.held_goals()[idle]
                self.milestones.append(dict(time_s=now,bottle=self.index,event='idle_arm_lowered', resume_phase=self.natural_idle_lower_state['resume_phase'],side=side))
                self.enter(self.natural_idle_lower_state['resume_phase'])
            elif age>self.candidate.get('natural_idle_lower_duration_s',8.)+6:
                self.failure = f'Idle arm lowering did not settle: active wrist {ep*1000:.1f}mm/{er:.1f}deg idlejoint {eq:.3f}rad'
            return
        if self.candidate.get('idle_right_offset_by_can') or self.candidate.get('idle_arm_offset_by_can'):
            self._decision_phase = self.phase
        if (self.phase == 'CLOSE'
                and self.index in self.candidate.get('open_seat_on_close_decision_cans', [])
                and getattr(self, 'open_seated_index', None) != self.index
                and (str(self.index) in self.candidate.get('preclose_open_seat_pose_by_can', {})
                     or str(self.index) in self.candidate.get('preclose_open_seat_local_by_can', {}))):
            # Preserve the final DESCEND command and the normal CLOSE boundary
            # before starting the open-hand seating tested from that boundary.
            self._open_seat_from_decision = True
            try:
                self.enter('CLOSE')
            finally:
                self._open_seat_from_decision = False
        if self.phase == 'SEAT_OPEN':
            age = float(self.s.data.time) - self.phase_start
            goals = np.array([self.body_frame() @ T for T in self.park])
            target = geometry.mix_transform(self.from_goal, self.open_seat_target,
                                            geometry.smoothstep(age / 2.))
            target = settled_seating.reference(self, target)
            goals[self.side_index] = target
            self.grasp_q = self.open_seat_prior.copy()
            actual = self.s.held_goals()[self.side_index]
            ep = np.linalg.norm(actual[:3, 3] - self.open_seat_target[:3, 3])
            er = np.rad2deg(np.arccos(np.clip((np.trace(actual[:3, :3].T @ self.open_seat_target[:3, :3])-1)/2, -1., 1.)))
            self.commands[self.side_index] = 0
            # Keep the same native lower-body and arm command path as DESCEND
            # and CLOSE; delivery.send additionally tucks the inactive arm.
            s = self.s
            s.loco.command[:] = (self.base_hold_command(np.zeros(3))
                if self.idle_stance_hold_enabled() else 0.)
            s.loco.pose_command[:] = [self.pick_height(), self.standing_pitch()]
            s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(np.float32)
            legs = self.torso_command(type(s.loco).act(s.loco, s.scratch))
            s.executed = np.r_[legs, self.solve_arms(goals)]
            s.native.q_des = s.executed.copy()
            s.policy.q_des = s.executed.copy()
            pose = self.candidate.get('preclose_open_seat_pose_by_can', {}).get(str(self.index))
            can_error = 0.
            if pose is not None:
                measured = actual[:3, :3].T @ (self.object_frame()[:3, 3] - actual[:3, 3])
                can_error = np.linalg.norm(measured - np.array(pose['can_in_wrist']))
            can_tolerance = self.candidate.get('open_seat_can_tolerance_m_by_can', {}).get(str(self.index), .006)
            settled_seating.update(self, actual, ep, er, can_error, can_tolerance, age)
            if (age >= 2. and ep < .002 and er < 2. and can_error < can_tolerance
                    and settled_seating.reference_finished(self)):
                self.open_seated_index = self.index
                self.open_seat_close_goal = actual.copy()
                self.open_seat_close_arm = s.scratch.qpos[s.mapping.qpos[14:][self.side_index*7:(self.side_index+1)*7]].copy()
                self.enter('CLOSE')
            elif age > 7.:
                self.failure = f'Open-hand seating missed {ep*1000:.1f}mm/{er:.1f}deg, palm alignment {can_error*1000:.1f}mm'
            return
        if self.phase == 'GRIP_CRADLE':
            age = float(self.s.data.time) - self.phase_start
            frame = np.eye(4)
            frame[:3, :3] = self.s.scratch.xmat[self.cradle_torso_id].reshape(3, 3)
            frame[:3, 3] = self.s.scratch.xpos[self.cradle_torso_id]
            target = frame @ geometry.mix_transform(self.cradle_from_body, self.cradle_target_body, geometry.smoothstep(age / 2.))
            goals = np.array([self.body_frame() @ T for T in self.park])
            goals[self.side_index] = target
            actual = self.s.held_goals()[self.side_index]
            ep = np.linalg.norm(actual[:3, 3] - target[:3, 3])
            er = np.degrees(np.arccos(np.clip((np.trace(actual[:3, :3].T @ target[:3, :3])-1)/2, -1., 1.)))
            if age >= 2 and ep < .008 and er < 8 and self.held_since is not None and self.s.data.time-self.held_since > .2:
                self.first_cradle_done = True
                self.cradled_cans = getattr(self, 'cradled_cans', [])+[self.index]
                self.milestones.append(dict(time_s=float(self.s.data.time), bottle=self.index,
                    event='finite_held_wrist_cradle', local_x_deg=self.candidate.get('first_cradle_local_x_deg', 0.),
                    target_tilt_deg=self.candidate.get('held_cradle_tilt_deg_by_can', {}).get(str(self.index))))
                self.enter('SHELF_ALIGN' if self.candidate.get('first_cradle_at_shelf', False) else 'UPRIGHT')
            elif age > 7:
                self.failure = f'Held wrist cradle missed {ep*1000:.1f}mm/{er:.1f}deg'
            self.grasp_q = self.ik_q[self.side_index*7:(self.side_index+1)*7].copy()
            self.send(goals, np.zeros(3))
            return
        if self.phase == 'PICK_STANCE_ALIGN':
            now = float(self.s.data.time)
            age = now - self.phase_start
            body = self.body_frame()
            error = self.alignment_target - body[:2, 3]
            velocity = self.s.scratch.qvel[:2]
            if getattr(self, 'alignment_yaw_target', None) is not None:
                yaw = np.arctan2(body[1,0],body[0,0])
                yaw_error = geometry.wrap_angle(self.alignment_yaw_target-yaw)
                if abs(yaw_error)<np.deg2rad(1.):
                    self.alignment_yaw_parked = True
                elif abs(yaw_error)>np.deg2rad(2.5):
                    self.alignment_yaw_parked = False
                rate = np.clip(1.5*yaw_error-.3*self.s.scratch.qvel[5], -.075, .075)
                command = (min(.3,max(.15,4*rate)) if rate>0 else max(-.8,-.48+4*rate))
                if rate>0 and 'first_pregrasp_positive_yaw_input' in self.candidate:
                    command = float(self.candidate['first_pregrasp_positive_yaw_input'])
                    if not -.8 <= command <= .4:
                        raise ValueError('Raised-hand yaw input exceeds established native range')
                twist = np.array([0.,0.,0. if self.alignment_yaw_parked else command])
                good = (age>.5 and abs(yaw_error)<np.deg2rad(1.5)
                        and np.linalg.norm(velocity)<.05 and abs(self.s.scratch.qvel[5])<.08)
                self.stable_since = (now if self.stable_since is None else self.stable_since) if good else None
                if np.linalg.norm(error)>.04:
                    self.failure = 'Raised-hand yaw alignment exceeded original4cm station tolerance'
                elif self.stable_since is not None and now-self.stable_since>.4:
                    self.yaw_aligned_pick_index = self.index
                    self.alignment_yaw_target = None
                    self.enter('TILT_DOWN')
                elif age>8.:
                    self.failure = 'Raised-hand yaw alignment did not settle within8s'
                self.send(self.alignment_goals,twist)
                return
            root_error = error.copy()
            feet_target = getattr(self, 'alignment_feet_target', None)
            if feet_target is not None:
                feet = self.s.scratch.xpos[self.alignment_feet_ids, :2].mean(axis=0)
                dt = now-self.alignment_last_feet_time
                velocity = (feet-self.alignment_last_feet_xy)/dt if dt > 0 else np.zeros(2)
                self.alignment_last_feet_xy = feet.copy()
                self.alignment_last_feet_time = now
                error = feet_target-feet
            world = 4.0 * error - 2.0 * velocity
            twist = np.r_[np.clip(body[:2, :2].T @ world, -.12, .12), 0.]
            forward_error = (body[:2, :2].T @ error)[0]
            if forward_error > .008 and np.linalg.norm(velocity) < .04:
                twist[0] = .15
            if feet_target is not None:
                floor = float(self.candidate.get('first_fine_stance_motion_floor_mps', .15))
                if not .15 <= floor <= .20:
                    raise ValueError('Foot-placement correction exceeds native walking input range')
                local_error = body[:2, :2].T @ error
                local_velocity = body[:2, :2].T @ velocity
                for axis in range(2):
                    if abs(local_error[axis]) > .008 and abs(local_velocity[axis]) < .04:
                        twist[axis] = np.sign(local_error[axis])*max(abs(twist[axis]), floor)
            lateral_floor = float(self.candidate.get('first_fine_stance_lateral_floor_mps', 0.)) if not self.completed else 0.
            if not 0 <= lateral_floor <= .15:
                raise ValueError('Fine stance lateral floor exceeds original approach speed range')
            lateral_error = (body[:2, :2].T @ error)[1]
            lateral_velocity = (body[:2, :2].T @ velocity)[1]
            if feet_target is None and lateral_floor > 0 and abs(lateral_error) > .008 and abs(lateral_velocity) < .04:
                twist[1] = np.sign(lateral_error)*max(abs(twist[1]), lateral_floor)
            twist *= geometry.smoothstep(age/.5)
            brake_distance = float(self.candidate.get('first_fine_stance_brake_m', .010)) if not self.completed else .010
            if not .008 <= brake_distance <= .020:
                raise ValueError('Fine stance brake trigger outside8–20mm motion range')
            if self.alignment_brake_start is None and np.linalg.norm(error) < brake_distance:
                self.alignment_brake_start = now
                self.alignment_brake_twist = twist.copy()
            if self.alignment_brake_start is not None:
                brake_age = now - self.alignment_brake_start
                twist = self.alignment_brake_twist * (1-geometry.smoothstep(brake_age/.4))
                if brake_age > 1.5 and np.linalg.norm(error) > .015:
                    self.alignment_brake_start = None
                good = (brake_age > 1.0 and np.linalg.norm(error) < .012
                        and np.linalg.norm(root_error) < .012
                        and np.linalg.norm(self.s.scratch.qvel[:2]) < .05
                        and np.linalg.norm(velocity) < .05)
                self.stable_since = (now if self.stable_since is None else self.stable_since) if good else None
                if self.stable_since is not None and now-self.stable_since > .3:
                    self.aligned_pick_index = self.index
                    self.enter('DESCEND')
            if age > 8.:
                self.failure = 'Fine empty-hand stance did not settle before descent'
            self.send(self.alignment_goals, twist)
            return
        if supported_placement.decision(self):
            return
        if self.use_initial_recipe() and self.phase=='CARRY_TILTED':
            duration=float(self.candidate['first_tilted_retract_s'])
            if not 1<=duration<=6:
                raise ValueError('Tilted retraction duration outside planned range')
            age=float(self.s.data.time)-self.phase_start
            body=self.body_frame()
            local=geometry.mix_transform(self.tilted_carry_from,self.tilted_carry_target,geometry.smoothstep(age/duration))
            goals=np.array([body@T for T in self.park])
            goals[self.side_index]=body@local
            if self.phase in self.candidate.get('first_warm_start_phases',[]):
                self.grasp_q=self.ik_q[self.side_index*7:(self.side_index+1)*7].copy()
            actual=self.s.held_goals()[self.side_index]
            if age>=duration:
                ep=np.linalg.norm(actual[:3,3]-goals[self.side_index,:3,3])
                er=float(np.rad2deg(np.arccos(np.clip((np.trace(actual[:3,:3].T@goals[self.side_index,:3,:3])-1)/2,-1,1))))
                if ep<.008 and er<8 and self.held_since is not None and float(self.s.data.time)-self.held_since>.2:
                    self.enter('WALK_TO_SHELF')
                elif age>duration+5:
                    self.failure=f'Tilted retraction wrist tracking error{ep*1000:.1f}mm'
            self.send(goals,np.zeros(3))
            return
        if self.use_initial_recipe() and self.phase=='WALK_TO_SHELF' and self.candidate.get('first_transport_extracted_pose',False):
            body=self.body_frame()
            goals=np.array([body@T for T in self.park])
            goals[self.side_index]=steady_carry.reference(self, body@self.wrist_carry_frame)
            twist,reached=self.walk(self.walk_target)
            exit_passage = (getattr(self, 'loaded_exit_pending', False)
                and self.index in self.candidate.get('loaded_exit_continuous_cans', [])
                and np.linalg.norm(self.walk_target-body[:2,3]) < .045
                and body[1,3] < 1.60 and self.acquired)
            if (reached or exit_passage) and getattr(self, 'loaded_exit_pending', False):
                self.walk_target = self.loaded_exit_final_target.copy()
                self.loaded_exit_pending = False
                self.stable_since = None
                self.loaded_arrival_since = None
                self.loaded_xy_arrival_parked = False
                self.loaded_yaw_arrival_parked = False
                self.milestones.append(dict(time_s=float(self.s.data.time), bottle=self.index, event='loaded_table_retreat_completed'))
            elif (reached or (self.index in self.candidate.get('loaded_front_continuous_cans', [])
                    and not getattr(self, 'loaded_exit_pending', False)
                    and not self.first_transport_approached
                    and np.linalg.norm(self.walk_target-body[:2,3]) < .065
                    and body[1,3] < 1.66 and self.acquired)):
                approach_y = self.candidate.get('transport_approach_y_by_can', {}).get(str(self.index), self.candidate.get('first_transport_approach_y'))
                if approach_y is not None and not self.first_transport_approached:
                    self.walk_target[1] = float(approach_y)
                    self.first_transport_approached=True
                    self.loaded_xy_arrival_parked=False
                    self.loaded_yaw_arrival_parked=False
                    self.stable_since=None
                    self.loaded_arrival_since=None
                    self.milestones.append(dict(time_s=float(self.s.data.time),bottle=self.index,event='loaded_front_approach_started'))
                else:
                    self.enter('SHELF_ALIGN')
            elif float(self.s.data.time)-self.phase_start>100:
                self.failure='Extracted-pose loaded walk did not settle'
            self.send(goals,twist)
            return
        if self.use_initial_recipe() and self.phase in self.candidate.get('first_warm_start_phases',[]):
            self.grasp_q=self.ik_q[self.side_index*7:(self.side_index+1)*7].copy()
        if self.use_initial_recipe() and self.phase in {'UPRIGHT','CARRY_RETRACT','SHELF_ALIGN'} and self.candidate.get('first_fixed_palm_center',False):
            maximum=int(self.candidate.get('first_palm_center_reseats',0))
            if not 0<=maximum<=1:
                raise ValueError('At most one finite palm-center correction per stage')
            now=float(self.s.data.time)
            if getattr(self,'first_palm_reseats',0)<maximum and now-self.phase_start>=4 and self.held_since is not None and now-self.held_since>.2:
                row=self.s.dual_measure()[self.side_index]
                if row['object_linear_speed_mps']<.03 and row['object_angular_speed_radps']<.4:
                    wrist=self.s.held_goals()[self.side_index]
                    self.first_palm_blend_from=self.first_palm_center.copy()
                    self.first_palm_blend_start=now
                    self.first_palm_center=wrist[:3,:3].T@(self.object_frame()[:3,3]-wrist[:3,3])
                    self.first_palm_reseats=1
                    self.milestones.append(dict(time_s=now,bottle=self.index,event='finite_palm_center_correction',phase=self.phase,count=1))
        if self.use_initial_recipe() and self.phase in {'UPRIGHT','CARRY_RETRACT','SHELF_ALIGN'} and self.candidate.get('first_fixed_grip_reference',False):
            count=getattr(self,'first_relation_reseats',0)
            maximum=int(self.candidate.get('first_grip_reseats',0))
            if not 0<=maximum<=2:
                raise ValueError('At most two finite grip-reference corrections per stage')
            now=float(self.s.data.time)
            if count<maximum and now-self.phase_start>=4+2*count and self.held_since is not None and now-self.held_since>.2:
                rows=self.s.dual_measure()
                row=rows[self.side_index]
                if row['object_linear_speed_mps']<.03 and row['object_angular_speed_radps']<.4:
                    measured=np.linalg.inv(self.object_frame())@self.s.held_goals()[self.side_index]
                    self.first_relation_blend_from=self.first_fixed_relation.copy()
                    self.first_relation_blend_start=now
                    self.first_fixed_relation=measured
                    self.first_relation_reseats=count+1
                    self.milestones.append(dict(time_s=now,bottle=self.index,event='finite_grip_reference_correction',phase=self.phase,count=count+1))
        closed_thumb=self.candidate.get('first_closed_thumb')
        finger_delta = self.candidate.get('closed_finger_delta_by_can', {}).get(str(self.index))
        if finger_delta is not None:
            hand = self.s.hands.controllers[self.side]
            pose = self.original_closed_poses[self.side] + np.array(finger_delta)
            if np.any(pose < hand.lower) or np.any(pose > hand.upper):
                raise ValueError('Closed finger target outside original joint limits')
            if self.phase in {'OPEN', 'WITHDRAW', 'SETTLE', 'RETURN', 'RETURN_REORIENT'}:
                hand.poses[1] = self.original_closed_poses[self.side].copy()
            else:
                hand.poses[1] = pose
                if hand.command == 1:
                    hand.input.target_position = pose.tolist()
        if self.use_initial_recipe() and closed_thumb is not None:
            hand=self.s.hands.controllers[self.side]
            pose=self.original_closed_poses[self.side].copy()
            pose[0]=closed_thumb
            if np.any(pose<hand.lower) or np.any(pose>hand.upper):
                raise ValueError('First closed-thumb target outside original joint limits')
            hand.poses[1]=pose
            if hand.command==1:
                hand.input.target_position=pose.tolist()
        grip_extra = bool(np.any(self.post_acquire_grip_delta()))
        if (grip_extra and self.phase == 'PROBE' and self.acquired
                and self.index in self.candidate.get('tighten_on_probe_cans', [])
                and self.held_since is not None
                and float(self.s.data.time)-self.held_since >= .1):
            self.post_acquire_grip()
        if grip_extra and self.use_initial_recipe() and self.phase == 'OPEN':
            self.s.hands.controllers[self.side].poses[1] = self.original_closed_poses[self.side].copy()
        if grip_extra and self.use_initial_recipe() and self.acquired and self.phase in {'UPRIGHT','CARRY_RETRACT','WALK_TO_SHELF','SHELF_ALIGN','SHELF_RAISE','SHELF_LOWER'}:
            # Use the same validated target at entry and during transport.
            # A second bend-only assignment used to erase a configured thumb
            # opposition change on the next walking decision.
            self.post_acquire_grip()
        if self.phase=='SHELF_RAISE':
            age=float(self.s.data.time)-self.phase_start
            body=self.body_frame()
            goals=np.array([body@T for T in self.park])
            goals[self.side_index]=geometry.mix_transform(self.from_goal,self.shelf_raise_target,geometry.smoothstep(age/3))
            self.send(goals,np.zeros(3))
            top=self.s.scratch.geom_xpos[self.s.middle_geom,2]+self.s.model.geom_size[self.s.middle_geom,2]
            if age>=3 and self.bottom()>top+.04 and np.linalg.norm(self.s.scratch.qvel[:2])<.05:
                self.object_to_hand=np.linalg.inv(self.object_frame())@self.s.held_goals()[self.side_index]
                self.first_shelf_raised=True
                self.enter('SHELF_ALIGN')
            elif age>8:
                self.failure='Held can did not rise above shelf approach clearance'
            return
        amount=self.candidate.get('finger_preshape',0.)
        if amount:
            hand=self.s.hands.controllers[self.side]
            pose=self.original_open_poses[self.side].copy()
            if self.phase not in {'OPEN','WITHDRAW','SETTLE','RETURN','RETURN_REORIENT'}:
                pose[2:]+=amount*(hand.poses[1][2:]-pose[2:])
            if not np.array_equal(pose,hand.poses[0]):
                hand.poses[0]=pose
                if hand.command==0:
                    hand.input.target_position=pose.tolist()
        open_thumb = self.candidate.get('open_thumb_by_can', {}).get(str(self.index), self.candidate.get('first_open_thumb'))
        if self.use_initial_recipe() and open_thumb is not None:
            hand=self.s.hands.controllers[self.side]
            pose=hand.poses[0].copy()
            pose[0]=self.original_open_poses[self.side][0] if self.phase in {'RETURN','RETURN_REORIENT'} else open_thumb
            if np.any(pose<hand.lower) or np.any(pose>hand.upper):
                raise ValueError('First open-thumb target outside original joint limits')
            hand.poses[0]=pose
            if hand.command==0:
                hand.input.target_position=pose.tolist()
        if self.phase=='BASE_APPROACH' and self.use_initial_recipe():
            now=float(self.s.data.time)
            body=self.body_frame()
            error=self.base_target-body[:2,3]
            yaw=np.arctan2(body[1,0],body[0,0])
            yaw_error=geometry.wrap_angle(self.target_yaw-yaw)
            xy_control = self.candidate.get('approach_xy_by_can', {}).get(str(self.index), {})
            gain = np.broadcast_to(np.asarray(xy_control.get('gain', 8.), dtype=float), (2,))
            damping = np.broadcast_to(np.asarray(xy_control.get('damping', 0.), dtype=float), (2,))
            speed_limit = np.broadcast_to(np.asarray(xy_control.get('speed_limit_mps', .15), dtype=float), (2,))
            if (np.any(gain < 0) or np.any(gain > 8) or np.any(damping < 0)
                    or np.any(damping > 3) or np.any(speed_limit <= 0)
                    or np.any(speed_limit > .15)):
                raise ValueError('Approach feedback exceeds existing motion range')
            world=np.clip(gain*error - damping*self.s.scratch.qvel[:2], -speed_limit,speed_limit)
            twist=np.r_[body[:2,:2].T@world,np.clip(6*yaw_error,-.6,.6)]
            calibrated_yaw_command = None
            if self.index in self.candidate.get('repeat_approach_calibrated_yaw_cans', []):
                if abs(yaw_error) < np.deg2rad(1.5):
                    self.approach_yaw_parked = True
                elif abs(yaw_error) > np.deg2rad(4.5):
                    self.approach_yaw_parked = False
                rate = np.clip(2*yaw_error-.3*self.s.scratch.qvel[5], -.1, .1)
                twist[2] = 0. if getattr(self, 'approach_yaw_parked', False) else np.clip(-.48+4*rate, -.8, .4)
                calibrated_yaw_command = twist[2]
            if self.index in self.candidate.get('approach_native_yaw_feedback_cans', []):
                if abs(yaw_error) < np.deg2rad(1.5):
                    self.approach_yaw_parked = True
                elif abs(yaw_error) > np.deg2rad(2.5 if self.index in self.candidate.get('continuous_pick_pitch_cans', []) else 4.5):
                    self.approach_yaw_parked = False
                rate=np.clip(2*yaw_error-.3*self.s.scratch.qvel[5],-.1,.1)
                twist[2]=(0. if getattr(self,'approach_yaw_parked',False)
                          else min(.4,4*rate) if rate>0 else max(-.8,-.48+4*rate))
                calibrated_yaw_command=twist[2]
            twist*=geometry.smoothstep((now-self.phase_start)/.8)
            brake_m = self.candidate.get('repeat_approach_brake_m', .03) if self.completed else .03
            accept_m = self.candidate.get('repeat_approach_accept_m', .04) if self.completed else .04
            braking = self.candidate.get('approach_braking_by_can', {}).get(str(self.index), {})
            original_accept_m = accept_m
            accept_m = float(braking.get('accept_m', original_accept_m))
            if not .01 <= accept_m <= original_accept_m:
                raise ValueError('Approach acceptance may only tighten the existing tolerance')
            brake_m = float(braking.get('start_m', brake_m))
            brake_s = float(braking.get('duration_s', .6))
            if not .015 <= brake_m <= .08 or not .3 <= brake_s <= 1.:
                raise ValueError('Approach braking outside established local motion bounds')
            if braking.get('retry_inside_acceptance', False) and getattr(self, 'approach_brake_retry', False):
                # A failed early stop must approach the target again. Reusing
                # the outer trigger immediately would repeatedly brake outside
                # the unchanged arrival tolerance without correcting position.
                brake_m = min(brake_m, accept_m*.5)
                floor = float(braking.get('retry_min_body_speed_mps', 0.))
                if not 0 <= floor <= .15:
                    raise ValueError('Retry speed floor exceeds existing approach speed range')
                local_error = body[:2,:2].T @ error
                local_velocity = body[:2,:2].T @ self.s.scratch.qvel[:2]
                for axis in range(2):
                    if (abs(local_error[axis]) > .015
                            and twist[axis]*local_error[axis] > 0
                            and abs(local_velocity[axis]) < .04):
                        twist[axis] = np.sign(twist[axis])*max(abs(twist[axis]), floor)
            retry_inside = (braking.get('retry_inside_acceptance', False)
                            and getattr(self, 'approach_brake_retry', False)
                            and np.linalg.norm(error)<accept_m)
            if (self.approach_brake_start is None and (np.linalg.norm(error)<brake_m or retry_inside)
                    and (braking.get('independent_yaw', False)
                         or self.candidate.get('first_brake_independent_yaw', False)
                         or abs(yaw_error)<np.deg2rad(4))):
                self.approach_brake_start=now
                self.approach_brake_command=twist.copy()
            if self.approach_brake_start is not None:
                age=now-self.approach_brake_start
                twist=self.approach_brake_command*(1-geometry.smoothstep(age/brake_s))
                if age>3 and (np.linalg.norm(error)>accept_m or abs(yaw_error)>np.deg2rad(2. if self.index in self.candidate.get('continuous_pick_pitch_cans', []) else 5.)):
                    self.approach_brake_start=None
                    self.approach_brake_retry=True
                elif (age>1.8 and np.linalg.norm(error)<accept_m
                      and np.linalg.norm(self.s.scratch.qvel[:2])<.05
                      and (self.index not in self.candidate.get('approach_native_yaw_feedback_cans', [])
                           or abs(yaw_error)<np.deg2rad(2. if self.index in self.candidate.get('continuous_pick_pitch_cans', []) else 5.))
                      and (self.index not in self.candidate.get('continuous_pick_pitch_cans', [])
                           or abs(self.s.scratch.qvel[5])<.05)
                      and direct_empty_return.ready(self)):
                    final_target = getattr(self, 'repeat_pick_final_target', None)
                    if final_target is not None:
                        self.base_target = final_target.copy()
                        self.repeat_pick_final_target = None
                        self.enter('BASE_APPROACH')
                    else:
                        self.enter('PREPARE_ABOVE')
            if (calibrated_yaw_command is not None
                    and self.index in self.candidate.get('approach_decoupled_yaw_cans', [])):
                # Smooth translation while retaining the calibrated native yaw
                # branch; a raw-input ramp through -.4/-.2 reverses its turn.
                twist[2] = calibrated_yaw_command
            if self.index in self.candidate.get('approach_zero_yaw_cans', []):
                # This candidate begins already facing the successful grasp
                # heading. Keep turning separate from the near-table approach.
                twist[2] = 0.
            if now-self.phase_start>20:
                self.failure='First forehand stance did not settle within20s'
            self.send(np.array([body@T for T in self.park]),twist)
            return
        if self.phase!='EMPTY_ARM_CLEAR':
            return super().decision()
        s=self.s
        age=float(s.data.time)-self.phase_start
        s.loco.command[:]=0
        s.loco.pose_command[:]=[.82,0]
        bridge_s = float(self.candidate.get('box_to_loco_blend_s', 0.))
        if bridge_s and not .4 <= bridge_s <= 4.:
            raise ValueError('Box-to-Loco reference bridge must last .4–4 seconds')
        if bridge_s and not hasattr(self, 'box_loco_handover'):
            self.box_loco_handover = dict(start=float(s.data.time), from_target=s.executed[:14].tolist())
            if self.candidate.get('box_to_loco_refresh_history', False):
                s.loco.reset(s.scratch, previous_target=s.executed[:14])
            self.milestones.append(dict(time_s=float(s.data.time),bottle=self.index,
                event='box_to_loco_reference_bridge',duration_s=bridge_s,
                refresh_inactive_history=bool(self.candidate.get('box_to_loco_refresh_history',False))))
        s.loco.last_action=((s.executed[:14]-s.loco.default)/s.loco.scale).astype(np.float32)
        legs=type(s.loco).act(s.loco,s.scratch)
        if bridge_s:
            state=self.box_loco_handover
            fraction=natural_idle.blend((float(s.data.time)-state['start'])/bridge_s)
            legs=(1-fraction)*np.asarray(state['from_target'])+fraction*legs
        arm_s=float(self.candidate.get('box_to_loco_arm_blend_s',3.))
        if not 3.<=arm_s<=8.:
            raise ValueError('Empty arm fold must span3–8s')
        q=(natural_idle.transition(self.clear_arm_from, self.clear_arm_target, age)
           if (self.candidate.get("natural_idle_joint_q_by_side")
               and not natural_idle.staged(self)) else
           self.clear_arm_from+geometry.smoothstep(age/arm_s)*(self.clear_arm_target-self.clear_arm_from))
        arms=q+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[14:]]/s.native.kp[14:]
        s.executed=np.r_[legs,arms]
        s.native.q_des=s.executed.copy()
        s.policy.q_des=s.executed.copy()
        if age>4 and np.max(abs(s.scratch.qpos[s.mapping.qpos[14:]]-self.clear_arm_target))<.05:
            self.park=np.array([np.linalg.inv(self.body_frame())@T for T in s.held_goals()])
            self.initial_empty_park=self.park.copy()
            self.initial_empty_arm_q=s.scratch.qpos[s.mapping.qpos[14:]].copy()
            if self.candidate.get('repeat_initial_staging', False):
                body = self.body_frame()
                self.initial_root_xy = body[:2, 3].copy()
                self.initial_empty_yaw = float(np.arctan2(body[1, 0], body[0, 0]))
            self.ik_q=self.initial_empty_arm_q.copy()
            self.command_q=self.ik_q.copy()
            self.enter('BASE_APPROACH')
        elif age>(13 if self.candidate.get('natural_idle_joint_q_by_side') else 8):
            self.failure='Empty right-arm clearance did not settle'

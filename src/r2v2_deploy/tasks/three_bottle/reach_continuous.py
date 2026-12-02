"""Continuous Reach box prefix with a lower rim, followed by forehand IK.

The published box policies, targets and initial controller state are reused.
Scene edits happen before construction; no runtime state restoration is used.
"""
from __future__ import annotations
import numpy as np
from .workflow import Workflow


def serial(value):
    if isinstance(value,np.ndarray): return value.tolist()
    if isinstance(value,np.generic): return value.item()
    raise TypeError(type(value).__name__)


class ReachBoxWorld(Workflow):
    """Release palms after opening, before demanding zero hand contacts."""
    def __init__(self, scene_path, initial_base_x=-.3):
        super().__init__(scene_path=scene_path, initial_base_x=initial_base_x)
        self.open_clear_start=None
        self.open_clear_wait=None
        self.open_clear_events=[]
        self.open_support_loss_since=None
        self.inventory_tilt_since=None
        self.back_brake_from=None

    def guard_inventory(self):
        now=float(self.data.time)
        tilts=[float(np.degrees(np.arccos(np.clip(self.scratch.xmat[b].reshape(3,3)[2,2],-1,1)))) for b in self.bottle_bodies]
        self.inventory_tilt_since=(now if self.inventory_tilt_since is None else self.inventory_tilt_since) if max(tilts)>15 else None
        if self.inventory_tilt_since is not None and now-self.inventory_tilt_since>.2:
            self.failure='Transported bottle lost upright posture >15deg for .2s'

    def carry_targets(self):
        if self.arm_mode!='reach':
            return super().carry_targets()
        # Keep the measured carry height/tilt while following base translation
        # and yaw; the existing hybrid interface executes these with Reach arms.
        from .geometry import rotation_z
        rotation=rotation_z(self.base_yaw()-self.yaw_anchor)
        targets=self.carry_anchor.copy()
        for i,anchor in enumerate(self.carry_anchor):
            targets[i,:3,:3]=rotation@anchor[:3,:3]
            targets[i,:2,3]=self.scratch.xpos[self.base,:2]+(rotation@(anchor[:3,3]-self.carry_base))[:2]
        return targets

    def compact_carry_targets(self):
        from .geometry import smoothstep
        age=float(self.data.time)-self.stage_start
        self.loaded_guard(self.measure())
        self.guard_inventory()
        targets=self.compact_anchor.copy()
        targets[:,:2,3]+=self.scratch.xpos[self.base,:2]-self.compact_base[:2]
        targets[:,:2,3]+=smoothstep(age/3)*self.compact_delta
        errors=self.errors(targets)
        row=self.measure()
        box=np.array(row['crate_position_m'])[:2]-self.scratch.xpos[self.base,:2]
        good=all(e[0]<.01 and e[1]<10 for e in errors) and row['crate_speed_mps']<.02
        centered=not self.carry_center or abs(box[1])<.015
        retracted=box[0]<=self.compact_initial_box[0]-max(0.,self.carry_compact-.02)
        if self.stable(good and centered and retracted and age>=3.5,.5):
            self.carry_compact_done=True
            self.event('Reach_carry_recenter_complete',row)
            self.enter('PICKUP')
        elif age>8:
            self.failure='Reach carry recenter did not settle at requested relative wrist/box position'
        return 'REACH_CARRY_COMPACT',targets,30.9

    def align_landing_targets(self):
        from .geometry import rotation_z,smoothstep,wrap_angle
        row=self.measure()
        self.loaded_guard(row)
        self.guard_inventory()
        now=float(self.data.time)
        age=now-self.stage_start
        error=self.align_landing-np.array(row['crate_position_m'])[:2]
        distance=float(np.linalg.norm(error))
        if self.align_brake_start is None and distance<=.04:
            self.align_brake_start=now
            self.align_brake_world=self.align_last_world.copy()
        if self.align_brake_start is None:
            direction=rotation_z(self.base_yaw())[:2,:2].T@(error/max(distance,1e-12))
            body=.15*direction/max(np.max(abs(direction)),1e-12)*smoothstep(age/.8)
            world=rotation_z(self.base_yaw())[:2,:2]@body
        else:
            world=self.align_brake_world*(1-smoothstep((now-self.align_brake_start)/1.2))
        self.align_last_world=world.copy()
        yaw=self.base_yaw()
        yaw_error=wrap_angle(self.turn_target_yaw-yaw)
        self.loco.command[:]=np.r_[rotation_z(yaw)[:2,:2].T@world,np.clip(yaw_error,-.15,.15)]
        good=self.align_brake_start is not None and now-self.align_brake_start>=1.8 and distance<.035 and abs(yaw_error)<np.deg2rad(5) and row['crate_speed_mps']<.02
        if self.stable(good,.5):
            self.loco.command[:]=0
            self.enter('ALIGNED_LANDING')
        elif age>20:
            self.failure='Loaded landing alignment did not settle at requested XY within20s'
        return self.stage,self.carry_targets(),self.paused_clock

    def bottle_metrics(self):
        row=super().bottle_metrics()
        if row is None:
            return row
        # Derive the same containment test from this candidate's actual walls.
        m=self.model
        bounds=[]
        for axis,negative,positive in [(0,'crate_back_wall','crate_front_wall'),(1,'crate_right_wall','crate_left_wall')]:
            a,b=m.geom(negative).id,m.geom(positive).id
            bounds.append((m.geom_pos[a,axis]+m.geom_size[a,axis],m.geom_pos[b,axis]-m.geom_size[b,axis]))
        R=self.scratch.xmat[self.crate_body].reshape(3,3)
        relative=R.T@(self.scratch.xpos[self.cargo_body]-self.scratch.xpos[self.crate_body])
        axis=R.T@self.scratch.xmat[self.cargo_body].reshape(3,3)[:,2]
        extent=.06*np.abs(axis)+.02*np.sqrt(np.maximum(0,1-axis**2))
        floor=m.geom('crate_bottom').id
        bottom=m.geom_pos[floor,2]+m.geom_size[floor,2]
        rim=max(m.geom_pos[m.geom(n).id,2]+m.geom_size[m.geom(n).id,2] for n in ['crate_back_wall','crate_front_wall','crate_left_wall','crate_right_wall'])
        row['fully_inside_cavity']=bool(all(lo-.002<=relative[i]-extent[i] and relative[i]+extent[i]<=hi+.002 for i,(lo,hi) in enumerate(bounds)) and relative[2]-extent[2]>=bottom-.002 and relative[2]+extent[2]<=rim+.002)
        center=m.geom_pos[floor,:2];half=m.geom_size[floor,:2]
        row['center_contained']=bool(np.all(abs(relative[:2]-center)<=half+.015) and -.005<=relative[2]<=.25)
        row['containment_geometry']=dict(inner_bounds_m=bounds,rim_m=rim,floor_top_m=bottom)
        return row

    def loaded_targets(self):
        from .box_smoothness import apply
        return apply(self, self._raw_loaded_targets())

    def _raw_loaded_targets(self):
        if self.stage=='ALIGN_LANDING':
            return self.align_landing_targets()
        if self.stage=='ALIGNED_LANDING':
            self.enter('STOP_OVER_TARGET')
        if self.stage=='REACH_CARRY_COMPACT':
            return self.compact_carry_targets()
        if self.stage=='PICKUP' and self.data.time>=30.9-1e-9 and (getattr(self,'carry_compact',0.) or getattr(self,'carry_center',False)) and not getattr(self,'carry_compact_done',False) and self.physical_pickup_verified:
            self.compact_anchor=self.held_goals().copy()
            self.compact_base=self.scratch.xpos[self.base].copy()
            self.compact_initial_box=self.scratch.xpos[self.crate_body,:2]-self.compact_base[:2]
            self.compact_delta=np.array([-self.carry_compact,-self.compact_initial_box[1] if self.carry_center else 0.])
            self.enter('REACH_CARRY_COMPACT')
            return self.compact_carry_targets()
        former=self.stage
        result=super().loaded_targets()
        if former=='STOP_AFTER_TURN' and self.stage=='STOP_OVER_TARGET' and getattr(self,'align_landing',None) is not None and not self.failure:
            self.align_brake_start=None
            self.align_last_world=np.zeros(2)
            self.enter('ALIGN_LANDING')
            self.loco.command[:]=0
            return self.stage,self.carry_targets(),self.paused_clock
        if self.stage=='TURN_LOADED' and getattr(self,'turn_heading_deg',None) is not None and not getattr(self,'turn_heading_configured',False):
            from .geometry import wrap_angle
            self.turn_target_yaw=self.turn_origin_yaw+wrap_angle(np.deg2rad(self.turn_heading_deg)-self.turn_origin_yaw)
            self.turn_heading_configured=True
        if self.stage=='LOWER_REVERSE' and not getattr(self,'table_depth_retargeted',False):
            # Retarget only the requested wrist descent; Reach still executes it.
            self.lower_depth += .98-getattr(self,'destination_top',.98)
            self.table_depth_retargeted=True
            from .geometry import rotation_z
            self.lower_retract_offset=rotation_z(self.base_yaw())[:2,0]*(-getattr(self,'lower_retract',0.))
            self.destination[:2]+=self.lower_retract_offset
        if former=='LOWER_REVERSE' and result[1] is not None:
            phase,targets,clock=result
            targets=targets.copy()
            progress=np.clip((self.lower_anchor[:,2,3].mean()-targets[:,2,3].mean())/self.lower_depth,0.,1.)
            targets[:,:2,3]+=progress*getattr(self,'lower_retract_offset',np.zeros(2))
            if self.stage=='OPEN':
                self.release_anchor=targets.copy()
            result=phase,targets,clock
        if self.stage=='TURN_LOADED' and getattr(self,'turn_lead_s',0.)>0 and not self.failure:
            age=max(0.,float(self.data.time)-self.stage_start)
            yaw_age=max(0.,age-self.turn_lead_s)
            error=self.turn_target_yaw-(self.turn_origin_yaw+self.turn_unwrapped)
            from .geometry import turn_command
            rate=turn_command(error,yaw_age,self.max_yaw_rate,self.yaw_floor)
            rate*=min(1.,yaw_age/self.turn_yaw_ramp_s)/max(min(1.,yaw_age/.6),1e-12)
            self.loco.command[:]=[self.turn_vx*min(1.,age/.6),0.,rate]
        elif self.stage=='TURN_LOADED' and getattr(self,'turn_ramp_s',.6)>.6 and not self.failure:
            age=max(0.,float(self.data.time)-self.stage_start)
            self.loco.command[:]*=min(1.,age/self.turn_ramp_s)/max(min(1.,age/.6),1e-12)
        if getattr(self,'smooth_back_stop',False) and not self.failure:
            if self.stage=='WALK_BACK':
                remaining=self.test_distance-(self.walk_start_position[0]-self.scratch.xpos[self.base,0])
                if remaining<=.06:
                    self.back_brake_from=self.loco.command.copy()
                    self.enter('STOP_BEFORE_TURN')
                    self.event('smooth_back_brake_started',self.measure())
                elif 0<self.command_speed<.12:
                    self.loco.command[:2]*=.12/self.command_speed
            if self.stage=='STOP_BEFORE_TURN' and self.back_brake_from is not None:
                from .geometry import smoothstep
                self.loco.command[:]=self.back_brake_from*(1-smoothstep((float(self.data.time)-self.stage_start)/1.5))
        if self.physical_pickup_verified and not self.box_prefix_finished:
            self.guard_inventory()
            if self.failure:
                return result
        if self.stage=='RETRACT' and self.owner=='reach' and self.open_clear_start is not None:
            phase,targets,clock=result
            targets=self.retreat_anchor+.4*(targets-self.retreat_anchor)
            return phase,targets,clock
        if self.stage!='OPEN' or self.owner!='reach' or self.failure:
            return result
        phase,targets,clock=result
        now=float(self.data.time)
        row=self.measure()
        good=self.pre_release_good(row) and not any(h['opposed'] for h in row['hands'].values())
        self.open_clear_wait=(now if self.open_clear_wait is None else self.open_clear_wait) if good else None
        if self.open_clear_start is None and self.open_clear_wait is not None and now-self.open_clear_wait>=.5:
            self.open_clear_start=now
            self.open_clear_events.append(dict(time_s=now,event='Begin slow Reach wrist withdrawal after actual table support and open fingers',measurement=row))
        if self.open_clear_start is not None:
            supported=(row['destination_table_contact'] and row['destination_vertical_N']>=.2*self.payload_mass*9.81 and not row['source_table_contact'] and not row['crate_floor_contact'] and row['crate_tilt_deg']<8)
            self.open_support_loss_since=(now if self.open_support_loss_since is None else self.open_support_loss_since) if not supported else None
            if self.open_support_loss_since is not None and now-self.open_support_loss_since>=.1:
                self.failure='Table support lost during open-hand Reach clearance for .1s'
                return result
            from . import geometry
            _,outside=self.path.sample(15.4)
            _,seated=self.path.sample(18.9)
            rotation=self.scratch.xmat[self.crate_body].reshape(3,3)
            yaw=np.arctan2(rotation[1,0],rotation[0,0])
            targets=self.release_anchor.copy()
            age=now-self.open_clear_start
            targets[:,:3,3]+=getattr(self,'open_clear_scale',.6)*geometry.smoothstep(age/3)*(geometry.rotation_z(yaw)@(outside[:,:3,3]-seated[:,:3,3]).T).T
            targets[0,:3,3]+=getattr(self,'open_clear_left_extra',0.)*geometry.smoothstep(age/3)*geometry.rotation_z(yaw)[:,1]
            targets[:,2,3]+=.06*geometry.smoothstep((age-3)/2)
        return phase,targets,clock

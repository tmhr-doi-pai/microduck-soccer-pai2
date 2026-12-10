#!/usr/bin/env python3
"""Microduck soccer (headless): walk to the ball, line up, kick it toward a goal,
and get back up after a fall. Renders an MP4 and writes a JSON log.

Built on microduck_rl/scripts/infer_policy.py (PolicyInference, BAM actuator model,
BAM command delay -- the same CPU MuJoCo setup the upstream project uses to rehearse
policies before the real robot). The original file is NOT modified.

Skills (all 65-D obs -> 15 actions, same observation layout):
  walk     Mjlab-Velocity-Flat-MicroDuck  (twist command vx, vy, wz)
  kick     Mjlab-BallKick-Flat-MicroDuck  (right foot, all-zero command, ball-blind)
  standup  Mjlab-StandUp-Flat-MicroDuck   (all-zero command)

The skill policies do not see the ball. This script uses the simulator's ball and
robot poses (perfect perception) in a finite-state machine that decides which skill
runs and which walking command is sent:

  START -> APPROACH -> LINEUP -> FINAL -> SETTLE -> KICK -> WATCH -> (APPROACH ... | GOAL)
  FINAL/SETTLE --(off the line / misaligned)--> BACKOFF -> APPROACH
  any state --(trunk tilt > FALL_TILT)--> STANDUP -> RECOVER -> APPROACH

Run from microduck_rl/ (needs its uv environment):
  uv run --no-sync python ../my/soccer_sim.py --video /tmp/soccer.mp4
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402
import onnxruntime as ort  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RL = os.path.join(REPO, "microduck_rl")
sys.path.insert(0, os.path.join(RL, "scripts"))
import infer_policy as ip  # noqa: E402

POL = os.path.join(HERE, "policies")
DEFAULT_WALK = os.path.join(POL, "velocity_pai2", "walk_14999.onnx")
DEFAULT_KICK = os.path.join(POL, "kick_pai2", "kick_right_9999.onnx")
DEFAULT_STANDUP = os.path.join(POL, "standup_pai2", "standup_14999.onnx")

# Ball centre in the robot's yaw frame for a right-foot kick (training's
# reset_ball_in_front_of_foot: offset (0.09, -0.042), uniform noise +/-0.015 per axis).
KICK_OFFSET = np.array([ip.BALL_OFFSET_X, -ip.BALL_OFFSET_ABS_Y])

CONTROL_DT = 0.02  # 50 Hz policy, 4 physics steps of 5 ms
DECIMATION = 4
STAND_TRUNK_Z = 0.125


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


SCENE_XML = os.path.join(RL, ip.MICRODUCK_XML)  # robot_groundcontact + floor
BALL_XML = os.path.join(RL, "src/mjlab_microduck/robot/microduck/ball.xml")  # the training ball


def add_ball(spec, pos=(0.3, 0.0)):
    """Add the ball of ball.xml (70 mm, 15 g hollow sphere, the one the kick policy was
    trained with) to a scene spec, with the same names (body 'ball', joint 'ball_free')."""
    ball_spec = mujoco.MjSpec.from_file(BALL_XML)
    src = ball_spec.body("ball")
    g0 = src.geoms[0]
    body = spec.worldbody.add_body(name="ball", pos=[pos[0], pos[1], ip.BALL_RADIUS])
    body.explicitinertial = True
    body.ipos = [0.0, 0.0, 0.0]  # centre of mass at the sphere centre (ball.xml: inertial pos 0 0 0)
    body.iquat = [1.0, 0.0, 0.0, 0.0]
    body.mass = src.mass
    body.inertia = src.inertia
    body.add_freejoint(name="ball_free")
    body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=g0.size,
                  rgba=g0.rgba, friction=g0.friction)
    print(f"Ball from ball.xml: mass={src.mass} kg radius={g0.size[0]} m friction={list(g0.friction)}")


def load_scene_with_ball(bam_model, timestep, vin_drop_gain, vin_min,
                         per_joint_motors=ip.BAM_PER_JOINT_MOTORS, integrator="implicitfast"):
    """Same as infer_policy.load_mujoco_with_bam, but builds the scene as scene.xml +
    ball.xml (scene_ball.xml, which infer_policy expects, is not in the repository)."""
    from bam.mujoco import MujocoController
    from mjlab_microduck import bam_servos

    spec = mujoco.MjSpec.from_file(SCENE_XML)
    add_ball(spec)
    targets = []
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if not tgt_name.startswith("passive_"):
            targets.append((act, tgt_name))
    joint_names = [j for _, j in targets]
    carrier, joint_models, motor_names = bam_servos.resolve_joint_models(
        joint_names, ip.BAM_MOTOR_NAME, ip.BAM_MODEL, per_joint_motors, default_model=bam_model)
    vin = bam_model.actuator.vin
    force_limit = max(vin * m.kt.value / m.R.value for m in joint_models)
    carrier.actuator.kp = bam_model.actuator.kp
    carrier.actuator.vin = vin
    carrier.actuator.max_current = bam_model.actuator.max_current
    names = []
    for act, tgt_name in targets:
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-force_limit, force_limit)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
        names.append(act.name)
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                joint.solref_friction = ip.BAM_STIFF_SOLREF_FRICTION
                joint.solimp_friction = ip.BAM_STIFF_SOLIMP_FRICTION
                break
    bam_servos.vectorize_parameters(carrier, joint_models)
    model = spec.compile()
    model.opt.timestep = timestep
    if integrator == "implicitfast":  # training: implicitfast, newton, 10 iterations, 20 line-search
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.iterations, model.opt.ls_iterations = 10, 20
    data = mujoco.MjData(model)
    bam_ctrl = MujocoController(carrier, names, model, data, vin_drop_gain=vin_drop_gain, vin_min=vin_min)
    print(f"BAM {ip.BAM_MODEL} actuators on {len(names)} joints: "
          f"{bam_servos.describe(joint_names, motor_names)} | vin={vin:.2f}V")
    return model, data, bam_ctrl, names


def min_mag(v, err, vmin, deadband):
    """Give small commands a minimum magnitude: the walking policy barely moves
    for tiny twist commands, so the last centimetres would never close."""
    if abs(err) > deadband and abs(v) < vmin:
        return math.copysign(vmin, err)
    return v


# ---------------------------------------------------------------------------
# Video output
# ---------------------------------------------------------------------------
class VideoWriter:
    """Stream RGB frames to an MP4: imageio(-ffmpeg) if installed, else an ffmpeg pipe,
    else mediapy (buffers all frames)."""

    def __init__(self, path, fps, width, height):
        self.path, self.fps = path, fps
        self._append = self._close = None
        try:
            import imageio.v2 as iio
            w = iio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)
            self._append, self._close = w.append_data, w.close
            self.kind = "imageio"
            return
        except Exception:
            pass
        try:
            p = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                 "-pix_fmt", "yuv420p", "-vcodec", "libx264", path],
                stdin=subprocess.PIPE)
            self._append = lambda f: p.stdin.write(np.ascontiguousarray(f).tobytes())
            self._close = lambda: (p.stdin.close(), p.wait())
            self.kind = "ffmpeg"
            return
        except Exception:
            pass
        import mediapy
        frames = []
        self._append = frames.append
        self._close = lambda: mediapy.write_video(path, frames, fps=fps)
        self.kind = "mediapy"

    def append(self, frame):
        self._append(frame)

    def close(self):
        self._close()


def add_geom(scn, gtype, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                        (np.eye(3) if mat is None else np.asarray(mat)).flatten().astype(np.float64),
                        np.asarray(rgba, dtype=np.float32))
    scn.ngeom += 1
    return g


def add_bar(scn, p0, p1, width, rgba):
    g = add_geom(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, [0, 0, 0], [0, 0, 0], rgba)
    if g is not None:
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64))


# ---------------------------------------------------------------------------
# Soccer simulation
# ---------------------------------------------------------------------------
class Soccer:
    def __init__(self, args):
        self.args = a = args
        np.random.seed(a.seed)
        self.rng = np.random.default_rng(a.seed)

        bam_model = ip.load_bam_model(ip.BAM_KP_FW, a.vin, 0.0)
        self.model, self.data, self.bam, _ = load_scene_with_ball(
            bam_model, 0.005, a.vin_drop_gain if a.vin_drop_gain > 0 else None, ip.BAM_VIN_MIN,
            integrator=a.integrator)
        m, d = self.model, self.data

        self.pi = pi = ip.PolicyInference(
            m, d, walking_onnx_path=a.walk, bam_ctrl=self.bam,
            use_projected_gravity=True, new_cmd_obs=True,
            kick_right_onnx_path=a.kick, kick_duration=a.kick_duration)
        self.walk_session = pi.walking_session
        self.kick_session = pi.behavior_sessions["kick_right"]
        print(f"\nLoading standup policy from: {a.standup}")
        self.standup_session = ort.InferenceSession(a.standup)
        if pi.ball_qpos_adr is None:
            raise SystemExit("scene has no ball (ball_free joint)")

        # Initial state: robot standing at the origin facing +x, ball and goal from args.
        adr = pi._trunk_qpos_adr
        d.qpos[adr:adr + 3] = [0.0, 0.0, STAND_TRUNK_Z]
        d.qpos[adr + 3:adr + 7] = [math.cos(a.yaw0 / 2), 0, 0, math.sin(a.yaw0 / 2)]
        for i, qi in enumerate(pi.joint_qpos_indices):
            d.qpos[qi] = pi.default_pose[i]
        pi.set_mouth(ip.MOUTH_CLOSED)
        mj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "mouth")
        if mj >= 0:
            d.qpos[m.jnt_qposadr[mj]] = pi.mouth_cmd
        b = pi.ball_qpos_adr
        d.qpos[b:b + 7] = [a.ball[0], a.ball[1], ip.BALL_RADIUS, 1, 0, 0, 0]
        d.qvel[pi.ball_qvel_adr:pi.ball_qvel_adr + 6] = 0.0
        self.bam.reset(d.qpos)
        pi.bam_delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG, seed=a.seed)
        pi.bam_delay.reset(pi.full_targets(pi.default_pose))
        pi.set_position_targets(pi.default_pose)
        mujoco.mj_forward(m, d)
        fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.trunk_qvel_adr = int(m.jnt_dofadr[fj])

        self.goal = np.array(a.goal[:2], dtype=float)
        self.goal_w = float(a.goal[2])
        self.aim = self.goal + np.array([0.2, 0.0])  # aim a little behind the goal line centre

        self.t = 0.0
        self.state = "START"
        self.t_state = 0.0
        self.timers = {"ok": 0.0, "fall": 0.0, "up": 0.0}
        self.kicks = self.falls = 0
        self.scored_t = None
        self.prev_ball_x = float(a.ball[0])
        self.events = []
        self.trace = []
        self.pushes = sorted(a.push_at or [])
        self.idle_t = 1.0
        self.pulse_left = 0.0
        self.pulse_cmd = (0.0, 0.0, 0.0)
        self.motion_hist = []
        self.retries = 0
        self.use("walk")
        self.set_cmd(0, 0, 0)

    # --- state helpers -----------------------------------------------------
    def log(self, event, **kw):
        e = {"t": round(self.t, 2), "event": event, **kw}
        self.events.append(e)
        print(f"[{self.t:6.2f}s] {event} " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    def go(self, state, **kw):
        self.log(f"{self.state}->{state}", **kw)
        self.state = state
        self.t_state = 0.0
        self.timers["ok"] = 0.0
        self.timers["up"] = 0.0

    def use(self, skill):
        pi = self.pi
        sess = {"walk": self.walk_session, "kick": self.kick_session, "standup": self.standup_session}[skill]
        pi.behavior_mode = None if skill == "walk" else ("kick_right" if skill == "kick" else "standup")
        pi.current_policy = "walking" if skill == "walk" else skill
        pi.ort_session = sess
        pi.input_name = sess.get_inputs()[0].name
        pi.output_name = sess.get_outputs()[0].name
        pi.vel_cmd = np.zeros(3, dtype=np.float32)
        pi._update_command()  # kick/standup: all-zero 13-D command, as in training
        self.skill = skill

    def set_cmd(self, vx, vy, wz):
        """Raw twist command to the walking policy (clipped to the trained range)."""
        a = self.args
        self.pi.vel_cmd = np.array([np.clip(vx, -a.vx_max, a.vx_max),
                                    np.clip(vy, -a.vy_max, a.vy_max),
                                    np.clip(wz, -a.wz_max, a.wz_max)], dtype=np.float32)
        self.pi._update_command()

    def stop(self):
        self.set_cmd(0, 0, 0)
        self.idle_t += CONTROL_DT
        self.pulse_left = 0.0
        self.motion_hist.clear()

    def drive(self, vx, vy, wz):
        """Walking command with a gait start-up pulse. Measured in this simulator: from a
        standstill the walking policy does not start stepping for |vx| < 0.3 m/s or
        |wz| < 1.0 rad/s, but once it steps it follows small commands. So after an idle
        period a short pulse (forward/backward if a translation is asked, else a turn)
        starts the gait, then the asked command takes over."""
        a = self.args
        if self.idle_t > 0.3 and self.pulse_left <= 0.0:
            self.pulse_left = a.pulse_time
            if abs(vx) >= abs(wz) * 0.1:
                self.pulse_cmd = (math.copysign(a.pulse_vx, vx), 0.0, wz)
            else:
                self.pulse_cmd = (0.0, 0.0, math.copysign(a.pulse_wz, wz))
        self.idle_t = 0.0
        # Stall watchdog: a non-trivial command but no motion for STALL_T -> pulse again.
        pose = self.robot_pose()
        self.motion_hist.append((self.t, pose[0].copy(), pose[1]))
        while self.motion_hist and self.t - self.motion_hist[0][0] > a.stall_time:
            self.motion_hist.pop(0)
        t0, p0, y0 = self.motion_hist[0]
        if self.t - t0 >= a.stall_time * 0.95 and self.pulse_left <= 0.0 \
                and np.linalg.norm(pose[0] - p0) < 0.01 and abs(wrap(pose[1] - y0)) < 0.05:
            self.log("restart_gait")
            self.motion_hist.clear()
            self.pulse_left = a.pulse_time
            self.pulse_cmd = (math.copysign(a.pulse_vx, vx), 0.0, wz) if abs(vx) >= 0.04 \
                else (0.0, 0.0, math.copysign(a.pulse_wz, wz if wz != 0 else 1.0))
        if self.pulse_left > 0.0:
            self.pulse_left -= CONTROL_DT
            self.set_cmd(*self.pulse_cmd)
            if self.pulse_left <= 0.0:
                self.pulse_left = -1.0  # pulse done; no new pulse until the next idle period
            return
        self.set_cmd(vx, vy, wz)

    def turn_cmd(self, err, gain, wmin, deadband):
        """Yaw-rate command: proportional, with a minimum magnitude outside a deadband
        (the walking policy barely turns for |wz| < 0.3 rad/s)."""
        if abs(err) < deadband:
            return 0.0
        w = gain * err
        return math.copysign(max(abs(w), wmin), err)

    def robot_pose(self):
        adr = self.pi._trunk_qpos_adr
        q = self.data.qpos
        qw, qx, qy, qz = q[adr + 3:adr + 7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return np.array([q[adr], q[adr + 1]]), yaw, float(q[adr + 2])

    def ball(self):
        b, v = self.pi.ball_qpos_adr, self.pi.ball_qvel_adr
        return self.data.qpos[b:b + 2].copy(), self.data.qvel[v:v + 2].copy()

    def tilt_deg(self):
        g = self.pi.get_projected_gravity()
        return math.degrees(math.acos(float(np.clip(-g[2], -1.0, 1.0))))

    def kick_targets(self, b):
        """Kick geometry for the ball at b.
        th_goal: direction ball -> aim point. The kick policy sends the ball about
        KICK_YAW_BIAS to the right of the robot's heading (measured), so the robot faces
        th = th_goal + bias. T: robot position putting the ball at KICK_OFFSET in its frame."""
        th_goal = math.atan2(self.aim[1] - b[1], self.aim[0] - b[0])
        th = th_goal + math.radians(self.args.kick_yaw_bias)
        R = rot(th)
        return th, b - R @ KICK_OFFSET, R

    def ball_err(self, p, yaw, b, th):
        """Ball position error vs the kick spot, in the robot frame, and heading error."""
        bb = rot(yaw).T @ (b - p) - KICK_OFFSET
        return bb, wrap(th - yaw)

    # --- one control step ----------------------------------------------------
    def control(self):
        a = self.args
        dt = CONTROL_DT
        p, yaw, z = self.robot_pose()
        b, bv = self.ball()
        tilt = self.tilt_deg()
        self.t_state += dt

        # Goal check: ball crossed the goal line between the posts.
        if self.scored_t is None and self.prev_ball_x < self.goal[0] <= b[0] \
                and abs(b[1] - self.goal[1]) <= self.goal_w / 2:
            self.scored_t = self.t
            self.log("GOAL", kicks=self.kicks, falls=self.falls)
        self.prev_ball_x = float(b[0])

        # Fall detection (every state but STANDUP).
        if self.state != "STANDUP":
            self.timers["fall"] = self.timers["fall"] + dt if tilt > a.fall_tilt else 0.0
            if self.timers["fall"] >= 0.2:
                self.falls += 1
                self.timers["fall"] = 0.0
                self.use("standup")
                self.go("STANDUP", tilt=round(tilt), z=round(z, 3))
                return

        s = self.state
        if s == "START":
            self.stop()
            if self.t_state >= 1.0:
                self.go("APPROACH")

        elif s == "APPROACH":
            # Walk to a point PRE_DIST behind the kick spot, around the ball if needed.
            if self.scored_t is not None:
                self.go("GOAL")
                return
            th, T, R = self.kick_targets(b)
            kf = R.T @ (p - b)  # robot position in the kick frame (x: kick direction)
            if np.linalg.norm(p - b) < a.too_close and self.t_state < 0.1:
                self.go("BACKOFF", reason="too_close")
                return
            if kf[0] > -0.12:
                side = 1.0 if kf[1] >= 0 else -1.0
                wp, final = b + R @ np.array([-0.18, side * 0.30]), False
            else:
                wp, final = T - R @ np.array([a.pre_dist, 0.0]), True
            dvec = wp - p
            dist = float(np.linalg.norm(dvec))
            if final and dist < a.wp_tol:
                self.go("LINEUP")
                return
            e = wrap(math.atan2(dvec[1], dvec[0]) - yaw)
            if abs(e) > 0.6:  # turn (almost) in place
                self.drive(0.05, 0.0, math.copysign(1.0, e))
            else:
                vx = float(np.clip(0.8 * dist, 0.12, a.vx_max))
                self.drive(vx, 0.0, self.turn_cmd(e, 2.0, 0.3, 0.05))

        elif s == "LINEUP":
            # Turn to the kick heading behind the ball.
            th, T, R = self.kick_targets(b)
            eth = wrap(th - yaw)
            if np.linalg.norm(T - p) > a.pre_dist + 0.15:
                self.go("APPROACH", reason="off_track")
                return
            if abs(eth) < math.radians(a.lineup_tol):
                self.go("FINAL", yaw_err_deg=round(math.degrees(eth), 1))
                return
            self.drive(0.03, 0.0, math.copysign(max(0.5, min(0.8, 1.5 * abs(eth))), eth))

        elif s == "FINAL":
            # Walk slowly along the kick line (pure pursuit on the line through T with
            # heading th) and stop when the ball is at the kick spot in front of the foot.
            th, T, R = self.kick_targets(b)
            u, w = R.T @ (p - T)  # u < 0: behind the kick spot; w: lateral offset
            bb, eth = self.ball_err(p, yaw, b, th)
            if bb[0] <= a.stop_lead:
                self.stop()
                self.go("SETTLE", err_mm=[round(1000 * bb[0]), round(1000 * bb[1])],
                        yaw_err_deg=round(math.degrees(eth), 1))
                return
            if u > 0.03 or abs(w) > 0.08 or abs(eth) > math.radians(35):
                self.go("BACKOFF", reason="off_line", u=round(u, 3), w=round(w, 3))
                return
            heading_des = th - math.atan2(a.k_line * w, a.lookahead)
            e = wrap(heading_des - yaw)
            vx = float(np.clip(0.8 * (-u), a.final_vmin, a.final_vmax))
            self.drive(vx, 0.0, self.turn_cmd(e, 2.5, 0.3, math.radians(2)))

        elif s == "SETTLE":
            self.stop()
            if self.t_state >= a.settle_time:
                th, _, _ = self.kick_targets(b)
                bb, eth = self.ball_err(p, yaw, b, th)
                ok = abs(bb[0]) < a.tol_kick and abs(bb[1]) < a.tol_kick and abs(eth) < math.radians(a.yaw_tol_kick)
                if ok or self.retries >= a.max_retries:
                    self.kicks += 1
                    self.retries = 0
                    self.kick_ball0 = b.copy()
                    self.use("kick")
                    self.go("KICK", n=self.kicks, err_mm=[round(1000 * bb[0]), round(1000 * bb[1])],
                            yaw_err_deg=round(math.degrees(eth), 1), forced=not ok)
                else:
                    self.retries += 1
                    self.go("BACKOFF", reason="misaligned", err_mm=[round(1000 * bb[0]), round(1000 * bb[1])],
                            yaw_err_deg=round(math.degrees(eth), 1))

        elif s == "BACKOFF":
            # Step back from the ball, then approach again.
            if self.t_state < a.backoff_time:
                self.drive(-0.3, 0.0, 0.0)
            else:
                self.go("APPROACH")

        elif s == "KICK":
            if self.t_state >= a.kick_duration:
                self.use("walk")
                self.stop()
                self.go("WATCH")
            else:
                self.idle_t = 0.0

        elif s == "WATCH":
            self.stop()
            speed = float(np.linalg.norm(bv))
            if (speed < 0.03 and self.t_state > 1.0) or self.t_state > a.watch_max:
                moved = float(np.linalg.norm(b - self.kick_ball0))
                self.log("ball_stopped", moved_m=round(moved, 2), ball=[round(float(b[0]), 2), round(float(b[1]), 2)])
                if self.scored_t is not None:
                    self.go("GOAL")
                elif np.linalg.norm(p - b) < 0.35:  # missed / short kick: step back first
                    self.go("BACKOFF", reason="ball_near")
                else:
                    self.go("APPROACH")

        elif s == "STANDUP":
            self.idle_t = 0.0
            up = tilt < a.stand_tilt and z > a.stand_z
            self.timers["up"] = self.timers["up"] + dt if up else 0.0
            if self.timers["up"] >= 1.0:
                self.use("walk")
                self.stop()
                self.go("RECOVER", took_s=round(self.t_state, 1))

        elif s == "RECOVER":
            self.stop()
            if self.t_state >= 1.0:
                self.go("GOAL" if self.scored_t is not None else "APPROACH")

        elif s == "GOAL":
            self.stop()

    def physics(self):
        m, d, pi = self.model, self.data, self.pi
        for _ in range(DECIMATION):
            if pi.bam_delay is not None:
                pi.bam_delay.apply(self.bam)
            self.bam.update()
            mujoco.mj_step(m, d)

    def push(self):
        ang = float(self.rng.uniform(0, 2 * math.pi))
        v = self.args.push_speed
        self.data.qvel[self.trunk_qvel_adr + 0] = v * math.cos(ang)
        self.data.qvel[self.trunk_qvel_adr + 1] = v * math.sin(ang)
        self.log("PUSH", speed=v, angle_deg=round(math.degrees(ang)))

    def done(self):
        if self.scored_t is not None and self.t - self.scored_t >= self.args.goal_hold \
                and self.state in ("GOAL", "WATCH", "RECOVER"):
            return "goal"
        if self.t >= self.args.seconds:
            return "timeout"
        if self.state == "STANDUP" and self.t_state >= self.args.standup_timeout:
            return "standup_failed"
        b, _ = self.ball()
        if np.linalg.norm(b) > self.args.field_radius:
            return "ball_out"
        return None

    # --- rendering -------------------------------------------------------------
    def draw_overlay(self, scn):
        gx, gy = self.goal
        hw, h = self.goal_w / 2, 0.15
        white, green = (1, 1, 1, 1), (0.1, 0.8, 0.2, 0.6)
        for sy in (-hw, hw):
            add_bar(scn, [gx, gy + sy, 0.0], [gx, gy + sy, h], 0.008, white)
        add_bar(scn, [gx, gy - hw, h], [gx, gy + hw, h], 0.008, white)
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [0.004, hw, 0.0008], [gx, gy, 0.0008], white)
        if self.args.debug_viz and self.state in ("APPROACH", "LINEUP", "FINAL", "SETTLE"):
            b, _ = self.ball()
            th, T, _ = self.kick_targets(b)
            add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, 0.001, 0], [T[0], T[1], 0.001], green)
            add_bar(scn, [b[0], b[1], 0.002],
                    [b[0] + 0.3 * math.cos(th), b[1] + 0.3 * math.sin(th), 0.002], 0.003, green)

    def caption(self):
        txt = f"t={self.t:5.1f}s  {self.state:<8s} skill={self.skill:<7s} kicks={self.kicks} falls={self.falls}"
        if self.scored_t is not None:
            txt += "   GOAL!"
        return txt

    def run(self):
        a = self.args
        renderer = writer = cam = draw = font = None
        if a.video:
            renderer = mujoco.Renderer(self.model, height=a.height, width=a.width)
            writer = VideoWriter(a.video, a.fps, a.width, a.height)
            print(f"Video: {a.video} ({a.width}x{a.height} @ {a.fps} fps, {writer.kind})")
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.azimuth, cam.elevation = a.cam_azimuth, a.cam_elevation
            try:
                from PIL import Image, ImageDraw
                draw = (Image, ImageDraw)
            except Exception:
                draw = None
        render_every = max(1, round(1.0 / (CONTROL_DT * a.fps)))
        look, dist = None, None
        step = 0
        t0 = time.time()
        reason = None
        while reason is None:
            while self.pushes and self.t >= self.pushes[0]:
                self.pushes.pop(0)
                self.push()
            self.control()
            action = self.pi.infer()
            self.pi.apply_action(action)
            self.physics()
            self.t += CONTROL_DT
            step += 1
            if step % 5 == 0:
                p, yaw, z = self.robot_pose()
                b, _ = self.ball()
                self.trace.append([round(self.t, 2), self.state, round(p[0], 3), round(p[1], 3),
                                   round(yaw, 3), round(z, 3), round(b[0], 3), round(b[1], 3)])
            if renderer is not None and step % render_every == 0:
                p, _, _ = self.robot_pose()
                b, _ = self.ball()
                if a.camera == "overview":
                    pts = np.array([p, b, self.goal, [0.0, 0.0]])
                    tgt = pts.mean(axis=0)
                    dd = max(1.0, 1.3 * float(np.ptp(pts, axis=0).max()) + 0.4)
                else:
                    tgt = 0.5 * (p + b)
                    dd = float(np.clip(0.7 + 0.8 * np.linalg.norm(p - b), 0.8, 2.2))
                look = tgt if look is None else 0.9 * look + 0.1 * tgt
                dist = dd if dist is None else 0.95 * dist + 0.05 * dd
                cam.lookat[:] = [look[0], look[1], 0.06]
                cam.distance = dist
                renderer.update_scene(self.data, camera=cam)
                self.draw_overlay(renderer.scene)
                frame = renderer.render()
                if draw is not None:
                    Image, ImageDraw = draw
                    img = Image.fromarray(frame)
                    ImageDraw.Draw(img).text((8, 6), self.caption(), fill=(0, 0, 0))
                    frame = np.asarray(img)
                writer.append(frame)
            if step % 250 == 0:
                print(f"  sim {self.t:6.1f}s  wall {time.time() - t0:6.1f}s  state={self.state}", flush=True)
            reason = self.done()
        if writer is not None:
            writer.close()
        self.log("END", reason=reason)
        summary = {
            "result": reason, "scored": self.scored_t is not None,
            "time_to_goal_s": None if self.scored_t is None else round(self.scored_t, 2),
            "kicks": self.kicks, "falls": self.falls, "sim_time_s": round(self.t, 2),
            "wall_time_s": round(time.time() - t0, 1),
            "params": {k: v for k, v in vars(a).items()},
            "events": self.events, "trace_cols": ["t", "state", "x", "y", "yaw", "z", "ball_x", "ball_y"],
            "trace": self.trace,
        }
        if a.log:
            with open(a.log, "w") as f:
                json.dump(summary, f, ensure_ascii=False, indent=1)
            print(f"Log: {a.log}")
        print(json.dumps({k: summary[k] for k in ("result", "scored", "time_to_goal_s", "kicks",
                                                    "falls", "sim_time_s", "wall_time_s")}))
        return summary


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walk", default=DEFAULT_WALK)
    ap.add_argument("--kick", default=DEFAULT_KICK)
    ap.add_argument("--standup", default=DEFAULT_STANDUP)
    ap.add_argument("--ball", type=float, nargs=2, default=[0.6, 0.2], metavar=("X", "Y"))
    ap.add_argument("--goal", type=float, nargs=3, default=[2.0, 0.0, 0.5], metavar=("X", "Y", "WIDTH"),
                    help="goal line at x=X, centred at Y (the ball scores crossing it in +x)")
    ap.add_argument("--yaw0", type=float, default=0.0, help="initial robot heading [rad]")
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--goal-hold", type=float, default=3.0, help="seconds to keep filming after a goal")
    ap.add_argument("--field-radius", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--push-at", type=float, nargs="*", help="sim times [s] of hard pushes (fall test)")
    ap.add_argument("--push-speed", type=float, default=1.5, help="trunk xy speed set by a push [m/s]")
    # walking limits / gains
    ap.add_argument("--vx-max", type=float, default=0.3)
    ap.add_argument("--vy-max", type=float, default=0.3)
    ap.add_argument("--wz-max", type=float, default=1.0)
    ap.add_argument("--pulse-vx", type=float, default=0.35, help="gait start-up pulse, forward/backward [m/s]")
    ap.add_argument("--pulse-wz", type=float, default=1.0, help="gait start-up pulse, turn [rad/s]")
    ap.add_argument("--pulse-time", type=float, default=0.4)
    ap.add_argument("--stall-time", type=float, default=1.5, help="no motion this long while driving -> new pulse [s]")
    ap.add_argument("--pre-dist", type=float, default=0.22, help="line-up point this far behind the kick spot [m]")
    ap.add_argument("--wp-tol", type=float, default=0.06)
    ap.add_argument("--lineup-tol", type=float, default=6.0, help="heading tolerance before the final walk-in [deg]")
    ap.add_argument("--k-line", type=float, default=1.0)
    ap.add_argument("--lookahead", type=float, default=0.10)
    ap.add_argument("--final-vmin", type=float, default=0.08)
    ap.add_argument("--final-vmax", type=float, default=0.15)
    ap.add_argument("--stop-lead", type=float, default=0.012,
                    help="stop when the ball is this close [m] to the kick spot (the walk coasts a little)")
    # kick
    ap.add_argument("--kick-yaw-bias", type=float, default=12.0,
                    help="the kick sends the ball this many degrees right of the heading (measured): face left by it")
    ap.add_argument("--tol-kick", type=float, default=0.015, help="ball position tolerance to kick [m]")
    ap.add_argument("--yaw-tol-kick", type=float, default=10.0)
    ap.add_argument("--max-retries", type=int, default=3, help="kick anyway after this many failed line-ups")
    ap.add_argument("--settle-time", type=float, default=1.5)
    ap.add_argument("--too-close", type=float, default=0.15, help="back off first if this close to the ball [m]")
    ap.add_argument("--backoff-time", type=float, default=1.2)
    ap.add_argument("--kick-duration", type=float, default=3.5)
    ap.add_argument("--watch-max", type=float, default=8.0)
    ap.add_argument("--fall-tilt", type=float, default=55.0)
    ap.add_argument("--stand-z", type=float, default=0.105, help="trunk height counted as standing [m]")
    ap.add_argument("--stand-tilt", type=float, default=20.0, help="trunk tilt counted as standing [deg]")
    ap.add_argument("--standup-timeout", type=float, default=20.0, help="give up (end the run) after this long in STANDUP [s]")
    # physics
    ap.add_argument("--integrator", choices=("implicitfast", "euler"), default="implicitfast")
    # actuator
    ap.add_argument("--vin", type=float, default=7.4)
    ap.add_argument("--vin-drop-gain", type=float, default=0.1)
    # output
    ap.add_argument("--video", default=None, help="MP4 path (omit for no video: much faster)")
    ap.add_argument("--log", default=None, help="JSON log path")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera", choices=("follow", "overview"), default="follow")
    ap.add_argument("--cam-azimuth", type=float, default=120.0)
    ap.add_argument("--cam-elevation", type=float, default=-25.0)
    ap.add_argument("--debug-viz", action="store_true", help="draw the kick spot and kick direction")
    return ap


if __name__ == "__main__":
    Soccer(build_parser().parse_args()).run()

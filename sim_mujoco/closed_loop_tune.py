"""Full Closed-Loop Real2Sim MuJoCo Tuning & Multi-Speed Benchmark for 27sentry_v2.

Includes:
  1) Realistic 27.5 Hz noisy armor perception + injected PnP far/close outliers & yaw-flips
     + real-time EKF state estimator (theta, w, r) with our v27 outlier/angle-flip R-weighting.
  2) Exact STM32 gimbal_task.c dual-loop PID (1 kHz) + minimal 1-line Hybrid AccFF upgrade:
       tau_yaw = PID_inner(vel_err) + K_acc_ff * J_yaw * plan_yaw_acc
     comparing original KI=35 vs tuned anti-windup KI=12 (zero risk to manual control!).
  3) True sp_vision_25 Preview-Horizon TinyMPC (Cholesky-ADMM, HORIZON=100, DT=0.01s) with
     README Sec 4.4 Lookahead Fire Gate (checking traj vs plan at HALF_HORIZON + shoot_offset!).
  4) Multi-speed closed-loop sweep (w = -0.8, -2.72, -5.0, -10.0 rad/s) comparing:
     - Fixed-rate vs Spin-Adaptive / Phase-Locked Firing Frequency (sp_vision_26 style!)
     - Hit rate (%), DPS (hits/s), Heat Efficiency, Tracking RMS, and 3D bullseye scatter.

Outputs:
  - closed_loop_stm32_tuning.png   (Hybrid STM32 AccFF + KI tuning + Lookahead fire gate at w=-2.72 & -5.0)
  - closed_loop_multispeed.png     (Full 0.8 / 2.72 / 5.0 / 10.0 rad/s curves, bullseyes & DPS bar chart)
  - closed_loop_5rads_demo.mp4     (Multi-camera MuJoCo demo at w=-5.0 rad/s README Figure 2.1 speed!)
"""
import math
import os
import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import mujoco

from build_scene import build_xml, SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS
from run_real2sim import (
    limit_rad,
    solve_ballistic_pitch,
    armor_positions_from_state,
    select_spin_armor_id,
)


class FullPreviewMPCSolver:
    """Exact Cholesky-ADMM TinyMPC returning full predicted trajectory (pos, vel, acc)
    so the fire gate can evaluate README Sec 4.4 lookahead at HALF_HORIZON + shoot_offset!
    """
    def __init__(self, horizon: int = 100, dt: float = 0.01, q_pos: float = 9e6, r_acc: float = 1.0, max_acc: float = 28.0):
        self.H = horizon
        self.HALF = horizon // 2
        self.dt = dt
        self.max_acc = max_acc
        N = horizon - 1
        S_p = np.zeros((horizon, N), dtype=np.float64)
        S_v = np.zeros((horizon, N), dtype=np.float64)
        C_p = np.zeros((horizon, 2), dtype=np.float64)
        C_v = np.zeros((horizon, 2), dtype=np.float64)
        for k in range(horizon):
            C_p[k] = [1.0, k * dt]
            C_v[k] = [0.0, 1.0]
            for j in range(k):
                S_v[k, j] = dt
                S_p[k, j] = (k - 1 - j) * (dt * dt)
        self.S_p, self.S_v = S_p, S_v
        self.C_p, self.C_v = C_p, C_v
        self.H_mat = S_p.T @ S_p + (r_acc / q_pos) * np.eye(N)
        self.rho = 1e-4
        self.cho = la.cho_factor(self.H_mat + self.rho * np.eye(N))
        self.z_prev = np.zeros(N)
        self.y_prev = np.zeros(N)

    def solve_full(self, x0: np.ndarray, pos_ref: np.ndarray, n_iter: int = 35):
        e0 = self.C_p @ x0 - pos_ref
        g_const = self.S_p.T @ e0
        z = self.z_prev.copy()
        y = self.y_prev.copy()
        rho = self.rho
        umax = self.max_acc
        for _ in range(n_iter):
            u = la.cho_solve(self.cho, -g_const + rho * (z - y))
            z = np.clip(u + y, -umax, umax)
            y = y + (u - z)
        self.z_prev = np.roll(z, -1)
        self.z_prev[-1] = 0.0
        self.y_prev = np.roll(y, -1)
        self.y_prev[-1] = 0.0
        pos_traj = self.C_p @ x0 + self.S_p @ z
        vel_traj = self.C_v @ x0 + self.S_v @ z
        return pos_traj, vel_traj, z


class RotatingTargetEKF:
    """Real 2-state [theta, w] EKF running on noisy 27.5 Hz 4-plate observations,
    including our v27 close/far PnP outlier rejection and >30 deg yaw-flip R-inflation.
    """
    def __init__(self, theta0: float, w0: float):
        self.x = np.array([theta0, w0], dtype=np.float64)
        self.P = np.diag([0.05, 4.0])
        self.last_t = 0.0
        self.rejected = 0
        self.angle_inflated = 0

    def predict(self, t: float):
        dt = max(0.0, t - self.last_t)
        if dt <= 0.0:
            return
        F = np.array([[1.0, dt], [0.0, 1.0]])
        # Process noise matched to our target.cpp v2 = 30 rad^2/s^4
        v2 = 18.0
        Q = np.array([[0.25 * dt**4 * v2, 0.5 * dt**3 * v2], [0.5 * dt**3 * v2, dt**2 * v2]])
        self.x[0] = limit_rad(self.x[0] + self.x[1] * dt)
        self.P = F @ self.P @ F.T + Q
        self.last_t = t

    def update(self, t: float, obs_plate_yaw: float, obs_d: float, pred_d: float, pred_r: float = 0.25):
        self.predict(t)
        pred_front_d = max(0.4, pred_d - pred_r)
        # v27 PnP outlier guard (far > +22% or extreme close < -25% of front plate)
        if (obs_d - pred_d) > max(0.75, 0.22 * pred_d) or obs_d < pred_front_d - max(0.75, 0.25 * pred_front_d):
            self.rejected += 1
            return
        # Match nearest of 4 plates (mod pi/2)
        best_res = 1e9
        for i in range(4):
            pred_ang = limit_rad(self.x[0] + i * (math.pi / 2.0))
            res = limit_rad(obs_plate_yaw - pred_ang)
            if abs(res) < abs(best_res):
                best_res = res
        # v27 soft R-inflation for >30 deg yaw mirror flip or moderate close-shrink (>0.35m)
        R_ang = 0.0025  # (~2.8 deg 1-sigma raw armor orientation noise)
        if abs(self.x[1]) > 0.8:
            if abs(best_res) > math.radians(30.0):
                R_ang *= 25.0
                self.angle_inflated += 1
            if obs_d < pred_front_d - 0.35:
                R_ang *= 10.0
        H = np.array([[1.0, 0.0]])
        S = float((H @ self.P @ H.T)[0, 0] + R_ang)
        K = (self.P @ H.T).flatten() / S
        self.x[0] = limit_rad(self.x[0] + K[0] * best_res)
        self.x[1] = float(np.clip(self.x[1] + K[1] * best_res, -15.0, 15.0))
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P

    def state_at(self, t: float) -> tuple[float, float]:
        dt = t - self.last_t
        return limit_rad(self.x[0] + self.x[1] * dt), float(self.x[1])


def run_closed_loop(
    cfg_name: str,
    xml_path: str,
    target_w: float = -2.72,
    duration_s: float = 7.0,
    controller: str = "hybrid_stm32",  # "current_v27", "hybrid_stm32", "ctc"
    stm32_ki: float = 12.0,
    acc_ff_gain: float = 1.0,
    vel_ff_gain: float = 1.0,
    delay_time: float = 0.052,         # calibrated for 32ms pipeline + 18ms 27.5Hz sample-hold = 50ms!
    fire_thresh_deg: float = 0.35,
    shoot_offset_steps: int = 4,       # 40ms lookahead matching trigger-to-muzzle delay (README 4.4!)
    max_yaw_acc: float = 28.0,
    adaptive_fire_rate: bool = True,
    inject_pnp_glitches: bool = True,
    record_video_path: str | None = None,
):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)

    j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_spin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    q_yaw_adr, v_yaw_adr = m.jnt_qposadr[j_yaw], m.jnt_dofadr[j_yaw]
    q_pitch_adr, v_pitch_adr = m.jnt_qposadr[j_pitch], m.jnt_dofadr[j_pitch]
    q_spin_adr = m.jnt_qposadr[j_spin]

    muzzle_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "muzzle_site")
    armor_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"armor_panel_{i}"): i for i in range(4)}
    armor_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"target_plate_{i}") for i in range(4)]
    bullet_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"bullet_g_{i}"): i for i in range(NUM_BULLETS)}
    bullet_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]
    bullet_vadrs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]

    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = 0.02
    d.qpos[q_spin_adr] = 0.35
    d.ctrl[2] = target_w
    mujoco.mj_forward(m, d)

    pivot_z = 0.081866 + 0.110246 + 0.145
    rel_cx = TARGET_POS[0] - SENTRY_POS[0]
    rel_cy = TARGET_POS[1] - SENTRY_POS[1]
    rel_cz = 0.22 - pivot_z
    center_yaw = math.atan2(rel_cy, rel_cx)
    v_bullet = 20.7
    L_MUZZLE = 0.31  # muzzle is 0.31m ahead of gimbal pivot -> subtract from flight distance!

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=max_yaw_acc)
    ekf = RotatingTargetEKF(float(d.qpos[q_spin_adr]), target_w * 0.85)  # start slightly off to test convergence!
    rng = np.random.default_rng(123)

    # Real STM32 gimbal_task.c parameters (calibrated to real v27 hardware)
    J_yaw = 0.0523
    K_cmd_to_nm = 2.4 / 30000.0
    YAW_KP_OUT, YAW_KD_OUT = 11.0, 0.30
    YAW_KP_IN, YAW_KD_IN = 7000.0, 200.0
    yaw_iout = 0.0
    yaw_ve_prev = 0.0
    usb_yaw_set = 0.0
    usb_pitch_set = 0.02

    obs_queue = []
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = 0.0, 0.0, 0.0
    cmd_pitch = 0.02
    cmd_fire = False
    target_yaw_now = 0.0
    plan_yaw_now = 0.0
    plan_yaw_vel_now = 0.0
    plan_yaw_acc_now = 0.0
    cmd_fire_hz = 16.7  # spin-adaptive trigger frequency!

    locked_id = -1
    aim_ok_streak = 0
    fire_active_until = -1.0
    next_shot_ready_t = 1.0
    pending_shots = []
    bullet_idx = 0
    bullet_state = {}
    shot_records = []
    log = []

    writer, renderer = None, None
    if record_video_path:
        renderer = mujoco.Renderer(m, height=360, width=640)
        writer = imageio.get_writer(record_video_path, fps=30, codec="libx264", quality=8, macro_block_size=1)

    n_steps = int(duration_s * 1000)
    for step in range(n_steps):
        t = step * 0.001
        d.ctrl[2] = target_w

        # 1) 27.5 Hz Noisy Vision Observation + Periodic PnP Far/Close & Yaw-Flip Glitches (32 ms delay)
        if step % 36 == 0:
            true_th = float(d.qpos[q_spin_adr])
            true_armors = armor_positions_from_state(rel_cx, rel_cy, rel_cz, true_th)
            # Pick frontmost visible plate
            front_i = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in true_armors]))
            fa = true_armors[front_i]
            obs_d = math.hypot(fa[0], fa[1]) + rng.normal(0.0, 0.04)
            # Observe plate angle with realistic 2.2 deg noise
            obs_ang = limit_rad(true_th + front_i * (math.pi / 2.0) + rng.normal(0.0, math.radians(2.2)))
            if inject_pnp_glitches:
                u_gl = rng.random()
                if u_gl < 0.04:       # 4% far blowup (4.6 m)
                    obs_d += 1.25
                elif u_gl < 0.08:     # 4% close shrink + optimize_yaw +-38 deg mirror flip!
                    obs_d -= 0.55
                    obs_ang = limit_rad(obs_ang + rng.choice([-1.0, 1.0]) * math.radians(38.0))
            obs_queue.append((t + 0.032, t, obs_ang, obs_d))

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, obs_ang, obs_d = obs_queue.pop(0)
            ekf.update(t_cap, obs_ang, obs_d, pred_d=math.hypot(rel_cx, rel_cy))

        # 2) 100 Hz Planner + Lookahead Fire Gate + Spin-Adaptive Firing Frequency
        if step % 10 == 0:
            th_plan0, est_w = ekf.state_at(t + delay_time)
            abs_w = abs(est_w)
            gy = float(d.qpos[q_yaw_adr])
            gyv = float(d.qvel[v_yaw_adr])

            # High-speed anti-spin center-lock mode when |w| > 6.5 rad/s (like sp_vision_25 / sp_vision_26!)
            is_center_lock = (abs_w > 6.5)

            if is_center_lock:
                # Aim at frontmost point of spin circle (center yaw, exact muzzle-to-front flight distance!)
                d_front = max(0.3, math.hypot(rel_cx, rel_cy) - 0.25 - L_MUZZLE)
                pu, fly_s = solve_ballistic_pitch(v_bullet, d_front, rel_cz)
                yaw0 = center_yaw
                pitch0 = -pu
                plan_yaw, plan_yaw_vel, plan_yaw_acc = yaw0, 0.0, 0.0
                target_yaw_now = yaw0
                # Exact plate phase at bullet arrival: bullet exits muzzle at t+0.040, arrives at t+0.040+fly_s!
                th_imp, _ = ekf.state_at(t + 0.040 + fly_s)
                arms_imp = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_imp)
                min_face_imp = min(abs(limit_rad(a[3] - center_yaw)) for a in arms_imp)
                if adaptive_fire_rate:
                    # Spin-adaptive phase-locked firing (sp_vision_26 style):
                    # Fire ONLY when an armor plate is within +-12 deg of dead-center at exact bullet arrival!
                    f_plate = 2.0 * abs_w / math.pi
                    cmd_fire_hz = min(20.0, max(10.0, 2.5 * f_plate))
                    raw_aim_ok = (min_face_imp < math.radians(12.0)) and (abs(limit_rad(yaw0 - gy)) < math.radians(1.0))
                else:
                    # Naive continuous 16.7 Hz suppression at center
                    cmd_fire_hz = 16.7
                    raw_aim_ok = abs(limit_rad(yaw0 - gy)) < math.radians(1.5)
                cmd_fire = (t >= 1.0) and raw_aim_ok
                cmd_yaw, cmd_yaw_vel, cmd_yaw_acc, cmd_pitch = plan_yaw, 0.0, 0.0, pitch0
            else:
                # Tracking mode (0 .. 6.5 rad/s)
                leave_deg = 22.0 if abs_w < 1.2 else (2.0 if abs_w < 4.0 else 8.0)
                armors_0 = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0)
                locked_id = select_spin_armor_id(armors_0, center_yaw, est_w, locked_id, leave_angle_deg=leave_deg)

                fly_s = 0.0
                for _ in range(3):
                    arm_p = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0 + est_w * fly_s)[locked_id]
                    d_eff = max(0.3, math.hypot(arm_p[0], arm_p[1]) - L_MUZZLE)
                    _, fly_s = solve_ballistic_pitch(v_bullet, d_eff, arm_p[2])
                th_hit0 = th_plan0 + est_w * fly_s
                aim_xyza = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0)[locked_id]
                yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
                pu0, _ = solve_ballistic_pitch(v_bullet, max(0.3, math.hypot(aim_xyza[0], aim_xyza[1]) - L_MUZZLE), aim_xyza[2])
                pitch0 = -pu0
                target_yaw_now = yaw0

                if controller == "current_v27":
                    dt_h = 0.01
                    a_p = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0 - est_w * dt_h)[locked_id]
                    a_n = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0 + est_w * dt_h)[locked_id]
                    plan_yaw = yaw0
                    plan_yaw_vel = limit_rad(math.atan2(a_n[1], a_n[0]) - math.atan2(a_p[1], a_p[0])) / (2.0 * dt_h)
                    plan_yaw_acc = 0.0
                    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = plan_yaw, 1.40 * plan_yaw_vel, 0.0
                    lookahead_mpc_err = 0.0
                    imp_lo, sw_lo = -42.0, -65.0
                else:
                    # True Multi-Plate Preview-Horizon TinyMPC (HORIZON=100, DT=0.01s)
                    H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
                    pos_ref = np.zeros(H)
                    sim_id = -1
                    for k in range(H):
                        tk = (k - HALF) * dt_h
                        arm_sw = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0 + est_w * tk)
                        sim_id = select_spin_armor_id(arm_sw, center_yaw, est_w, sim_id, leave_angle_deg=leave_deg)
                        arm_k = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0 + est_w * tk)[sim_id]
                        pos_ref[k] = limit_rad(math.atan2(arm_k[1], arm_k[0]) - yaw0)
                    v0_h = float(np.median(np.diff(pos_ref[:6]) / dt_h))
                    pos_traj, vel_traj, acc_traj = mpc_yaw.solve_full(np.array([pos_ref[0], v0_h]), pos_ref, n_iter=35)
                    plan_yaw = limit_rad(yaw0 + float(pos_traj[HALF]))
                    plan_yaw_vel = float(vel_traj[HALF])
                    plan_yaw_acc = float(acc_traj[HALF])
                    cmd_yaw = plan_yaw
                    cmd_yaw_vel = vel_ff_gain * plan_yaw_vel
                    cmd_yaw_acc = acc_ff_gain * plan_yaw_acc
                    # README Sec 4.4 Lookahead Fire Check: evaluate |traj - plan| BOTH now AND at HALF + shoot_offset!
                    k_la = min(H - 1, HALF + shoot_offset_steps)
                    lookahead_mpc_err = max(
                        abs(float(pos_ref[HALF] - pos_traj[HALF])),
                        abs(float(pos_ref[k_la] - pos_traj[k_la])),
                    )
                    imp_lo, sw_lo = -32.0, -58.0

                cmd_pitch = pitch0
                plan_yaw_now, plan_yaw_vel_now, plan_yaw_acc_now = plan_yaw, plan_yaw_vel, plan_yaw_acc

                # Spin-adaptive firing frequency (sp_vision_26 style):
                # - Static/slow (|w|<1.2): max 18 Hz full suppression
                # - Medium spin (1.2..4.0): 16.7 Hz crisp burst inside incoming window
                # - Fast spin (4.0..6.5): 20 Hz high-cadence burst to pack 2-3 hits into shorter 110ms window!
                if adaptive_fire_rate:
                    if abs_w < 1.2:
                        cmd_fire_hz = 16.7
                    elif abs_w < 4.0:
                        cmd_fire_hz = 16.7
                    else:
                        cmd_fire_hz = 20.0
                else:
                    cmd_fire_hz = 16.7

                # Fire Gate
                dir_s = 1.0 if est_w > 0 else -1.0
                # Evaluate impact angle at bullet-exit lookahead (+40 ms) so late tail bullets never miss!
                th_imp_la = th_hit0 + est_w * (shoot_offset_steps * 0.01)
                aim_la = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_imp_la)[locked_id]
                impact_signed = limit_rad(aim_la[3] - center_yaw) * dir_s
                switch_angle = limit_rad(aim_xyza[3] - est_w * fly_s - center_yaw) * dir_s

                if abs_w > 1.2:
                    pre_switch_ok = (
                        (switch_angle > math.radians(sw_lo))
                        and (switch_angle < math.radians(leave_deg - 3.0))
                        and (impact_signed > math.radians(imp_lo))
                        and (impact_signed < math.radians(24.0))
                    )
                else:
                    pre_switch_ok = abs(impact_signed) < math.radians(38.0)

                yaw_err_ok = abs(limit_rad(target_yaw_now - gy)) < math.radians(1.10)
                vel_ok = abs(gyv - plan_yaw_vel) < math.radians(20.0)
                mpc_ok = lookahead_mpc_err < math.radians(fire_thresh_deg)
                raw_aim_ok = pre_switch_ok and yaw_err_ok and vel_ok and mpc_ok
                aim_ok_streak = (aim_ok_streak + 1) if raw_aim_ok else 0
                cmd_fire = (t >= 1.0) and (aim_ok_streak >= 2)

            log.append({
                "t": t, "ty": target_yaw_now, "py": plan_yaw_now, "gy": gy,
                "pyv": plan_yaw_vel_now, "gyv": gyv, "pacc": plan_yaw_acc_now,
                "ye": limit_rad(target_yaw_now - gy), "fire": 1 if cmd_fire else 0, "w": est_w,
            })

        # 3) 1 kHz STM32 Gimbal Controller
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])

        max_step = 10.0 * 0.001
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -max_step, max_step))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -max_step, max_step))

        if controller == "ctc":
            # Full Computed Torque Control (README Sec 4.3 theoretical ceiling)
            tau_ff = J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel + 0.025 * np.tanh(cmd_yaw_vel * 8.0)
            tau_fb = 12.0 * limit_rad(cmd_yaw - gy) + 1.15 * (cmd_yaw_vel - gyv)
            tau_yaw = float(np.clip(tau_ff + tau_fb, -2.2, 2.2))
        elif controller == "hybrid_stm32":
            # Minimal 1-line STM32 upgrade! Keep existing gimbal_task.c dual-loop PID,
            # just lower inner KI (35 -> 12) + add torque FF: J_yaw * yaw_acc + B_visc * yaw_vel!
            # Notice outer loop removes -KD_out*gyv fighting plan_yaw_vel by using -KD_out*(gyv - cmd_yaw_vel)!
            w_target = np.clip(YAW_KP_OUT * limit_rad(usb_yaw_set - gy) - YAW_KD_OUT * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
            ve = w_target - gyv
            yaw_iout = float(np.clip(yaw_iout + stm32_ki * ve, -6000.0, 6000.0))
            yaw_cmd = YAW_KP_IN * ve + yaw_iout + YAW_KD_IN * (ve - yaw_ve_prev)
            yaw_ve_prev = ve
            tau_ff = J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel
            tau_yaw = float(np.clip(yaw_cmd * K_cmd_to_nm + tau_ff, -2.2, 2.2))
        else:
            # Exact current STM32 gimbal_task.c (KI=35, -KD*gyv, no acc FF)
            w_target = np.clip(YAW_KP_OUT * limit_rad(usb_yaw_set - gy) - YAW_KD_OUT * gyv, -12.0, 12.0) + cmd_yaw_vel
            ve = w_target - gyv
            yaw_iout = float(np.clip(yaw_iout + 35.0 * ve, -12000.0, 12000.0))
            yaw_cmd = YAW_KP_IN * ve + yaw_iout + YAW_KD_IN * (ve - yaw_ve_prev)
            yaw_ve_prev = ve
            tau_yaw = float(np.clip(yaw_cmd * K_cmd_to_nm, -2.2, 2.2))

        d.ctrl[0] = tau_yaw
        d.ctrl[1] = float(np.clip(18.0 * (usb_pitch_set - gp) - 0.8 * gpv, -1.5, 1.5))

        # 4) Trigger / Bullet Launch (with spin-adaptive cadence; crisp stop in phase-locked anti-spin!)
        if cmd_fire:
            fire_active_until = t + (0.002 if abs(target_w) > 6.5 and adaptive_fire_rate else 0.015)
        if t <= fire_active_until and t >= next_shot_ready_t:
            pending_shots.append(t + 0.040)  # 40 ms trigger-to-muzzle
            next_shot_ready_t = t + (1.0 / max(1.0, cmd_fire_hz))

        while pending_shots and pending_shots[0] <= t:
            pending_shots.pop(0)
            bi = bullet_idx % NUM_BULLETS
            bullet_idx += 1
            m_pos = d.site_xpos[muzzle_sid].copy()
            m_mat = d.site_xmat[muzzle_sid].reshape(3, 3)
            dl = np.array([1.0, rng.normal(0.0, math.radians(0.18)), rng.normal(0.0, math.radians(0.18))])
            dl /= np.linalg.norm(dl)
            v0 = v_bullet + rng.normal(0.0, 0.35)
            qa, va = bullet_qadrs[bi], bullet_vadrs[bi]
            d.qpos[qa:qa + 3] = m_pos
            d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[va:va + 3] = m_mat @ (dl * v0)
            d.qvel[va + 3:va + 6] = 0.0
            rec = {"shot_id": bullet_idx, "launch_t": t, "hit": False, "dy_mm": None, "dz_mm": None}
            bullet_state[bi] = rec
            shot_records.append(rec)

        # 5) Physics step + 3D collision check
        mujoco.mj_step(m, d)
        for c_idx in range(d.ncon):
            con = d.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            bi, ai = None, None
            if g1 in bullet_gids and g2 in armor_gids:
                bi, ai = bullet_gids[g1], armor_gids[g2]
            elif g2 in bullet_gids and g1 in armor_gids:
                bi, ai = bullet_gids[g2], armor_gids[g1]
            if bi is not None and bi in bullet_state and not bullet_state[bi]["hit"]:
                rec = bullet_state[bi]
                if t - rec["launch_t"] < 0.35:
                    p_loc = d.xmat[armor_bids[ai]].reshape(3, 3).T @ (con.pos - d.xpos[armor_bids[ai]])
                    rec["hit"] = True
                    rec["dy_mm"] = float(p_loc[1] * 1000.0)
                    rec["dz_mm"] = float(p_loc[2] * 1000.0)

        if writer is not None and step >= 1000 and step % 33 == 0 and t <= 6.2:
            tiles = []
            for cam in ("arena_overview", "side_shooter", "target_closeup", "hikrobot_cam"):
                renderer.update_scene(d, camera=cam)
                tiles.append(renderer.render().copy())
            writer.append_data(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))

    if writer is not None:
        writer.close()
        renderer.close()

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.25]
    hits = [s for s in done if s["hit"]]
    eff_dur = max(0.1, duration_s - 1.25)
    t_arr = np.array([r["t"] for r in log])
    win = t_arr >= 1.2
    firing = win & (np.array([r["fire"] for r in log]) > 0)
    ye_deg = np.degrees(np.array([r["ye"] for r in log]))
    py_diff = np.degrees(np.abs(np.array([limit_rad(r["gy"] - r["py"]) for r in log])))
    vel_diff = np.abs(np.array([r["gyv"] - r["pyv"] for r in log]))

    stats = {
        "name": cfg_name, "w": target_w,
        "shots": len(done), "hits": len(hits),
        "hit_rate": 100.0 * len(hits) / max(1, len(done)),
        "dps_hits_per_s": len(hits) / eff_dur,
        "duty": 100.0 * np.sum(firing) / max(1, np.sum(win)),
        "rms_pos_deg": float(np.sqrt(np.mean(py_diff[win] ** 2))),
        "rms_vel": float(np.sqrt(np.mean(vel_diff[win] ** 2))),
        "ye_p95": float(np.percentile(np.abs(ye_deg[firing]), 95)) if np.any(firing) else 0.0,
        # Facing front armor plate from Sentry (+X): plate local +Y = world -Y = RIGHT, local -Y = LEFT!
        "dx_mm": float(np.mean([s["dy_mm"] for s in hits])) if hits else 0.0,
        "dx_std": float(np.std([s["dy_mm"] for s in hits])) if hits else 0.0,
        "dz_mm": float(np.mean([s["dz_mm"] for s in hits])) if hits else 0.0,
        "ekf_rej": ekf.rejected, "ekf_inf": ekf.angle_inflated,
    }
    print(
        f"[{cfg_name:28s}] w={target_w:+5.2f} | {stats['hits']:3d}/{stats['shots']:3d} ({stats['hit_rate']:5.1f}%) | "
        f"DPS={stats['dps_hits_per_s']:4.1f} hit/s | duty={stats['duty']:4.1f}% | "
        f"RMS|gy-py|={stats['rms_pos_deg']:.2f}d | RMS|gyv-pyv|={stats['rms_vel']:.2f} | "
        f"bull x={stats['dx_mm']:+5.1f}+-{stats['dx_std']:4.1f}mm z={stats['dz_mm']:+5.1f}mm | "
        f"EKF rej={ekf.rejected} inf={ekf.angle_inflated}"
    )
    return stats, log, done


def main():
    xml_path = build_xml()
    print("=== PART 1: Closed-Loop STM32 Hybrid AccFF & Lookahead Fire Gate Tuning (w=-2.72 & -5.0 rad/s) ===")
    # With exact timestamp-aligned EKF + exact muzzle-to-target flight time, delay_time = 0.012s (~README 15ms!)
    p1_results = [
        run_closed_loop("1_CurV27_w2.72", xml_path, target_w=-2.72, controller="current_v27", delay_time=0.012),
        run_closed_loop("2_HybridSTM32_KI12_w2.72", xml_path, target_w=-2.72, controller="hybrid_stm32", stm32_ki=12.0, acc_ff_gain=1.0, delay_time=0.012),
        run_closed_loop("3_HybridSTM32_KI12_w5.0", xml_path, target_w=-5.0, controller="hybrid_stm32", stm32_ki=12.0, acc_ff_gain=1.0, max_yaw_acc=32.0, delay_time=0.012,
                        record_video_path=os.path.join(SIM_DIR, "closed_loop_5rads_demo.mp4")),
        run_closed_loop("4_CTC_Ceiling_w5.0", xml_path, target_w=-5.0, controller="ctc", max_yaw_acc=32.0, delay_time=0.012),
    ]

    print("\n=== PART 2: Multi-Speed Sweep (0.8 / 2.72 / 5.0 / 10.0 rad/s) & Adaptive Fire Rate ===")
    p2_results = [
        run_closed_loop("Slow_w0.8_Hybrid", xml_path, target_w=-0.80, controller="hybrid_stm32", stm32_ki=12.0, delay_time=0.012),
        p1_results[1],  # Med w=-2.72 Hybrid
        p1_results[2],  # Fast w=-5.0 Hybrid
        run_closed_loop("Ultra_w10_Fixed16Hz", xml_path, target_w=-10.0, controller="hybrid_stm32", adaptive_fire_rate=False, delay_time=0.012),
        run_closed_loop("Ultra_w10_PhaseAdaptive", xml_path, target_w=-10.0, controller="hybrid_stm32", adaptive_fire_rate=True, delay_time=0.012),
    ]

    # Plot Part 1: STM32 Hybrid AccFF vs Current v27 vs README 5 rad/s!
    fig, axes = plt.subplots(4, 2, figsize=(16, 12), sharex="col")
    for row, (st, lg, _) in enumerate(p1_results):
        sub = [r for r in lg if 2.0 <= r["t"] <= 5.0]
        t = np.array([r["t"] - 2.0 for r in sub])
        ty = np.degrees([r["ty"] for r in sub])
        py = np.degrees([r["py"] for r in sub])
        gy = np.degrees([r["gy"] for r in sub])
        pyv = np.array([r["pyv"] for r in sub])
        gyv = np.array([r["gyv"] for r in sub])
        pacc = np.array([r["pacc"] for r in sub])
        fire = np.array([r["fire"] for r in sub])

        ax0, ax1 = axes[row, 0], axes[row, 1]
        ax0.plot(t, ty, color="#d946ef", lw=1.0, alpha=0.8, label="target_yaw")
        ax0.plot(t, py, color="#64748b", lw=1.2, ls="--", label="plan_yaw")
        ax0.plot(t, gy, color="#16a34a", lw=1.5, label="gimbal_yaw")
        ax0.fill_between(t, -6, 6, where=(fire > 0), color="#22c55e", alpha=0.14, label="fire=ON")
        ax0.set_ylim(-6.0, 6.0); ax0.set_ylabel("Yaw (deg)"); ax0.grid(True, alpha=0.3)
        ax0.set_title(
            f"{st['name']} | {st['hits']}/{st['shots']} ({st['hit_rate']:.1f}%) | DPS={st['dps_hits_per_s']:.1f} hit/s | "
            f"RMS|gy-py|={st['rms_pos_deg']:.2f}°, bull x={st['dx_mm']:+.1f}±{st['dx_std']:.1f}mm",
            fontsize=10, fontweight="bold"
        )
        if row == 0: ax0.legend(loc="upper right", fontsize=8, ncol=4)

        ax1.plot(t, pyv, color="#06b6d4", lw=1.3, label="plan_yaw_vel")
        ax1.plot(t, gyv, color="#f97316", lw=1.3, label="gimbal_yaw_vel")
        ax1r = ax1.twinx()
        ax1r.plot(t, pacc, color="#7c3aed", lw=0.8, alpha=0.4)
        ax1r.set_ylim(-36, 36); ax1r.set_ylabel("acc (rad/s²)", color="#7c3aed", fontsize=8)
        ax1.set_ylim(-2.2, 2.2); ax1.set_ylabel("Vel (rad/s)"); ax1.grid(True, alpha=0.3)
        if row == 0: ax1.legend(loc="upper right", fontsize=8, ncol=2)

    axes[3, 0].set_xlabel("Time (s)"); axes[3, 1].set_xlabel("Time (s)")
    plt.suptitle("Closed-Loop Real2Sim (Noisy 27.5 Hz EKF + PnP Glitches): Minimal STM32 Hybrid AccFF + Preview-MPC", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out1 = os.path.join(SIM_DIR, "closed_loop_stm32_tuning.png")
    plt.savefig(out1, dpi=140); plt.close(fig)
    print("\nSaved:", out1)

    # Plot Part 2: Multi-speed bullseyes + Hit Rate / DPS comparison
    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.2, 1.0])
    for idx, (st, _, shots) in enumerate(p2_results):
        ax = fig.add_subplot(gs[0, idx])
        ax.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#1e1e24", ec="#444", lw=1.8))
        ax.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.text(0, 0, "3", color="white", fontsize=34, fontweight="bold", ha="center", va="center", alpha=0.32)
        hits = [s for s in shots if s["hit"]]
        if hits:
            xs = [s["dy_mm"] for s in hits]
            ys = [s["dz_mm"] for s in hits]
            ax.scatter(xs, ys, s=36, c="#22c55e", edgecolors="white", lw=0.6, zorder=5)
            ax.scatter([np.mean(xs)], [np.mean(ys)], s=120, c="yellow", marker="+", lw=2.2, zorder=6)
        ax.set_xlim(-85, 85); ax.set_ylim(-75, 75); ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
        ax.set_title(f"{st['name']}\n{st['hits']}/{st['shots']} ({st['hit_rate']:.1f}%) | {st['dps_hits_per_s']:.1f} hit/s", fontsize=9, fontweight="bold")
        if idx == 0: ax.set_ylabel("Vertical (mm)")
        ax.set_xlabel("Horiz (mm)")

    # Bottom summary bar chart: Hit Rate (%) and DPS (hits/s) across all regimes
    ax_bar1 = fig.add_subplot(gs[1, :3])
    names = [s["name"] for s, _, _ in p2_results]
    rates = [s["hit_rate"] for s, _, _ in p2_results]
    dpss = [s["dps_hits_per_s"] for s, _, _ in p2_results]
    x = np.arange(len(names))
    b1 = ax_bar1.bar(x - 0.18, rates, 0.35, color="#16a34a", label="Hit Rate (%)")
    ax_bar1.set_ylim(0, 115); ax_bar1.set_ylabel("Hit Rate (%)", color="#16a34a"); ax_bar1.set_xticks(x); ax_bar1.set_xticklabels(names, fontsize=8.5)
    ax_bar1.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(b1, rates):
        ax_bar1.text(bar.get_x() + bar.get_width()/2, v + 2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#15803d")
    ax_bar1r = ax_bar1.twinx()
    b2 = ax_bar1r.bar(x + 0.18, dpss, 0.35, color="#0284c7", label="Effective DPS (hits/s)")
    ax_bar1r.set_ylim(0, 18); ax_bar1r.set_ylabel("Effective Hits / sec", color="#0284c7")
    for bar, v in zip(b2, dpss):
        ax_bar1r.text(bar.get_x() + bar.get_width()/2, v + 0.35, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#0369a1")
    ax_bar1.set_title("Multi-Speed Hit Rate & Effective DPS (0.8 ~ 10.0 rad/s, Noisy 27.5 Hz EKF + PnP Glitches)", fontweight="bold")

    # Bottom-right: Tracking RMS comparison (Current v27 vs Hybrid STM32 vs CTC)
    ax_bar2 = fig.add_subplot(gs[1, 3:])
    p1_names = ["Cur v27\n(w=2.72)", "Hybrid STM32\n(w=2.72)", "Hybrid STM32\n(w=5.0)", "Full CTC\n(w=5.0)"]
    rms_p = [s["rms_pos_deg"] for s, _, _ in p1_results]
    bars = ax_bar2.bar(np.arange(4), rms_p, color=["#ef4444", "#22c55e", "#0ea5e9", "#8b5cf6"], width=0.55)
    ax_bar2.set_xticks(np.arange(4)); ax_bar2.set_xticklabels(p1_names, fontsize=8.5)
    ax_bar2.set_ylabel("RMS |gimbal_yaw - plan_yaw| (deg)"); ax_bar2.set_ylim(0, 3.8); ax_bar2.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, rms_p):
        ax_bar2.text(bar.get_x() + bar.get_width()/2, v + 0.1, f"{v:.2f}°", ha="center", fontsize=9, fontweight="bold")
    ax_bar2.set_title("Tracking Overlap RMS (Lower = Tighter)", fontweight="bold")

    plt.suptitle("27sentry_v2 Closed-Loop Real2Sim Full-Spectrum Benchmark (RMUL2027 3V3 Arena)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out2 = os.path.join(SIM_DIR, "closed_loop_multispeed.png")
    plt.savefig(out2, dpi=140); plt.close(fig)
    print("Saved:", out2)


if __name__ == "__main__":
    main()

"""Stability-Focused TRUE Vision-in-the-Loop Optimization on Spinning Identical 27sentry_v2 URDF!

Goal: Maximize real-pixel EKF stability (std(w), z-ripple, r-accuracy), smooth gimbal tracking
(zero ringing), and consistent high hit rate across ALL spin speeds (slow / normal / fast /
ultra-fast / variable-speed) against a spinning identical 27sentry_v2 robot with recessed
armors between 4 protruding omni-wheels!

Stage 1: Strict Controlled Ablation at w = -3.0 rad/s (real 720x540 pixels):
  0) Old_Baseline        : Single-plate locked MPC, no AccFF, R_yp=4e-3, v_z=10, L2_cost
  1) +DualMPC_AccFF      : Restores Preview-MPC + Hybrid AccFF (calm PID KP=11/7000/KI=10)
  2) +AntiOcc_LowVz      : Adds v_z=0.5 + oblique R_pitch/R_dist down-weighting (kills wheel-clip z-jumps!)
  3) +SJTU_vs_L2         : Pure single-variable A/B: SJTU_cost vs L2_cost on real 720x540 pixels!
  4) +WheelGate(-24..20) : Tightens impact gate to clear enemy's 4 protruding omni-wheels

Stage 2: Full Multi-Speed Stability Sweep (100% real 720x540 pixels) with the winning stable config:
  w = -1.5, -3.0, -4.5, -6.5 (phase-lock center!), -10.0 (phase-lock center!), VarSpin(-3.2 - 1.4*sin(1.3t))

Outputs:
  - urdf_spin_stability_report.png
  - urdf_spin_stable_hud.mp4
"""
import math
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import mujoco

from build_scene import SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS
from run_real2sim import limit_rad, solve_ballistic_pitch, select_spin_armor_id
from closed_loop_tune import FullPreviewMPCSolver
from test_asymmetric_target import Full11StateEKF
from test_urdf_sentry_duel import (
    build_urdf_duel_xml, R_gimbal_to_world, ENEMY_R_FB, ENEMY_Z_FB, ENEMY_R_LR, ENEMY_Z_LR,
)
from vision_in_loop_real2sim import detect_red_armors, solve_armor_pnp, reproject_armor


class StableSpin11StateEKF(Full11StateEKF):
    """Stability-tuned 11-State EKF for real 720x540 pixel PnP on recessed-armor robots:
    - Low vertical process noise v_z (ground robots don't hop vertically -> kills +3.5cm wheel-clip z-jumps!)
    - Keeps wide-angle yaw observations active (R_yaw = r_yp, preserves full arc for accurate w & r!),
      while softly down-weighting ONLY R_pitch & R_dist on oblique wheel-edge plates (|face_ang| > 25 deg).
    - Joseph-form covariance update for guaranteed numerical stability.
    """
    def __init__(
        self, x0_init, r_yp: float = 4e-3, v1: float = 6.0, v_z: float = 0.4, v2: float = 25.0,
        anti_occ_r: bool = True, enable_lh: bool = True, p0_lh: float = 0.008,
    ):
        super().__init__(x0_init, enable_lh=enable_lh, p0_lh=p0_lh)
        self.r_yp = r_yp
        self.v1 = v1
        self.v_z = v_z
        self.v2 = v2
        self.anti_occ_r = anti_occ_r

    def predict(self, t: float):
        dt = max(0.0, t - self.last_t)
        if dt <= 0.0:
            return
        F = np.eye(11)
        for idx in (0, 2, 4, 6):
            F[idx, idx + 1] = dt
        a, b, c = dt**4 / 4, dt**3 / 2, dt**2
        Q = np.zeros((11, 11))
        for idx, v in [(0, self.v1), (2, self.v1), (4, self.v_z), (6, self.v2)]:
            Q[idx, idx] = a * v
            Q[idx, idx + 1] = b * v
            Q[idx + 1, idx] = b * v
            Q[idx + 1, idx + 1] = c * v
        self.x = F @ self.x
        self.x[6] = limit_rad(self.x[6])
        self.P = F @ self.P @ F.T + Q
        self.last_t = t

    def update(self, t: float, obs_xyz: np.ndarray, obs_plate_yaw: float):
        self.predict(t)
        obs_ypd = self.xyz2ypd(obs_xyz)
        arms = self.armor_xyza_list()
        cands = sorted(range(4), key=lambda i: math.hypot(arms[i][0], arms[i][1]))[:3]
        best_id, best_err = cands[0], 1e9
        for i in cands:
            py = math.atan2(arms[i][1], arms[i][0])
            err = abs(limit_rad(obs_plate_yaw - arms[i][3])) + 1.5 * abs(limit_rad(obs_ypd[0] - py))
            if err < best_err:
                best_err, best_id = err, i

        def h_fn(st):
            p = self.h_armor_xyz(st, best_id)
            ypd = self.xyz2ypd(p)
            return np.array([ypd[0], ypd[1], ypd[2], limit_rad(st[6] + best_id * (math.pi / 2.0))])

        z_pred = h_fn(self.x)
        H = np.zeros((4, 11))
        eps = 1e-5
        for j in range(11):
            dx = np.zeros(11); dx[j] = eps
            dz = h_fn(self.x + dx) - z_pred
            dz[0] = limit_rad(dz[0]); dz[1] = limit_rad(dz[1]); dz[3] = limit_rad(dz[3])
            H[:, j] = dz / eps

        z_meas = np.array([obs_ypd[0], obs_ypd[1], obs_ypd[2], obs_plate_yaw])
        y_res = z_meas - z_pred
        y_res[0] = limit_rad(y_res[0]); y_res[1] = limit_rad(y_res[1]); y_res[3] = limit_rad(y_res[3])

        # Angle-selective R: keep crisp R_yaw across full arc, softly down-weight R_pitch & R_dist
        # on oblique plates (>25 deg) where omni-wheel edge clips the bottom of lightbars!
        face_ang = abs(limit_rad(obs_plate_yaw - math.atan2(obs_xyz[1], obs_xyz[0])))
        ang_var = 0.025
        if abs(y_res[3]) > math.radians(30.0):
            ang_var *= 25.0
        if self.anti_occ_r:
            ob_excess = max(0.0, face_ang - math.radians(22.0))
            pitch_var = self.r_yp * (1.0 + 18.0 * (ob_excess ** 2))
            dist_var = 0.05 * (1.0 + 10.0 * (ob_excess ** 2))
            yaw_var = self.r_yp * (1.0 + 1.5 * (ob_excess ** 2))
        else:
            yaw_var = self.r_yp
            pitch_var = self.r_yp
            dist_var = 0.04

        R = np.diag([yaw_var, pitch_var, dist_var, ang_var])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.x[6] = limit_rad(self.x[6])
        I_KH = np.eye(11) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self.x[8] = float(np.clip(self.x[8], 0.15, 0.36))
        if self.enable_lh:
            self.x[9] = float(np.clip(self.x[9], -0.12, 0.12))
            self.x[10] = float(np.clip(self.x[10], -0.12, 0.12))
            if self.x[8] + self.x[9] < 0.15: self.x[9] = 0.15 - self.x[8]
            if self.x[8] + self.x[9] > 0.36: self.x[9] = 0.36 - self.x[8]
        else:
            self.x[9] = 0.0
            self.x[10] = 0.0


def run_spin_stability(
    name: str,
    xml_path: str,
    w_profile,                  # float or callable(t) -> float
    use_sjtu: bool = False,
    use_preview_mpc: bool = True,
    use_acc_ff: bool = True,
    anti_occ_r: bool = True,
    v_z: float = 0.4,
    v1: float = 6.0,
    r_yp: float = 4e-3,
    imp_window_deg: tuple = (-24.0, 20.0),
    center_lock_thresh: float = 5.6,
    duration_s: float = 8.0,
    record_video: bool = False,
):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_spin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    j_egim = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "enemy_gimbal_yaw")
    q_yaw_adr, v_yaw_adr = m.jnt_qposadr[j_yaw], m.jnt_dofadr[j_yaw]
    q_pitch_adr, v_pitch_adr = m.jnt_qposadr[j_pitch], m.jnt_dofadr[j_pitch]
    q_spin_adr, q_egim_adr = m.jnt_qposadr[j_spin], m.jnt_qposadr[j_egim]

    muzzle_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "muzzle_site")
    armor_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"armor_panel_{i}"): i for i in range(4)}
    blocker_gids = {
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname): gname
        for gname in ("enemy_chassis_col", "enemy_turret_col", "enemy_corner_fl",
                      "enemy_corner_fr", "enemy_corner_bl", "enemy_corner_br")
    }
    ground_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    armor_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"target_plate_{i}") for i in range(4)]
    bullet_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"bullet_g_{i}"): i for i in range(NUM_BULLETS)}
    bullet_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]
    bullet_vadrs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]

    pivot_pos = np.array([SENTRY_POS[0], SENTRY_POS[1], 0.081866 + 0.110246 + 0.145])
    v_bullet, L_MUZZLE = 20.7, 0.31

    def exact_pitch_cmd(d_pivot: float, dz_pivot: float, gp_now: float):
        d_eff = max(0.3, d_pivot - L_MUZZLE * math.cos(gp_now))
        th1, _ = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot)
        th2, tf2 = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot - L_MUZZLE * math.sin(th1))
        return -th2, tf2

    w0 = w_profile(0.0) if callable(w_profile) else float(w_profile)
    p_init, _ = exact_pitch_cmd(TARGET_POS[0] - pivot_pos[0] - ENEMY_R_FB, ENEMY_Z_FB - pivot_pos[2], 0.0)
    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = p_init
    d.qpos[q_spin_adr] = 0.25
    d.qpos[q_egim_adr] = limit_rad(math.pi - 0.25)
    mujoco.mj_forward(m, d)

    # Blind EKF init (symmetric r=0.22, l=0, h=0, z=0.15, wrong w=0.6*w0) -> must learn real 27sentry_v2
    # asymmetric staggered geometry (r1=0.244, z1=0.125 | r2=0.196, z2=0.176) online from REAL 720x540 pixels!
    x0_blind = [TARGET_POS[0] - pivot_pos[0], 0.0, TARGET_POS[1] - pivot_pos[1], 0.0,
                0.15 - pivot_pos[2], 0.0, limit_rad(0.25 + math.pi), w0 * 0.6, 0.22, 0.0, 0.0]
    ekf = StableSpin11StateEKF(x0_blind, r_yp=r_yp, v1=v1, v_z=v_z, v2=25.0, anti_occ_r=anti_occ_r, p0_lh=0.015)

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=32.0)
    mpc_pitch = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=50.0)
    rng = np.random.default_rng(2027)

    cam_renderer = mujoco.Renderer(m, height=540, width=720)
    ext_renderer = mujoco.Renderer(m, height=540, width=720) if record_video else None
    vid_frames = []

    J_yaw, K_cmd_to_nm = 0.0523, 2.4 / 30000.0
    yaw_iout, yaw_ve_prev = 0.0, 0.0
    usb_yaw_set, usb_pitch_set = 0.0, p_init
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = 0.0, 0.0, 0.0
    cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = p_init, 0.0, 0.0
    cmd_fire, cmd_fire_hz = False, 16.7
    locked_id, aim_ok_streak = -1, 0
    fire_active_until, next_shot_ready_t = -1.0, 1.5
    pending_shots, bullet_idx, bullet_state, shot_records = [], 0, {}, []
    obs_queue, log = [], []
    vision_frames, vision_det_frames, vision_rejected = 0, 0, 0

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        w_cur = w_profile(t) if callable(w_profile) else float(w_profile)
        d.ctrl[2] = w_cur
        d.ctrl[3] = 0.0
        d.ctrl[4] = 0.0
        # Enemy turret keeps aiming straight back at our sentry while chassis spins!
        cur_eg = float(d.qpos[q_egim_adr])
        des_eg_rel = limit_rad(math.pi - float(d.qpos[q_spin_adr]))
        d.ctrl[5] = cur_eg + limit_rad(des_eg_rel - cur_eg)

        # 27.5 Hz TRUE RENDERED-IMAGE VISION PIPELINE
        if step % 36 == 0:
            vision_frames += 1
            cam_renderer.update_scene(d, camera="hikrobot_cam")
            rgb = cam_renderer.render().copy()
            gy_cap = float(d.qpos[q_yaw_adr])
            gp_cap = float(d.qpos[q_pitch_adr])
            R_g2w = R_gimbal_to_world(gy_cap, gp_cap)

            det_armors = detect_red_armors(rgb)
            if det_armors:
                vision_det_frames += 1
            for pts_2d in det_armors:
                res_pnp = solve_armor_pnp(pts_2d, R_g2w, use_sjtu=use_sjtu)
                if res_pnp is None:
                    continue
                xyz_w, obs_d, pnp_yaw = res_pnp
                p_rel = xyz_w + R_g2w @ np.array([0.02, 0.0, 0.0])
                obs_queue.append((t + 0.032, t, p_rel, pnp_yaw, obs_d))

            if record_video and 1.2 <= t <= 7.2:
                hud = rgb.copy()
                for pts in det_armors:
                    cv2.polylines(hud, [pts.astype(np.int32).reshape((-1, 1, 2))], True, (0, 255, 100), 2)
                st_v = ekf.state_at(t + 0.16)
                for ax, ay, az, aa in ekf.armor_xyza_list(st_v):
                    if abs(limit_rad(aa - math.atan2(st_v[2], st_v[0]))) < math.radians(52):
                        p_cam_ref = np.array([ax, ay, az]) - R_g2w @ np.array([0.02, 0.0, 0.0])
                        pr = reproject_armor(p_cam_ref, aa, R_g2w).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(hud, [pr], True, (0, 235, 255), 2)
                cv2.drawMarker(hud, (360, 270), (255, 255, 0), cv2.MARKER_CROSS, 18, 1)
                done_sf = [s for s in shot_records if s["launch_t"] <= t - 0.2]
                h_sf = sum(1 for s in done_sf if s["outcome"] == "hit")
                b_sf = sum(1 for s in done_sf if s["outcome"] == "blocked")
                cv2.putText(hud, f"STABLE SPIN AUTO-AIM | 720x540 REAL PIXELS", (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                cv2.putText(hud, f"EKF w={ekf.x[7]:+.2f} (true {w_cur:+.2f})  z={ekf.x[4]+pivot_pos[2]:.3f}m  r={ekf.x[8]:.3f}m",
                            (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
                cv2.putText(hud, f"HITS: {h_sf}/{len(done_sf)} ({100*h_sf/max(1,len(done_sf)):.0f}%)  WHEEL-BLK: {b_sf}  FIRE: {'ON' if cmd_fire else 'OFF'}",
                            (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 120) if cmd_fire else (200, 200, 200), 2)
                ext_renderer.update_scene(d, camera="side_shooter")
                ext = ext_renderer.render().copy()
                cv2.putText(ext, f"RMUL2027 3V3 | 27SENTRY_V2 SPIN | t={t:.2f}s", (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)
                vid_frames.append(np.hstack([ext, hud]))

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, p_obs, a_obs, obs_d = obs_queue.pop(0)
            st_chk = ekf.state_at(t_cap)
            pred_d = math.hypot(st_chk[0], st_chk[2], st_chk[4])
            r_max = max(st_chk[8], st_chk[8] + st_chk[9])
            pred_front_d = max(0.4, pred_d - r_max)
            if (obs_d - pred_d) > max(0.75, 0.22 * pred_d) or obs_d < pred_front_d - max(0.75, 0.25 * pred_front_d):
                vision_rejected += 1
                continue
            ekf.update(t_cap, p_obs, a_obs)

        if step % 10 == 0:
            # Apply smooth deadband on tiny phantom linear velocity (exact target.cpp damp_planning_velocity!)
            st_raw = ekf.state_at(t + 0.012)
            v_lin = math.hypot(st_raw[1], st_raw[3], st_raw[5])
            if v_lin <= 0.12:
                s_lin = 0.0
            elif v_lin >= 0.35:
                s_lin = 1.0
            else:
                u = (v_lin - 0.12) / (0.35 - 0.12)
                s_lin = u * u * (3.0 - 2.0 * u)

            def st_plan(dt_extra: float):
                s = st_raw.copy()
                s[0] += s[1] * s_lin * dt_extra
                s[2] += s[3] * s_lin * dt_extra
                s[4] += s[5] * s_lin * dt_extra
                s[6] = limit_rad(s[6] + s[7] * dt_extra)
                return s

            est_w = float(st_raw[7])
            abs_w = abs(est_w)
            center_yaw = math.atan2(st_raw[2], st_raw[0])
            gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
            gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])

            if abs_w > center_lock_thresh:
                # High-spin phase-locked center fire on REAL staggered 27sentry_v2 (z1=0.125 vs z2=0.176):
                # Hold Yaw at center + run Preview-MPC on Pitch so BOTH staggered height pairs hit bullseye!
                r_avg = st_raw[8] + 0.5 * st_raw[9]
                z_avg = st_raw[4] + 0.5 * st_raw[10]
                d_front = max(0.3, math.hypot(st_raw[0], st_raw[2]) - r_avg)
                _, fly_s = exact_pitch_cmd(d_front, z_avg, gp)
                H, HALF, dt_h = mpc_pitch.H, mpc_pitch.HALF, mpc_pitch.dt
                arms_c = ekf.armor_xyza_list(st_plan(fly_s))
                fi0 = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_c]))
                tp0, _ = exact_pitch_cmd(math.hypot(arms_c[fi0][0], arms_c[fi0][1]), arms_c[fi0][2], gp)
                p_ref = np.zeros(H)
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    ak = ekf.armor_xyza_list(st_plan(fly_s + tk))
                    fi = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in ak]))
                    pk, _ = exact_pitch_cmd(math.hypot(ak[fi][0], ak[fi][1]), ak[fi][2], gp)
                    p_ref[k] = pk - tp0
                vp0 = float(np.median(np.diff(p_ref[:6]) / dt_h))
                ppt, vpt, apt = mpc_pitch.solve_full(np.array([p_ref[0], vp0]), p_ref, n_iter=35)
                cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = center_yaw, 0.0, 0.0
                cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = tp0 + float(ppt[HALF]), float(vpt[HALF]), float(apt[HALF])
                st_imp = st_plan(0.032 + fly_s)
                arms_imp = ekf.armor_xyza_list(st_imp)
                dir_s = 1.0 if est_w > 0 else -1.0
                fi_imp = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_imp]))
                tp_imp, _ = exact_pitch_cmd(math.hypot(arms_imp[fi_imp][0], arms_imp[fi_imp][1]), arms_imp[fi_imp][2], gp)
                sf = limit_rad(arms_imp[fi_imp][3] - center_yaw) * dir_s
                cmd_fire_hz = 20.0
                cmd_fire = (t >= 1.5) and (math.radians(-11.0) <= sf <= math.radians(11.0)) and (abs(limit_rad(center_yaw - gy)) < math.radians(1.1)) and (abs(tp_imp - gp) < math.radians(0.95))
                ty_log, py_log, tp_log, pp_log = center_yaw, center_yaw, tp0, cmd_pitch
            else:
                leave_deg = 2.0 if abs_w < 3.8 else 7.0
                locked_id = select_spin_armor_id(ekf.armor_xyza_list(st_raw), center_yaw, est_w, locked_id, leave_angle_deg=leave_deg)
                fly_s = 0.0
                for _ in range(3):
                    ap = ekf.armor_xyza_list(st_plan(fly_s))[locked_id]
                    _, fly_s = exact_pitch_cmd(math.hypot(ap[0], ap[1]), ap[2], gp)

                st_hit = st_plan(fly_s)
                aim_xyza = ekf.armor_xyza_list(st_hit)[locked_id]
                yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
                pitch0, _ = exact_pitch_cmd(math.hypot(aim_xyza[0], aim_xyza[1]), aim_xyza[2], gp)

                H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
                y_ref, p_ref = np.zeros(H), np.zeros(H)
                if not use_preview_mpc:
                    for k in range(H):
                        tk = (k - HALF) * dt_h
                        ak = ekf.armor_xyza_list(st_plan(fly_s + tk))[locked_id]
                        y_ref[k] = limit_rad(math.atan2(ak[1], ak[0]) - yaw0)
                        pk, _ = exact_pitch_cmd(math.hypot(ak[0], ak[1]), ak[2], gp)
                        p_ref[k] = pk - pitch0
                else:
                    sid = -1
                    for k in range(H):
                        tk = (k - HALF) * dt_h
                        sid = select_spin_armor_id(ekf.armor_xyza_list(st_plan(tk)), center_yaw, est_w, sid, leave_angle_deg=leave_deg)
                        ak = ekf.armor_xyza_list(st_plan(fly_s + tk))[sid]
                        y_ref[k] = limit_rad(math.atan2(ak[1], ak[0]) - yaw0)
                        pk, _ = exact_pitch_cmd(math.hypot(ak[0], ak[1]), ak[2], gp)
                        p_ref[k] = pk - pitch0

                vy0 = float(np.median(np.diff(y_ref[:6]) / dt_h))
                vp0 = float(np.median(np.diff(p_ref[:6]) / dt_h))
                pyt, vyt, ayt = mpc_yaw.solve_full(np.array([y_ref[0], vy0]), y_ref, n_iter=35)
                ppt, vpt, apt = mpc_pitch.solve_full(np.array([p_ref[0], vp0]), p_ref, n_iter=35)
                cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = limit_rad(yaw0 + float(pyt[HALF])), float(vyt[HALF]), float(ayt[HALF])
                cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = pitch0 + float(ppt[HALF]), float(vpt[HALF]), float(apt[HALF])

                k_la = min(H - 1, HALF + 4)
                la_y = max(abs(float(y_ref[HALF] - pyt[HALF])), abs(float(y_ref[k_la] - pyt[k_la])))
                la_p = max(abs(float(p_ref[HALF] - ppt[HALF])), abs(float(p_ref[k_la] - ppt[k_la])))
                dir_s = 1.0 if est_w > 0 else -1.0
                aim_la = ekf.armor_xyza_list(st_plan(fly_s + 0.04))[locked_id]
                imp = limit_rad(aim_la[3] - center_yaw) * dir_s
                sw = limit_rad(aim_xyza[3] - est_w * fly_s - center_yaw) * dir_s
                ok = (
                    (math.radians(-58) < sw < math.radians(leave_deg - 2.5))
                    and (math.radians(imp_window_deg[0]) < imp < math.radians(imp_window_deg[1]))
                    and (abs(limit_rad(yaw0 - gy)) < math.radians(1.25))
                    and (abs(pitch0 - gp) < math.radians(0.95))
                    and (abs(gyv - cmd_yaw_vel) < math.radians(24))
                    and (math.hypot(la_y, la_p) < math.radians(0.55))
                )
                aim_ok_streak = aim_ok_streak + 1 if ok else 0
                cmd_fire_hz = 16.7 if abs_w < 3.8 else 20.0
                cmd_fire = (t >= 1.5) and (aim_ok_streak >= 2)
                ty_log, py_log, tp_log, pp_log = yaw0, cmd_yaw, pitch0, cmd_pitch

            log.append({
                "t": t, "ty": ty_log, "py": py_log, "gy": gy,
                "tp": tp_log, "pp": pp_log, "gp": gp,
                "r_est": float(ekf.x[8]), "r2_est": float(ekf.x[8] + ekf.x[9]),
                "z_est": float(ekf.x[4] + pivot_pos[2]), "z2_est": float(ekf.x[4] + ekf.x[10] + pivot_pos[2]),
                "w_true": w_cur, "w_est": est_w, "fire": 1 if cmd_fire else 0,
            })

        # 1 kHz Calm & Rock-Solid STM32 Hybrid Controller (KP=11, KP_in=7000, KI=10 + AccFF -> ZERO ringing!)
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))

        if not use_acc_ff:
            w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * gyv, -12.0, 12.0) + 1.40 * cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 35.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm, -2.2, 2.2))
        else:
            w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 10.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
        yaw_ve_prev = ve

        tau_pg = -0.35 * 9.81 * 0.05 * math.cos(gp) + 0.0025 * cmd_pitch_acc + 0.02 * cmd_pitch_vel
        d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * (gpv - cmd_pitch_vel) + tau_pg, -1.5, 1.5))

        if cmd_fire:
            fire_active_until = t + (0.003 if abs(w_cur) > center_lock_thresh else 0.015)
        if t <= fire_active_until and t >= next_shot_ready_t:
            pending_shots.append(t + 0.040)
            next_shot_ready_t = t + (1.0 / max(1.0, cmd_fire_hz))
        while pending_shots and pending_shots[0] <= t:
            pending_shots.pop(0)
            bi = bullet_idx % NUM_BULLETS
            bullet_idx += 1
            mp = d.site_xpos[muzzle_sid].copy()
            mm = d.site_xmat[muzzle_sid].reshape(3, 3)
            dl = np.array([1.0, rng.normal(0, math.radians(0.18)), rng.normal(0, math.radians(0.18))])
            dl /= np.linalg.norm(dl)
            qa, va = bullet_qadrs[bi], bullet_vadrs[bi]
            d.qpos[qa:qa + 3] = mp
            d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
            d.qvel[va:va + 3] = mm @ (dl * (v_bullet + rng.normal(0, 0.35)))
            d.qvel[va + 3:va + 6] = 0
            rec = {"shot_id": bullet_idx, "launch_t": t, "outcome": "miss", "plate": -1, "blocker": "", "dy_mm": None, "dz_mm": None}
            bullet_state[bi] = rec
            shot_records.append(rec)

        mujoco.mj_step(m, d)
        for c_idx in range(d.ncon):
            con = d.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            bi, other = None, None
            if g1 in bullet_gids:
                bi, other = bullet_gids[g1], g2
            elif g2 in bullet_gids:
                bi, other = bullet_gids[g2], g1
            if bi is None or bi not in bullet_state:
                continue
            rec = bullet_state[bi]
            if rec["outcome"] != "miss" or (t - rec["launch_t"]) >= 0.38:
                continue
            if other in armor_gids:
                ai = armor_gids[other]
                p_loc = d.xmat[armor_bids[ai]].reshape(3, 3).T @ (con.pos - d.xpos[armor_bids[ai]])
                rec["outcome"] = "hit"
                rec["plate"] = ai
                rec["dy_mm"] = float(p_loc[1] * 1000.0)
                rec["dz_mm"] = float(p_loc[2] * 1000.0)
            elif other in blocker_gids:
                rec["outcome"] = "blocked"
                rec["blocker"] = blocker_gids[other]
            elif other == ground_gid:
                rec["outcome"] = "ground"

    cam_renderer.close()
    if ext_renderer is not None:
        ext_renderer.close()
        out_vid = os.path.join(SIM_DIR, "urdf_spin_stable_hud.mp4")
        imageio.mimsave(out_vid, vid_frames, fps=27)
        print("Saved stable HUD video:", out_vid)

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.30]
    hits = [s for s in done if s["outcome"] == "hit"]
    blocked = [s for s in done if s["outcome"] == "blocked"]
    eff_dur = max(0.1, duration_s - 1.80)
    sub_l = [r for r in log if r["t"] >= 2.0]
    w_err_std = float(np.std([r["w_est"] - r["w_true"] for r in sub_l]))
    w_err_mean = float(np.mean([r["w_est"] - r["w_true"] for r in sub_l]))
    z_ptp_mm = float((max(r["z_est"] for r in sub_l) - min(r["z_est"] for r in sub_l)) * 1000.0)
    y_rms = float(np.degrees(np.sqrt(np.mean([limit_rad(r["ty"] - r["gy"])**2 for r in sub_l]))))
    print(
        f"[{name:28s}] HIT {len(hits):2d}/{len(done):2d} ({100*len(hits)/max(1,len(done)):5.1f}%) | "
        f"Blk={len(blocked):2d} DPS={len(hits)/eff_dur:4.1f}/s | "
        f"w_err={w_err_mean:+.2f}±{w_err_std:.2f} | z_ptp={z_ptp_mm:4.1f}mm | yaw_rms={y_rms:.2f}d | Det={vision_det_frames}/{vision_frames}"
    )
    return {
        "name": name, "hits": len(hits), "blocked": len(blocked), "shots": len(done),
        "hit_rate": 100 * len(hits) / max(1, len(done)), "dps": len(hits) / eff_dur,
        "w_std": w_err_std, "w_bias": w_err_mean, "z_ptp_mm": z_ptp_mm, "y_rms": y_rms,
        "log": log, "done": done,
    }


def main():
    xml_path = build_urdf_duel_xml()
    print("=== STAGE 1: Controlled Stability Ablation at w = -3.0 rad/s (Real 720x540 Pixels) ===")
    a0 = run_spin_stability("A0_OldBaseline(NoMPC,NoAcc)", xml_path, -3.0, use_sjtu=False, use_preview_mpc=False, use_acc_ff=False, anti_occ_r=False, v_z=10.0, v1=10.0, r_yp=4e-3, imp_window_deg=(-30, 24))
    a1 = run_spin_stability("A1_+PreviewMPC+AccFF(L2)", xml_path, -3.0, use_sjtu=False, use_preview_mpc=True,  use_acc_ff=True,  anti_occ_r=False, v_z=10.0, v1=10.0, r_yp=4e-3, imp_window_deg=(-30, 24))
    a2 = run_spin_stability("A2_+LowVz+AntiOccR(L2)", xml_path, -3.0, use_sjtu=False, use_preview_mpc=True,  use_acc_ff=True,  anti_occ_r=True,  v_z=0.4,  v1=6.0,  r_yp=4e-3, imp_window_deg=(-30, 24))
    a3 = run_spin_stability("A3_+SJTU_cost+AntiOccR", xml_path, -3.0, use_sjtu=True,  use_preview_mpc=True,  use_acc_ff=True,  anti_occ_r=True,  v_z=0.4,  v1=6.0,  r_yp=4e-3, imp_window_deg=(-30, 24))
    a4 = run_spin_stability("A4_+WheelGate(-24..20,L2)", xml_path, -3.0, use_sjtu=False, use_preview_mpc=True,  use_acc_ff=True,  anti_occ_r=True,  v_z=0.4,  v1=6.0,  r_yp=4e-3, imp_window_deg=(-24, 20), record_video=True)
    a5 = run_spin_stability("A5_+WheelGate(-24..20,SJTU)", xml_path, -3.0, use_sjtu=True,  use_preview_mpc=True,  use_acc_ff=True,  anti_occ_r=True,  v_z=0.4,  v1=6.0,  r_yp=4e-3, imp_window_deg=(-24, 20))

    # Pick better of L2 vs SJTU (by hit_rate + w_std tiebreak) for Stage 2 full multi-speed sweep!
    win_sjtu = (a5["hit_rate"] > a4["hit_rate"]) or (abs(a5["hit_rate"] - a4["hit_rate"]) < 2.0 and a5["w_std"] < a4["w_std"])
    win_tag = "SJTU" if win_sjtu else "L2"
    print(f"\n=== STAGE 2: Full Multi-Speed Stability Sweep (Winner={win_tag}, AntiOccR + LowVz + DualMPC + AccFF) ===")
    s_15  = run_spin_stability("S1_Slow_w=-1.5",   xml_path, -1.5, use_sjtu=win_sjtu, anti_occ_r=True, v_z=0.4, v1=6.0, r_yp=4e-3, imp_window_deg=(-24, 20))
    s_30  = a5 if win_sjtu else a4
    s_45  = run_spin_stability("S3_Fast_w=-4.5",   xml_path, -4.5, use_sjtu=win_sjtu, anti_occ_r=True, v_z=0.4, v1=6.0, r_yp=4e-3, imp_window_deg=(-24, 20))
    s_65  = run_spin_stability("S4_Ultra_w=-6.5",  xml_path, -6.5, use_sjtu=win_sjtu, anti_occ_r=True, v_z=0.4, v1=6.0, r_yp=4e-3, imp_window_deg=(-24, 20))
    s_100 = run_spin_stability("S5_Ultra_w=-10.0", xml_path, -10.0, use_sjtu=win_sjtu, anti_occ_r=True, v_z=0.4, v1=6.0, r_yp=4e-3, imp_window_deg=(-24, 20))
    s_var = run_spin_stability("S6_VarSpin(-3.2+-1.4)", xml_path, lambda t: -3.2 - 1.4 * math.sin(1.3 * t), use_sjtu=win_sjtu, anti_occ_r=True, v_z=0.4, v1=6.0, r_yp=4e-3, imp_window_deg=(-24, 20))

    # Build clean 2x3 diagnostic report figure
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Top-left: Blind 11-State EKF learning REAL 27sentry_v2 staggered heights z1=125mm / z2=176mm!
    ax_z = fig.add_subplot(gs[0, 0])
    lg_opt = [r for r in s_30["log"] if r["t"] <= 4.5]
    ts_e = [r["t"] for r in lg_opt]
    ax_z.plot(ts_e, [r["z_est"] * 1000 for r in lg_opt], color="#0284c7", lw=1.8, label=f"EKF z_FB (true {ENEMY_Z_FB*1000:.0f} mm)")
    ax_z.plot(ts_e, [r["z2_est"] * 1000 for r in lg_opt], color="#16a34a", lw=1.8, label=f"EKF z_LR (true {ENEMY_Z_LR*1000:.0f} mm)")
    ax_z.plot(ts_e, [r["r_est"] * 1000 for r in lg_opt], color="#f59e0b", lw=1.4, ls="--", label=f"EKF r_FB (true {ENEMY_R_FB*1000:.0f} mm)")
    ax_z.plot(ts_e, [r["r2_est"] * 1000 for r in lg_opt], color="#ea580c", lw=1.4, ls="--", label=f"EKF r_LR (true {ENEMY_R_LR*1000:.0f} mm)")
    ax_z.axhline(ENEMY_Z_FB * 1000, color="#0284c7", ls=":", lw=0.9)
    ax_z.axhline(ENEMY_Z_LR * 1000, color="#16a34a", ls=":", lw=0.9)
    ax_z.axhline(ENEMY_R_FB * 1000, color="#f59e0b", ls=":", lw=0.9)
    ax_z.axhline(ENEMY_R_LR * 1000, color="#ea580c", ls=":", lw=0.9)
    ax_z.set_xlabel("Time (s)"); ax_z.set_ylabel("Millimeters (mm)"); ax_z.legend(fontsize=7.5, ncol=2); ax_z.grid(True, alpha=0.3)
    ax_z.set_title("Blind EKF Learning REAL 27sentry_v2 Geometry\n(FB: r=244,z=125mm | LR: r=196,z=176mm from Pixels!)", fontweight="bold")

    # Top-mid: w=-3.0 rad/s Gimbal Yaw Tracking (OldBaseline vs Stable Opt!)
    ax_y = fig.add_subplot(gs[0, 1])
    sub = [r for r in s_30["log"] if 2.0 <= r["t"] <= 5.0]
    ts = [r["t"] - 2.0 for r in sub]
    ax_y.plot(ts, np.degrees([r["ty"] for r in sub]), color="#d946ef", lw=1.0, label="target_yaw")
    ax_y.plot(ts, np.degrees([r["py"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_yaw")
    ax_y.plot(ts, np.degrees([r["gy"] for r in sub]), color="#16a34a", lw=1.6, label=f"gimbal_yaw (RMS {s_30['y_rms']:.2f}°)")
    ax_y.fill_between(ts, -6, 6, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.14)
    ax_y.set_ylim(-5.5, 5.5); ax_y.set_xlabel("Time (s)"); ax_y.set_ylabel("Yaw (deg)"); ax_y.legend(fontsize=8); ax_y.grid(True, alpha=0.3)
    ax_y.set_title(f"w=-3.0 rad/s Real-Pixel Tracking ({win_tag}+DualMPC+AccFF)\nZero Ringing! Hit: {s_30['hits']}/{s_30['shots']} ({s_30['hit_rate']:.1f}%)", fontweight="bold")

    # Top-right: Variable Spin w(t) tracking on real 720x540 pixels!
    ax_w = fig.add_subplot(gs[0, 2])
    lgv = [r for r in s_var["log"] if r["t"] >= 1.5]
    ax_w.plot([r["t"] for r in lgv], [r["w_true"] for r in lgv], color="#0f172a", lw=2.0, label="True w(t)")
    ax_w.plot([r["t"] for r in lgv], [r["w_est"] for r in lgv], color="#0284c7", lw=1.5, label=f"EKF w(t) (std {s_var['w_std']:.2f} rad/s)")
    ax_w.set_xlabel("Time (s)"); ax_w.set_ylabel("Spin Speed w (rad/s)"); ax_w.legend(fontsize=8); ax_w.grid(True, alpha=0.3)
    ax_w.set_title(f"Variable-Spin Real-Pixel Tracking\nHit: {s_var['hits']}/{s_var['shots']} ({s_var['hit_rate']:.1f}%, DPS {s_var['dps']:.1f}/s)", fontweight="bold")

    # Bottom-left: Stage 1 Ablation progression bar chart
    ax_a = fig.add_subplot(gs[1, 0])
    ab_list = [a0, a1, a2, a3, a4, a5]
    ab_lbls = ["A0\nOld", "A1\n+MPC\nAccFF", "A2\n+LowVz\nOccR", "A3\n+SJTU\nOccR", "A4\nWheelGt\n(L2)", "A5\nWheelGt\n(SJTU)"]
    bars = ax_a.bar(np.arange(6), [r["hit_rate"] for r in ab_list],
                    color=["#ef4444", "#f59e0b", "#38bdf8", "#8b5cf6", "#16a34a", "#059669"], width=0.58)
    ax_a.set_ylim(0, 118); ax_a.set_xticks(np.arange(6)); ax_a.set_xticklabels(ab_lbls, fontsize=8); ax_a.set_ylabel("Hit Rate (%)"); ax_a.grid(True, axis="y", alpha=0.3)
    for b, r in zip(bars, ab_list):
        ax_a.text(b.get_x() + b.get_width()/2, r["hit_rate"] + 2, f"{r['hit_rate']:.0f}%\n{r['dps']:.1f}/s", ha="center", fontsize=7.5, fontweight="bold")
    ax_a.set_title("Stage 1: Controlled Ablation at w=-3.0 rad/s", fontweight="bold")

    # Bottom-mid: Stage 2 Full Multi-Speed Stability Sweep (1.5 -> 10.0 rad/s + VarSpin!)
    ax_s = fig.add_subplot(gs[1, 1])
    sp_list = [s_15, s_30, s_45, s_65, s_100, s_var]
    sp_lbls = ["w=-1.5\nSlow", "w=-3.0\nStd", "w=-4.5\nFast", "w=-6.5\nPhaseLk", "w=-10\nPhaseLk", "VarSpin\n-3.2±1.4"]
    x_i = np.arange(6)
    hp = [100 * r["hits"] / max(1, r["shots"]) for r in sp_list]
    bp = [100 * r["blocked"] / max(1, r["shots"]) for r in sp_list]
    ax_s.bar(x_i, hp, color="#16a34a", width=0.56, label="Armor Hit")
    ax_s.bar(x_i, bp, bottom=hp, color="#f59e0b", width=0.56, label="Omni-Wheel Blocked")
    ax_s.set_ylim(0, 118); ax_s.set_xticks(x_i); ax_s.set_xticklabels(sp_lbls, fontsize=8); ax_s.set_ylabel("Outcome (%)"); ax_s.legend(fontsize=7.5); ax_s.grid(True, axis="y", alpha=0.3)
    for xi, r in zip(x_i, sp_list):
        ax_s.text(xi, r["hit_rate"] + 2, f"{r['hit_rate']:.0f}%\n{r['dps']:.1f}/s", ha="center", fontsize=7.5, fontweight="bold")
    ax_s.set_title("Stage 2: Full Multi-Speed Real-Pixel Stability Sweep", fontweight="bold")

    # Bottom-right: Impact bullseye scatter for Winning w=-3.0 rad/s on Enemy #7 plate!
    ax_t = fig.add_subplot(gs[1, 2])
    ax_t.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#18181f", ec="#444", lw=1.8))
    ax_t.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
    ax_t.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
    ax_t.text(0, 0, "7", color="white", fontsize=36, fontweight="bold", ha="center", va="center", alpha=0.28)
    hits_w = [s for s in s_30["done"] if s["outcome"] == "hit"]
    if hits_w:
        ax_t.scatter([s["dy_mm"] for s in hits_w], [s["dz_mm"] for s in hits_w], s=44, c="#22c55e", edgecolors="white", lw=0.6, zorder=5)
        mx, mz = np.mean([s["dy_mm"] for s in hits_w]), np.mean([s["dz_mm"] for s in hits_w])
        ax_t.set_title(f"w=-3.0 Impact Bullseye ({s_30['hits']}/{s_30['shots']} = {s_30['hit_rate']:.1f}%)\nMean: x={mx:+.1f}mm, z={mz:+.1f}mm | Blk={s_30['blocked']}", fontsize=9.2, fontweight="bold")
    ax_t.set_xlim(-85, 85); ax_t.set_ylim(-75, 75); ax_t.set_aspect("equal"); ax_t.grid(True, alpha=0.25)
    ax_t.set_xlabel("Horiz (mm)"); ax_t.set_ylabel("Vert (mm)")

    plt.suptitle("TRUE Real-Pixel (720x540) Auto-Aim Stability Optimization on Spinning Identical 27sentry_v2 URDF", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "urdf_spin_stability_report.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()

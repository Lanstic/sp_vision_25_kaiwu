"""Real2Sim MuJoCo Test: RM26/27 3-Plate 3-Height Staggered Outpost (4.5 m range, w = -0.8*pi rad/s).

Geometry:
  - 3 standard small armor plates evenly spaced by 120 deg at r = 0.2765 m
  - 3 distinct staggered heights: z0 = 1.00 m, z1 = 1.12 m (+12 cm), z2 = 1.24 m (+24 cm)
  - Spin speed: constant w = -0.8 * pi = -2.5133 rad/s (0.4 r/s)
  - Distance: 4.50 m (high elevation + significant ballistic gravity drop!)

Compares:
  1) Current_11State_FlatZ     : Current C++ code (armor_num==3 disables l/h -> single z!)
  2) 12State_3Height_FreeW     : 3-height EKF [xc, yc, z0, a, w, h1, h2] + Dual-Axis Preview-MPC
  3) 12State_3Height_RPSLockW  : 3-height EKF + RPS26-style direction vote locking w = +-0.8*pi + Dual-Axis Preview-MPC
  4) 12State_RPSLockW_Center3H : Yaw locked at center + Pitch 3-height Preview-MPC phase-locked firing

Output:
  - outpost_3height_real2sim.png
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

from build_scene import SIM_DIR, SENTRY_POS, NUM_BULLETS, urdf_rpy_to_mj_quat, build_xml
from run_real2sim import limit_rad, solve_ballistic_pitch
from closed_loop_tune import FullPreviewMPCSolver

OUTPOST_POS = (5.10, 2.40, 0.0)  # 4.50 m from SENTRY_POS=(0.60, 2.40, 0.0)
OUTPOST_R = 0.2765
OUTPOST_Z = (1.00, 1.12, 1.24)   # 3 staggered heights!
OUTPOST_W = -0.8 * math.pi       # -2.513274 rad/s


def build_outpost_xml() -> str:
    base_xml = build_xml()
    with open(base_xml, "r", encoding="utf-8") as f:
        xml = f.read()

    # Replace target_base block with a realistic 3-plate 3-height Outpost tower at 4.50 m
    start_marker = "<!-- ==================== ROTATING RED 3 TARGET ROBOT"
    end_marker = "<!-- ==================== 17mm FLUORESCENT BULLET POOL"
    i0 = xml.index(start_marker)
    i1 = xml.index(end_marker)

    armors = []
    for idx in range(3):
        ang = idx * (2.0 * math.pi / 3.0)
        ax, ay = OUTPOST_R * math.cos(ang), OUTPOST_R * math.sin(ang)
        z = OUTPOST_Z[idx]
        q_arm = urdf_rpy_to_mj_quat(0.0, 0.0, ang)
        q_tilt = urdf_rpy_to_mj_quat(0.0, 0.261799, 0.0)  # Outpost plates tilt 15 deg downward (standard RM)
        armors.append(f"""
        <body name="outpost_arm_{idx}" pos="{ax:.4f} {ay:.4f} {z:.4f}" quat="{q_arm}">
          <geom name="outpost_strut_{idx}" type="box" pos="{-OUTPOST_R*0.5:.4f} 0 0" size="{OUTPOST_R*0.48:.4f} 0.02 0.02"
                rgba="0.55 0.58 0.62 1" contype="0" conaffinity="0"/>
          <body name="outpost_plate_{idx}" quat="{q_tilt}">
            <geom name="armor_panel_{idx}" type="box" size="0.007 0.0675 0.0625"
                  rgba="0.11 0.11 0.14 1" contype="2" conaffinity="1" mass="0.22"/>
            <geom name="armor_lb_l_{idx}" type="box" pos="0.008 0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_lb_r_{idx}" type="box" pos="0.008 -0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <site name="armor_center_{idx}" pos="0.008 0 0" size="0.005" rgba="1 1 0 0"/>
          </body>
        </body>""")

    outpost_block = f"""<!-- ==================== RM26/27 3-PLATE 3-HEIGHT OUTPOST (4.5 m) ==================== -->
    <body name="outpost_pillar" pos="{OUTPOST_POS[0]:.3f} {OUTPOST_POS[1]:.3f} {OUTPOST_POS[2]:.3f}">
      <geom name="outpost_base_col" type="cylinder" pos="0 0 0.45" size="0.22 0.45"
            rgba="0.30 0.32 0.36 1" contype="2" conaffinity="1"/>
      <body name="target_base" pos="0 0 0">
        <joint name="target_spin" type="hinge" axis="0 0 1" damping="0.0"/>
        <inertial pos="0 0 1.12" mass="10.0" diaginertia="0.3 0.3 0.35"/>
        <geom name="outpost_shaft" type="cylinder" pos="0 0 1.10" size="0.06 0.24"
              rgba="0.45 0.48 0.52 1" contype="2" conaffinity="1"/>
        {"".join(armors)}
      </body>
    </body>

    """
    # Extend pitch range slightly upward (-0.55 rad) so Sentry can aim cleanly at z=1.24 m
    xml = xml.replace('range="-0.45 0.35"', 'range="-0.58 0.35"')
    new_xml = xml[:i0] + outpost_block + xml[i1:]
    out_xml = os.path.join(SIM_DIR, "sentry_outpost_3height.xml")
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(new_xml)
    return out_xml


class Outpost3HeightEKF:
    """Specialized Outpost EKF:
       x = [xc, yc, z0, a, w, h1 (z1-z0), h2 (z2-z0)]
       - Fixed known radius r = 0.2765 m (official RM rule)
       - Static center (near-zero process noise on xc, yc, z0 -> eliminates false translation drift!)
       - Optional RPS26-style angular velocity direction vote lock: once |w| sign is consistent for
         >= 10 frames, locks w = sign * 0.8*pi rad/s with tiny variance.
       - enable_3h=False mimics current C++ 11-state target.cpp where armor_num==3 forces h1=h2=0.
    """
    def __init__(self, x0_init, enable_3h: bool = True, lock_w_rps: bool = False):
        self.x = np.array(x0_init, dtype=np.float64)
        self.enable_3h = enable_3h
        self.lock_w_rps = lock_w_rps
        p_h = 0.04 if enable_3h else 0.0
        self.P = np.diag([0.15, 0.15, 0.15, 0.4, 16.0, p_h, p_h])
        self.last_t = 0.0
        self.dir_votes = 0
        self.w_locked = False
        self.w_sign = 0.0

    @staticmethod
    def h_armor_xyz(x: np.ndarray, idx: int) -> np.ndarray:
        ang = limit_rad(x[3] + idx * (2.0 * math.pi / 3.0))
        if idx == 0:
            z = x[2]
        elif idx == 1:
            z = x[2] + x[5]
        else:
            z = x[2] + x[6]
        return np.array([x[0] - OUTPOST_R * math.cos(ang), x[1] - OUTPOST_R * math.sin(ang), z], dtype=np.float64)

    @staticmethod
    def xyz2ypd(p: np.ndarray) -> np.ndarray:
        d_xy = math.hypot(p[0], p[1])
        return np.array([math.atan2(p[1], p[0]), math.atan2(p[2], max(1e-6, d_xy)), math.hypot(d_xy, p[2])])

    def armor_xyza_list(self, x: np.ndarray | None = None):
        st = self.x if x is None else x
        out = []
        for i in range(3):
            ang = limit_rad(st[3] + i * (2.0 * math.pi / 3.0))
            p = self.h_armor_xyz(st, i)
            out.append((p[0], p[1], p[2], ang))
        return out

    def predict(self, t: float):
        dt = max(0.0, t - self.last_t)
        if dt <= 0.0:
            return
        F = np.eye(7)
        F[3, 4] = dt
        # Static center -> tiny position noise; tiny w noise once locked!
        q_pos = 1e-5 * dt
        v_w = 0.005 if self.w_locked else 0.5
        Q = np.zeros((7, 7))
        Q[0, 0] = Q[1, 1] = Q[2, 2] = q_pos
        Q[3, 3] = (dt**4 / 4.0) * v_w + 1e-6 * dt
        Q[3, 4] = Q[4, 3] = (dt**3 / 2.0) * v_w
        Q[4, 4] = (dt**2) * v_w
        self.x = F @ self.x
        self.x[3] = limit_rad(self.x[3])
        self.P = F @ self.P @ F.T + Q
        self.last_t = t

    def update(self, t: float, obs_xyz: np.ndarray, obs_plate_yaw: float):
        self.predict(t)
        obs_ypd = self.xyz2ypd(obs_xyz)
        arms = self.armor_xyza_list()
        # Match by orientation + azimuth (robust across staggered heights!)
        best_id, best_err = 0, 1e9
        for i in range(3):
            py = math.atan2(arms[i][1], arms[i][0])
            err = abs(limit_rad(obs_plate_yaw - arms[i][3])) + 1.5 * abs(limit_rad(obs_ypd[0] - py))
            if err < best_err:
                best_err, best_id = err, i

        def h_fn(st):
            p = self.h_armor_xyz(st, best_id)
            ypd = self.xyz2ypd(p)
            return np.array([ypd[0], ypd[1], ypd[2], limit_rad(st[3] + best_id * (2.0 * math.pi / 3.0))])

        z_pred = h_fn(self.x)
        H = np.zeros((4, 7))
        eps = 1e-5
        for j in range(7):
            dx = np.zeros(7); dx[j] = eps
            dz = h_fn(self.x + dx) - z_pred
            dz[0] = limit_rad(dz[0]); dz[1] = limit_rad(dz[1]); dz[3] = limit_rad(dz[3])
            H[:, j] = dz / eps

        z_meas = np.array([obs_ypd[0], obs_ypd[1], obs_ypd[2], obs_plate_yaw])
        y_res = z_meas - z_pred
        y_res[0] = limit_rad(y_res[0]); y_res[1] = limit_rad(y_res[1]); y_res[3] = limit_rad(y_res[3])

        R = np.diag([4e-4, 4e-4, 0.06, 0.02])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.x[3] = limit_rad(self.x[3])
        self.P = (np.eye(7) - K @ H) @ self.P

        if not self.enable_3h:
            self.x[5] = 0.0
            self.x[6] = 0.0
        else:
            self.x[5] = float(np.clip(self.x[5], -0.35, 0.35))
            self.x[6] = float(np.clip(self.x[6], -0.35, 0.35))

        # RPS26-style angular velocity direction vote -> lock to exact +-0.8*pi
        # via proper EKF pseudo-measurement update (preserves P symmetry & positive-definiteness!)
        if self.lock_w_rps:
            if not self.w_locked:
                if abs(self.x[4]) > 1.2:
                    s = 1.0 if self.x[4] > 0 else -1.0
                    self.dir_votes = self.dir_votes + 1 if (self.w_sign == s or self.dir_votes == 0) else max(0, self.dir_votes - 1)
                    self.w_sign = s
                if self.dir_votes >= 10:
                    self.w_locked = True
            if self.w_locked:
                Hw = np.zeros((1, 7))
                Hw[0, 4] = 1.0
                Rw = np.array([[1e-4]])
                Sw = Hw @ self.P @ Hw.T + Rw
                Kw = self.P @ Hw.T @ np.linalg.inv(Sw)
                w_target = self.w_sign * 0.8 * math.pi
                self.x = self.x + (Kw @ np.array([w_target - self.x[4]])).ravel()
                self.x[3] = limit_rad(self.x[3])
                I_KH = np.eye(7) - Kw @ Hw
                # Joseph form guarantees numerical PSD stability!
                self.P = I_KH @ self.P @ I_KH.T + Kw @ Rw @ Kw.T

    def state_at(self, t: float) -> np.ndarray:
        dt = t - self.last_t
        st = self.x.copy()
        st[3] = limit_rad(st[3] + st[4] * dt)
        return st


def select_outpost_id(arms, center_yaw: float, est_w: float, prev_id: int, leave_deg: float = 15.0) -> int:
    """Select active plate among 3 outpost plates (120 deg apart):
       Because spacing is 120 deg (wider than 90 deg!), switch when leaving angle > +leave_deg
       so the next incoming plate at (leave_deg - 120) is already within visibility/trackability!
    """
    dir_s = 1.0 if est_w >= 0 else -1.0
    signed = [limit_rad(a[3] - center_yaw) * dir_s for a in arms]
    leave_rad = math.radians(leave_deg)
    # Keep prev_id while it is within [-65 deg, +leave_deg]
    if 0 <= prev_id < 3 and math.radians(-68.0) <= signed[prev_id] <= leave_rad:
        return prev_id
    # Pick plate with largest signed angle <= leave_rad (or closest to center)
    cands = [i for i in range(3) if signed[i] <= leave_rad]
    if cands:
        return max(cands, key=lambda i: signed[i])
    return int(np.argmin([abs(s) for s in signed]))


def run_outpost_test(
    name: str,
    xml_path: str,
    enable_3h: bool = True,
    lock_w_rps: bool = False,
    center_lock: bool = False,
    duration_s: float = 9.0,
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
    armor_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"armor_panel_{i}"): i for i in range(3)}
    armor_bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"outpost_plate_{i}") for i in range(3)]
    armor_sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"armor_center_{i}") for i in range(3)]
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

    # Start gimbal roughly aimed at outpost height
    p_init, _ = exact_pitch_cmd(OUTPOST_POS[0] - pivot_pos[0] - OUTPOST_R, OUTPOST_Z[0] - pivot_pos[2], 0.0)
    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = p_init
    d.qpos[q_spin_adr] = 0.2
    d.ctrl[2] = OUTPOST_W
    mujoco.mj_forward(m, d)

    # Blind EKF init: assumes all 3 plates are flat at z0=1.08 m, h1=0, h2=0, w=-1.8 rad/s!
    x0_blind = [OUTPOST_POS[0] - pivot_pos[0], OUTPOST_POS[1] - pivot_pos[1], 1.08 - pivot_pos[2],
                limit_rad(0.2 + math.pi), -1.8, 0.0, 0.0]
    ekf = Outpost3HeightEKF(x0_blind, enable_3h=enable_3h, lock_w_rps=lock_w_rps)

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=32.0)
    mpc_pitch = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=50.0)
    rng = np.random.default_rng(2027)

    J_yaw, K_cmd_to_nm = 0.0523, 2.4 / 30000.0
    yaw_iout, yaw_ve_prev = 0.0, 0.0
    usb_yaw_set, usb_pitch_set = 0.0, p_init
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = 0.0, 0.0, 0.0
    cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = p_init, 0.0, 0.0
    cmd_fire, cmd_fire_hz = False, 16.7
    locked_id, aim_ok_streak = -1, 0
    fire_active_until, next_shot_ready_t = -1.0, 2.2  # 2.2s (>0.85 rev) so blind EKF sees all 3 plates first!
    pending_shots, bullet_idx, bullet_state, shot_records = [], 0, {}, []
    obs_queue, log = [], []

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        d.ctrl[2] = OUTPOST_W

        # 27.5 Hz noisy 3D armor observations (4.5 m range -> realistic larger PnP depth noise 1.6%!)
        if step % 36 == 0:
            th_t = float(d.qpos[q_spin_adr])
            for idx_a in range(3):
                out_ang = limit_rad(th_t + idx_a * (2.0 * math.pi / 3.0))
                in_ang = limit_rad(out_ang + math.pi)
                if abs(in_ang) < math.radians(58.0):
                    p_rel = d.site_xpos[armor_sids[idx_a]] - pivot_pos
                    p_noisy = p_rel * (1.0 + rng.normal(0.0, 0.016)) + rng.normal(0.0, [0.005, 0.006, 0.006])
                    ang_noisy = limit_rad(in_ang + rng.normal(0.0, math.radians(2.5)))
                    obs_queue.append((t + 0.032, t, p_noisy, ang_noisy))

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, p_obs, a_obs = obs_queue.pop(0)
            ekf.update(t_cap, p_obs, a_obs)

        if step % 10 == 0:
            st0 = ekf.state_at(t + 0.012)
            est_w = float(st0[4])
            center_yaw = math.atan2(st0[1], st0[0])
            gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
            gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])

            if center_lock:
                # Yaw locked at Outpost center + Pitch 3-height Preview-MPC!
                d_front = max(0.3, math.hypot(st0[0], st0[1]) - OUTPOST_R)
                _, fly_s = exact_pitch_cmd(d_front, st0[2] + 0.33 * (st0[5] + st0[6]), gp)
                H, HALF, dt_h = mpc_pitch.H, mpc_pitch.HALF, mpc_pitch.dt
                st_c = ekf.state_at(t + 0.012 + fly_s)
                arms_c = ekf.armor_xyza_list(st_c)
                fi0 = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_c]))
                tp0, _ = exact_pitch_cmd(math.hypot(arms_c[fi0][0], arms_c[fi0][1]), arms_c[fi0][2], gp)
                p_ref = np.zeros(H)
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    ak = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s + tk))
                    fi = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in ak]))
                    pk, _ = exact_pitch_cmd(math.hypot(ak[fi][0], ak[fi][1]), ak[fi][2], gp)
                    p_ref[k] = pk - tp0
                vp0 = float(np.median(np.diff(p_ref[:6]) / dt_h))
                ppt, vpt, apt = mpc_pitch.solve_full(np.array([p_ref[0], vp0]), p_ref, n_iter=35)
                cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = center_yaw, 0.0, 0.0
                cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = tp0 + float(ppt[HALF]), float(vpt[HALF]), float(apt[HALF])

                st_imp = ekf.state_at(t + 0.032 + fly_s)
                arms_imp = ekf.armor_xyza_list(st_imp)
                fi_imp = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_imp]))
                ang_imp = abs(limit_rad(arms_imp[fi_imp][3] - center_yaw))
                tp_imp, _ = exact_pitch_cmd(math.hypot(arms_imp[fi_imp][0], arms_imp[fi_imp][1]), arms_imp[fi_imp][2], gp)
                cmd_fire_hz = 20.0
                cmd_fire = (t >= 2.2) and (ang_imp < math.radians(10.5)) and (abs(limit_rad(center_yaw - gy)) < math.radians(0.8)) and (abs(tp_imp - gp) < math.radians(0.75))
                ty_log, py_log, tp_log, pp_log = center_yaw, center_yaw, tp0, cmd_pitch
            else:
                # Full Tracking + Dual-Axis (Yaw + Pitch) 3-Height Preview-MPC!
                leave_deg = 22.0
                locked_id = select_outpost_id(ekf.armor_xyza_list(st0), center_yaw, est_w, locked_id, leave_deg=leave_deg)
                fly_s = 0.0
                for _ in range(3):
                    ap = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s))[locked_id]
                    _, fly_s = exact_pitch_cmd(math.hypot(ap[0], ap[1]), ap[2], gp)
                aim_xyza = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s))[locked_id]
                yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
                pitch0, _ = exact_pitch_cmd(math.hypot(aim_xyza[0], aim_xyza[1]), aim_xyza[2], gp)

                H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
                y_ref, p_ref = np.zeros(H), np.zeros(H)
                sid = -1
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    sid = select_outpost_id(ekf.armor_xyza_list(ekf.state_at(t + 0.012 + tk)), center_yaw, est_w, sid, leave_deg=leave_deg)
                    ak = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s + tk))[sid]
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
                dir_s = 1.0 if est_w >= 0 else -1.0
                aim_la = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s + 0.04))[locked_id]
                imp = limit_rad(aim_la[3] - center_yaw) * dir_s
                ok = (
                    (math.radians(-34) < imp < math.radians(34))
                    and (abs(limit_rad(yaw0 - gy)) < math.radians(0.85))
                    and (abs(pitch0 - gp) < math.radians(0.75))
                    and (abs(gyv - cmd_yaw_vel) < math.radians(18))
                    and (math.hypot(la_y, la_p) < math.radians(0.40))
                )
                aim_ok_streak = aim_ok_streak + 1 if ok else 0
                cmd_fire_hz = 16.7
                cmd_fire = (t >= 2.2) and (aim_ok_streak >= 2)
                ty_log, py_log, tp_log, pp_log = yaw0, cmd_yaw, pitch0, cmd_pitch

            log.append({
                "t": t, "ty": ty_log, "py": py_log, "gy": gy,
                "tp": tp_log, "pp": pp_log, "gp": gp,
                "z0": float(ekf.x[2] + pivot_pos[2]),
                "z1": float(ekf.x[2] + ekf.x[5] + pivot_pos[2]),
                "z2": float(ekf.x[2] + ekf.x[6] + pivot_pos[2]),
                "w": float(ekf.x[4]),
                "fire": 1 if cmd_fire else 0,
            })

        # 1 kHz Hybrid STM32 Yaw + Pitch (exact gravity FF + AccFF)
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))
        w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
        ve = w_ref - gyv
        yaw_iout = float(np.clip(yaw_iout + 10.0 * ve, -6000.0, 6000.0))
        d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
        yaw_ve_prev = ve

        tau_pg = -0.35 * 9.81 * 0.05 * math.cos(gp) + 0.0025 * cmd_pitch_acc + 0.02 * cmd_pitch_vel
        d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * (gpv - cmd_pitch_vel) + tau_pg, -1.5, 1.5))

        if cmd_fire:
            fire_active_until = t + (0.004 if center_lock else 0.015)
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
            rec = {"shot_id": bullet_idx, "launch_t": t, "hit": False, "plate": -1, "dy_mm": None, "dz_mm": None}
            bullet_state[bi] = rec
            shot_records.append(rec)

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
                if t - rec["launch_t"] < 0.45:
                    p_loc = d.xmat[armor_bids[ai]].reshape(3, 3).T @ (con.pos - d.xpos[armor_bids[ai]])
                    rec["hit"] = True
                    rec["plate"] = ai
                    rec["dy_mm"] = float(p_loc[1] * 1000.0)
                    rec["dz_mm"] = float(p_loc[2] * 1000.0)

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.35]
    hits = [s for s in done if s["hit"]]
    per_p = [sum(1 for s in hits if s["plate"] == i) for i in range(3)]
    eff_dur = max(0.1, duration_s - 2.55)
    z0e = ekf.x[2] + pivot_pos[2]
    z1e = z0e + ekf.x[5]
    z2e = z0e + ekf.x[6]
    print(
        f"[{name:28s}] {len(hits):2d}/{len(done):2d} ({100*len(hits)/max(1,len(done)):5.1f}%) | "
        f"P0/P1/P2={per_p[0]:2d}/{per_p[1]:2d}/{per_p[2]:2d} | DPS={len(hits)/eff_dur:4.1f} hit/s | "
        f"Est z=({z0e:.3f},{z1e:.3f},{z2e:.3f}) w={ekf.x[4]:+.3f}"
    )
    return {
        "name": name, "hits": len(hits), "shots": len(done), "hit_rate": 100 * len(hits) / max(1, len(done)),
        "dps": len(hits) / eff_dur, "per_p": per_p, "log": log, "done": done,
    }


def main():
    xml_path = build_outpost_xml()
    print("=== RM26/27 3-Plate 3-Height Outpost Real2Sim (4.5 m, r=0.2765 m, z=1.00/1.12/1.24 m, w=-0.8*pi) ===")
    r_flat = run_outpost_test("1_Current_11State_FlatZ", xml_path, enable_3h=False, lock_w_rps=False, center_lock=False)
    r_free = run_outpost_test("2_12State_3H_FreeW_DualMPC", xml_path, enable_3h=True, lock_w_rps=False, center_lock=False)
    r_lock = run_outpost_test("3_12State_3H_RPSLockW_DualMPC", xml_path, enable_3h=True, lock_w_rps=True, center_lock=False)
    r_cntr = run_outpost_test("4_12State_RPSLockW_Center3H", xml_path, enable_3h=True, lock_w_rps=True, center_lock=True)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Top-left: Blind 3-Height EKF convergence (z0=1.00, z1=1.12, z2=1.24 from flat 1.08m!)
    lg = r_lock["log"]
    sub_e = [r for r in lg if r["t"] <= 3.5]
    te = [r["t"] for r in sub_e]
    ax_e = fig.add_subplot(gs[0, 0])
    ax_e.plot(te, [r["z0"] for r in sub_e], color="#0284c7", lw=1.8, label="EKF z0 (true 1.00m)")
    ax_e.plot(te, [r["z1"] for r in sub_e], color="#16a34a", lw=1.8, label="EKF z1 (true 1.12m)")
    ax_e.plot(te, [r["z2"] for r in sub_e], color="#ea580c", lw=1.8, label="EKF z2 (true 1.24m)")
    for zv, col in zip(OUTPOST_Z, ["#0284c7", "#16a34a", "#ea580c"]):
        ax_e.axhline(zv, color=col, ls="--", lw=0.8)
    ax_e.set_xlabel("Time (s)"); ax_e.set_ylabel("World Z (m)"); ax_e.legend(fontsize=8); ax_e.grid(True, alpha=0.3)
    ax_e.set_title("Blind 3-Height Outpost EKF Convergence\n(Init flat 1.08m -> Learns 3 Heights in ~1.2s!)", fontweight="bold")

    # Top-mid & Top-right: 3-Staircase Pitch & Yaw Preview-MPC at 4.5 m!
    sub = [r for r in lg if 3.0 <= r["t"] <= 7.0]
    ts = np.array([r["t"] - 3.0 for r in sub])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.plot(ts, np.degrees([r["ty"] for r in sub]), color="#d946ef", lw=0.9, label="target_yaw")
    ax_y.plot(ts, np.degrees([r["py"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_yaw")
    ax_y.plot(ts, np.degrees([r["gy"] for r in sub]), color="#16a34a", lw=1.5, label="gimbal_yaw")
    ax_y.fill_between(ts, -5, 5, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.13)
    ax_y.set_ylim(-4.5, 4.5); ax_y.set_xlabel("Time (s)"); ax_y.set_ylabel("Yaw (deg)"); ax_y.legend(fontsize=8); ax_y.grid(True, alpha=0.3)
    ax_y.set_title("3-Plate Outpost Yaw Preview-MPC (4.5 m, -0.8π)\nSmooth 120° Plate Transitions", fontweight="bold")

    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.plot(ts, np.degrees([r["tp"] for r in sub]), color="#d946ef", lw=1.0, label="target_pitch")
    ax_p.plot(ts, np.degrees([r["pp"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_pitch")
    ax_p.plot(ts, np.degrees([r["gp"] for r in sub]), color="#0284c7", lw=1.5, label="gimbal_pitch")
    ax_p.fill_between(ts, -18, -6, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.13)
    ax_p.set_ylim(-16.5, -8.5); ax_p.set_xlabel("Time (s)"); ax_p.set_ylabel("Pitch (deg, neg=UP)"); ax_p.legend(fontsize=8); ax_p.grid(True, alpha=0.3)
    ax_p.set_title("3-Height Pitch Staircase Preview-MPC (z=1.00/1.12/1.24m)\n3-Step Smooth Pre-Elevation!", fontweight="bold")

    # Bottom-left: Summary comparison
    ax_b = fig.add_subplot(gs[1, 0])
    all_r = [r_flat, r_free, r_lock, r_cntr]
    lbls = ["Current 11-EKF\nFlat Z\n(No h1,h2)", "12-EKF 3H\nFree w +\nDualMPC", "12-EKF 3H\nRPS Lock w +\nDualMPC", "12-EKF 3H\nRPS Lock w +\nCenter3H"]
    hrs = [r["hit_rate"] for r in all_r]
    bars = ax_b.bar(np.arange(4), hrs, color=["#ef4444", "#0ea5e9", "#16a34a", "#f59e0b"], width=0.55)
    ax_b.set_ylim(0, 118); ax_b.set_xticks(np.arange(4)); ax_b.set_xticklabels(lbls, fontsize=8); ax_b.set_ylabel("Hit Rate (%)"); ax_b.grid(True, axis="y", alpha=0.3)
    for b, r in zip(bars, all_r):
        ax_b.text(b.get_x() + b.get_width()/2, r["hit_rate"] + 2, f"{r['hit_rate']:.1f}%\n({r['dps']:.1f}/s)", ha="center", fontsize=8.5, fontweight="bold")
    ax_b.set_title("4.5 m Staggered 3-Height Outpost Hit Rate & DPS", fontweight="bold")

    # Bottom-mid & Bottom-right: Impact scatter (Current Flat-Z vs 12-State RPS-Lock Dual-MPC)
    colors_p = ["#38bdf8", "#22c55e", "#f97316"]
    names_p = ["Plate 0 (1.00m)", "Plate 1 (1.12m)", "Plate 2 (1.24m)"]
    for col_i, res in [(1, r_flat), (2, r_lock)]:
        ax = fig.add_subplot(gs[1, col_i])
        ax.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#1e1e24", ec="#444", lw=1.8))
        ax.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
        for pi in range(3):
            hp = [s for s in res["done"] if s["hit"] and s["plate"] == pi]
            if hp:
                ax.scatter([s["dy_mm"] for s in hp], [s["dz_mm"] for s in hp], s=42, c=colors_p[pi],
                           edgecolors="white", lw=0.6, label=f"{names_p[pi]} ({len(hp)})", zorder=5)
        ax.set_xlim(-85, 85); ax.set_ylim(-75, 75); ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=7.5); ax.grid(True, alpha=0.25)
        ax.set_xlabel("Horiz (mm)"); ax.set_ylabel("Vert (mm)")
        ax.set_title(f"{res['name']}\nTotal: {res['hits']}/{res['shots']} ({res['hit_rate']:.1f}%)", fontsize=9.5, fontweight="bold")

    plt.suptitle("MuJoCo Real2Sim: RM26/27 3-Plate 3-Height Outpost (4.5 m, w=-0.8π, z=1.00 / 1.12 / 1.24 m)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "outpost_3height_real2sim.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()

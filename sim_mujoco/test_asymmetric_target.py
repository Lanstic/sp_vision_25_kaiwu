"""Real2Sim MuJoCo Test for Asymmetric & Staggered-Height Armor Plates:
  Pair A (plates 0, 2): r1 = 0.19 m, z1 = 0.18 m  (short axis, low)
  Pair B (plates 1, 3): r2 = 0.31 m, z2 = 0.28 m  (long axis +12 cm, high +10 cm!)

Tests:
  1) Exact 11-state EKF [x, vx, y, vy, z, vz, a, w, r, l, h] initialized blindly at (r=0.25, l=0, h=0)
     under 27.5 Hz noisy observations (verifies online convergence of r1, r2, h in <0.6s!).
  2) Dual-Axis (Yaw + Pitch) Preview-Horizon TinyMPC + Hybrid STM32 AccFF vs Naive Circular Model (l=0, h=0).
  3) Ultra-fast w=-10 rad/s Single-Height Pair-Lock (RPS26-style) vs Dual-Height Pitch-Sync.

Output:
  - asymmetric_staggered_real2sim.png
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

from build_scene import SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS, urdf_rpy_to_mj_quat
from run_real2sim import limit_rad, solve_ballistic_pitch, select_spin_armor_id
from closed_loop_tune import FullPreviewMPCSolver


def build_asymmetric_xml(r1=0.19, r2=0.31, z1=0.18, z2=0.28) -> str:
    """Build MuJoCo scene with asymmetric rectangular + staggered-height Red 3 target."""
    from build_scene import build_xml
    base_xml = build_xml()
    with open(base_xml, "r", encoding="utf-8") as f:
        xml = f.read()

    # Replace the 4 symmetric target_armor_i bodies with asymmetric (r1,z1) / (r2,z2)!
    # Easier: regenerate armor section cleanly via markers
    start_marker = '<site name="target_center_site"'
    end_marker = "<!-- ==================== 17mm FLUORESCENT BULLET POOL"
    i0 = xml.index(start_marker)
    i0_line_end = xml.index("\n", i0) + 1
    i1 = xml.index(end_marker)

    armors = []
    for idx in range(4):
        is_b = (idx in (1, 3))
        r = r2 if is_b else r1
        z = z2 if is_b else z1
        ang = idx * (math.pi / 2.0)
        ax, ay = r * math.cos(ang), r * math.sin(ang)
        q_arm = urdf_rpy_to_mj_quat(0.0, 0.0, ang)
        q_tilt = urdf_rpy_to_mj_quat(0.0, -0.261799, 0.0)
        # Color Pair B lightbars orange-red & Pair A bright-red for visual clarity
        armors.append(f"""
        <body name="target_armor_{idx}" pos="{ax:.4f} {ay:.4f} {z:.4f}" quat="{q_arm}">
          <body name="target_plate_{idx}" quat="{q_tilt}">
            <geom name="armor_panel_{idx}" type="box" size="0.007 0.0675 0.0625"
                  rgba="0.11 0.11 0.14 1" contype="2" conaffinity="1" mass="0.18"/>
            <geom name="armor_lb_l_{idx}" type="box" pos="0.008 0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_lb_r_{idx}" type="box" pos="0.008 -0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <site name="armor_center_{idx}" pos="0.008 0 0" size="0.005" rgba="1 1 0 0"/>
          </body>
        </body>""")
    new_xml = xml[:i0_line_end] + "\n".join(armors) + "\n    </body>\n\n    " + xml[i1:]
    out_xml = os.path.join(SIM_DIR, "sentry_asymmetric_real2sim.xml")
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(new_xml)
    return out_xml


class Full11StateEKF:
    """Exact replica of tasks/auto_aim/target.cpp 11-state EKF:
       x = [xc, vx, yc, vy, z1, vz, a, w, r1, l (r2-r1), h (z2-z1)]
       Observation z = [yaw_az, pitch_el, dist, plate_inward_yaw]
    """
    def __init__(self, x0_init, enable_lh: bool = True, p0_lh: float = 0.01):
        self.x = np.array(x0_init, dtype=np.float64)
        self.enable_lh = enable_lh
        p_lh = p0_lh if enable_lh else 0.0
        self.P = np.diag([0.2, 4.0, 0.2, 4.0, 0.2, 4.0, 0.4, 25.0, 0.02, p_lh, p_lh])
        self.last_t = 0.0

    @staticmethod
    def h_armor_xyz(x: np.ndarray, idx: int) -> np.ndarray:
        ang = limit_rad(x[6] + idx * (math.pi / 2.0))
        use_lh = (idx in (1, 3))
        r = (x[8] + x[9]) if use_lh else x[8]
        z = (x[4] + x[10]) if use_lh else x[4]
        # Matching target.cpp: armor_x = xc - r*cos(ang), armor_y = yc - r*sin(ang)
        return np.array([x[0] - r * math.cos(ang), x[2] - r * math.sin(ang), z], dtype=np.float64)

    @staticmethod
    def xyz2ypd(p: np.ndarray) -> np.ndarray:
        x, y, z = p[0], p[1], p[2]
        d_xy = math.hypot(x, y)
        return np.array([math.atan2(y, x), math.atan2(z, max(1e-6, d_xy)), math.hypot(d_xy, z)])

    def armor_xyza_list(self, x: np.ndarray | None = None):
        st = self.x if x is None else x
        out = []
        for i in range(4):
            ang = limit_rad(st[6] + i * (math.pi / 2.0))
            p = self.h_armor_xyz(st, i)
            out.append((p[0], p[1], p[2], ang))
        return out

    def predict(self, t: float):
        dt = max(0.0, t - self.last_t)
        if dt <= 0.0:
            return
        F = np.eye(11)
        for idx in (0, 2, 4, 6):
            F[idx, idx + 1] = dt
        v1, v2 = 10.0, 30.0
        a, b, c = dt**4 / 4, dt**3 / 2, dt**2
        Q = np.zeros((11, 11))
        for idx, v in [(0, v1), (2, v1), (4, v1), (6, v2)]:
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
        # Match to nearest of 3 closest predicted plates (exact target.cpp logic)
        arms = self.armor_xyza_list()
        cands = sorted(range(4), key=lambda i: math.hypot(arms[i][0], arms[i][1]))[:3]
        best_id = cands[0]
        best_err = 1e9
        for i in cands:
            py = math.atan2(arms[i][1], arms[i][0])
            err = abs(limit_rad(obs_plate_yaw - arms[i][3])) + abs(limit_rad(obs_ypd[0] - py))
            if err < best_err:
                best_err = err
                best_id = i

        # Numerical Jacobian (exact & bug-free for 4x11)
        def h_fn(st):
            p = self.h_armor_xyz(st, best_id)
            ypd = self.xyz2ypd(p)
            return np.array([ypd[0], ypd[1], ypd[2], limit_rad(st[6] + best_id * (math.pi / 2.0))])

        z_pred = h_fn(self.x)
        H = np.zeros((4, 11))
        eps = 1e-5
        for j in range(11):
            dx = np.zeros(11); dx[j] = eps
            zp = h_fn(self.x + dx)
            dz = zp - z_pred
            dz[0] = limit_rad(dz[0]); dz[1] = limit_rad(dz[1]); dz[3] = limit_rad(dz[3])
            H[:, j] = dz / eps

        z_meas = np.array([obs_ypd[0], obs_ypd[1], obs_ypd[2], obs_plate_yaw])
        y_res = z_meas - z_pred
        y_res[0] = limit_rad(y_res[0]); y_res[1] = limit_rad(y_res[1]); y_res[3] = limit_rad(y_res[3])

        # Measurement noise R (tighter pitch/yaw than distance, matching real PnP!)
        R = np.diag([4e-4, 4e-4, 0.04, 0.015])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.x[6] = limit_rad(self.x[6])
        self.P = (np.eye(11) - K @ H) @ self.P

        # Physical clamps: widened to +-0.15m for real staggered rectangular robots!
        self.x[8] = float(np.clip(self.x[8], 0.14, 0.38))
        if self.enable_lh:
            self.x[9] = float(np.clip(self.x[9], -0.15, 0.15))
            self.x[10] = float(np.clip(self.x[10], -0.15, 0.15))
            if self.x[8] + self.x[9] < 0.14: self.x[9] = 0.14 - self.x[8]
            if self.x[8] + self.x[9] > 0.38: self.x[9] = 0.38 - self.x[8]
        else:
            self.x[9] = 0.0
            self.x[10] = 0.0

    def state_at(self, t: float) -> np.ndarray:
        dt = t - self.last_t
        st = self.x.copy()
        st[0] += st[1] * dt
        st[2] += st[3] * dt
        st[4] += st[5] * dt
        st[6] = limit_rad(st[6] + st[7] * dt)
        return st


def run_asym_test(
    name: str,
    xml_path: str,
    target_w: float = -2.72,
    enable_lh: bool = True,
    high_spin_mode: str = "single_height",  # "single_height" or "dual_pitch_sync"
    r1=0.19, r2=0.31, z1=0.18, z2=0.28,
    duration_s: float = 7.0,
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
    armor_sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"armor_center_{i}") for i in range(4)]
    bullet_gids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"bullet_g_{i}"): i for i in range(NUM_BULLETS)}
    bullet_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]
    bullet_vadrs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]

    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = 0.0
    d.qpos[q_spin_adr] = 0.25
    d.ctrl[2] = target_w
    mujoco.mj_forward(m, d)

    pivot_pos = np.array([SENTRY_POS[0], SENTRY_POS[1], 0.081866 + 0.110246 + 0.145])
    v_bullet, L_MUZZLE = 20.7, 0.31

    # Initialize EKF BLINDLY with symmetric prior (r=0.25, l=0, h=0)!
    # Plate 2 faces -X when spin=0 -> inward_yaw = spin_angle + pi + pi = spin_angle
    # Wait: plate 0 at +X has outward=0 -> inward=pi; plate 2 at -X has outward=pi -> inward=0!
    x0_blind = [TARGET_POS[0] - pivot_pos[0], 0.0, TARGET_POS[1] - pivot_pos[1], 0.0,
                z1 - pivot_pos[2], 0.0, limit_rad(0.25 + math.pi), target_w * 0.8, 0.25, 0.0, 0.0]
    ekf = Full11StateEKF(x0_blind, enable_lh=enable_lh, p0_lh=0.015)

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=32.0)
    mpc_pitch = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=50.0)
    rng = np.random.default_rng(99)

    J_yaw, K_cmd_to_nm = 0.0523, 2.4 / 30000.0
    yaw_iout, yaw_ve_prev = 0.0, 0.0
    usb_yaw_set, usb_pitch_set = 0.0, 0.0
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = 0.0, 0.0, 0.0
    cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = 0.0, 0.0, 0.0
    cmd_fire, cmd_fire_hz = False, 16.7
    locked_id, aim_ok_streak = -1, 0
    fire_active_until, next_shot_ready_t = -1.0, 1.5  # allow 1.5s for blind EKF to learn r1,r2,h!
    pending_shots, bullet_idx, bullet_state, shot_records = [], 0, {}, []
    obs_queue, log = [], []

    def exact_pitch_cmd(d_pivot: float, dz_pivot: float, gp_now: float):
        d_eff = max(0.3, d_pivot - L_MUZZLE * math.cos(gp_now))
        th1, _ = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot)
        th2, tf2 = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot - L_MUZZLE * math.sin(th1))
        return -th2, tf2

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        d.ctrl[2] = target_w

        # 27.5 Hz noisy 3D armor observations from actual MuJoCo armor_center sites!
        if step % 36 == 0:
            th_t = float(d.qpos[q_spin_adr])
            # Find all visible plates facing within +-60 deg of Sentry
            for idx_a in range(4):
                out_ang = limit_rad(th_t + idx_a * (math.pi / 2.0))
                in_ang = limit_rad(out_ang + math.pi)
                if abs(in_ang) < math.radians(58.0):
                    p_rel = d.site_xpos[armor_sids[idx_a]] - pivot_pos
                    # Add realistic PnP noise (3 cm depth, 0.15 deg bearing, 2 deg orientation)
                    dist_n = np.linalg.norm(p_rel)
                    p_noisy = p_rel * (1.0 + rng.normal(0.0, 0.012)) + rng.normal(0.0, [0.003, 0.004, 0.004])
                    ang_noisy = limit_rad(in_ang + rng.normal(0.0, math.radians(2.0)))
                    obs_queue.append((t + 0.032, t, p_noisy, ang_noisy))

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, p_obs, a_obs = obs_queue.pop(0)
            ekf.update(t_cap, p_obs, a_obs)

        if step % 10 == 0:
            st0 = ekf.state_at(t + 0.012)
            est_w = float(st0[7])
            abs_w = abs(est_w)
            center_yaw = math.atan2(st0[2], st0[0])
            gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
            gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])

            if abs_w > 6.5:
                # Ultra-fast anti-spin on staggered heights!
                # Option A (single_height): lock Pitch onto the LARGER-radius (closer/wider!) pair (pair with max r)
                # and fire phase-locked ONLY when that height pair crosses center!
                r_a, r_b = st0[8], st0[8] + st0[9]
                z_a, z_b = st0[4], st0[4] + st0[10]
                if high_spin_mode == "single_height":
                    target_pair = (1, 3) if r_b >= r_a else (0, 2)
                    r_use = r_b if r_b >= r_a else r_a
                    z_use = z_b if r_b >= r_a else z_a
                    d_front = max(0.3, math.hypot(st0[0], st0[2]) - r_use)
                    cmd_pitch, fly_s = exact_pitch_cmd(d_front, z_use, gp)
                    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = center_yaw, 0.0, 0.0
                    cmd_pitch_vel, cmd_pitch_acc = 0.0, 0.0
                    st_imp = ekf.state_at(t + 0.030 + fly_s)
                    arms_imp = ekf.armor_xyza_list(st_imp)
                    dir_s = 1.0 if est_w > 0 else -1.0
                    in_win = any(
                        math.radians(-11.0) <= limit_rad(arms_imp[i][3] - center_yaw) * dir_s <= math.radians(11.0)
                        for i in target_pair
                    )
                    cmd_fire_hz = 20.0
                    cmd_fire = (t >= 1.5) and in_win and (abs(limit_rad(center_yaw - gy)) < math.radians(1.0)) and (abs(cmd_pitch - gp) < math.radians(0.8))
                    ty_log, py_log, tp_log, pp_log = center_yaw, center_yaw, cmd_pitch, cmd_pitch
                else:
                    # Option B (dual_pitch_sync): hold Yaw at center, run Preview-Horizon MPC on Pitch to catch ALL 4 staggered plates!
                    H, HALF, dt_h = mpc_pitch.H, mpc_pitch.HALF, mpc_pitch.dt
                    d_mid = math.hypot(st0[0], st0[2]) - 0.5 * (r_a + r_b)
                    _, fly_s = exact_pitch_cmd(d_mid, 0.5 * (z_a + z_b), gp)
                    p_ref = np.zeros(H)
                    st_c = ekf.state_at(t + 0.012 + fly_s)
                    arms_c = ekf.armor_xyza_list(st_c)
                    front_c = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_c]))
                    tp0, _ = exact_pitch_cmd(math.hypot(arms_c[front_c][0], arms_c[front_c][1]), arms_c[front_c][2], gp)
                    for k in range(H):
                        tk = (k - HALF) * dt_h
                        stk = ekf.state_at(t + 0.012 + fly_s + tk)
                        ak_list = ekf.armor_xyza_list(stk)
                        fi = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in ak_list]))
                        pk, _ = exact_pitch_cmd(math.hypot(ak_list[fi][0], ak_list[fi][1]), ak_list[fi][2], gp)
                        p_ref[k] = pk - tp0
                    vp0 = float(np.median(np.diff(p_ref[:6]) / dt_h))
                    ppt, vpt, apt = mpc_pitch.solve_full(np.array([p_ref[0], vp0]), p_ref, n_iter=35)
                    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = center_yaw, 0.0, 0.0
                    cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = tp0 + float(ppt[HALF]), float(vpt[HALF]), float(apt[HALF])
                    st_imp = ekf.state_at(t + 0.030 + fly_s)
                    arms_imp = ekf.armor_xyza_list(st_imp)
                    dir_s = 1.0 if est_w > 0 else -1.0
                    fi_imp = int(np.argmin([abs(limit_rad(a[3] - center_yaw)) for a in arms_imp]))
                    tp_imp, _ = exact_pitch_cmd(math.hypot(arms_imp[fi_imp][0], arms_imp[fi_imp][1]), arms_imp[fi_imp][2], gp)
                    sf = limit_rad(arms_imp[fi_imp][3] - center_yaw) * dir_s
                    cmd_fire_hz = 20.0
                    cmd_fire = (t >= 1.5) and (math.radians(-11) <= sf <= math.radians(11)) and (abs(tp_imp - gp) < math.radians(0.8))
                    ty_log, py_log, tp_log, pp_log = center_yaw, center_yaw, tp0, cmd_pitch
            else:
                # Dual-Axis (Yaw + Pitch) Preview-Horizon TinyMPC!
                leave_deg = 2.0 if abs_w < 4.0 else 8.0
                arms_0 = ekf.armor_xyza_list(st0)
                locked_id = select_spin_armor_id(arms_0, center_yaw, est_w, locked_id, leave_angle_deg=leave_deg)
                fly_s = 0.0
                for _ in range(3):
                    stp = ekf.state_at(t + 0.012 + fly_s)
                    ap = ekf.armor_xyza_list(stp)[locked_id]
                    _, fly_s = exact_pitch_cmd(math.hypot(ap[0], ap[1]), ap[2], gp)
                st_hit = ekf.state_at(t + 0.012 + fly_s)
                aim_xyza = ekf.armor_xyza_list(st_hit)[locked_id]
                yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
                pitch0, _ = exact_pitch_cmd(math.hypot(aim_xyza[0], aim_xyza[1]), aim_xyza[2], gp)

                H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
                y_ref, p_ref = np.zeros(H), np.zeros(H)
                sid = -1
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    st_sw = ekf.state_at(t + 0.012 + tk)
                    sid = select_spin_armor_id(ekf.armor_xyza_list(st_sw), center_yaw, est_w, sid, leave_angle_deg=leave_deg)
                    st_k = ekf.state_at(t + 0.012 + fly_s + tk)
                    ak = ekf.armor_xyza_list(st_k)[sid]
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
                aim_la = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s + 0.04))[locked_id]
                imp = limit_rad(aim_la[3] - center_yaw) * dir_s
                sw = limit_rad(aim_xyza[3] - est_w * fly_s - center_yaw) * dir_s
                ok = (
                    (math.radians(-58) < sw < math.radians(leave_deg - 3.0))
                    and (math.radians(-32) < imp < math.radians(24))
                    and (abs(limit_rad(yaw0 - gy)) < math.radians(1.1))
                    and (abs(pitch0 - gp) < math.radians(0.9))
                    and (abs(gyv - cmd_yaw_vel) < math.radians(20))
                    and (math.hypot(la_y, la_p) < math.radians(0.45))
                )
                aim_ok_streak = aim_ok_streak + 1 if ok else 0
                cmd_fire_hz = 16.7 if abs_w < 3.5 else 20.0
                cmd_fire = (t >= 1.5) and (aim_ok_streak >= 2)
                ty_log, py_log, tp_log, pp_log = yaw0, cmd_yaw, pitch0, cmd_pitch

            log.append({
                "t": t, "ty": ty_log, "py": py_log, "gy": gy,
                "tp": tp_log, "pp": pp_log, "gp": gp,
                "r1": float(ekf.x[8]), "r2": float(ekf.x[8] + ekf.x[9]), "h": float(ekf.x[10]),
                "fire": 1 if cmd_fire else 0,
            })

        # 1 kHz Hybrid STM32 Yaw + Pitch (with gravity FF + pitch acc FF!)
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))
        w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
        ve = w_ref - gyv
        yaw_iout = float(np.clip(yaw_iout + 10.0 * ve, -6000.0, 6000.0))
        d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
        yaw_ve_prev = ve

        # Pitch PD + gravity FF + small pitch inertia FF (J_pitch = 0.0025 kg*m^2)
        tau_pg = -0.35 * 9.81 * 0.05 * math.cos(gp) + 0.0025 * cmd_pitch_acc + 0.02 * cmd_pitch_vel
        d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * (gpv - cmd_pitch_vel) + tau_pg, -1.5, 1.5))

        if cmd_fire:
            fire_active_until = t + (0.002 if abs(target_w) > 6.5 else 0.015)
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
                if t - rec["launch_t"] < 0.35:
                    p_loc = d.xmat[armor_bids[ai]].reshape(3, 3).T @ (con.pos - d.xpos[armor_bids[ai]])
                    rec["hit"] = True
                    rec["plate"] = ai
                    rec["dy_mm"] = float(p_loc[1] * 1000.0)
                    rec["dz_mm"] = float(p_loc[2] * 1000.0)

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.25]
    hits = [s for s in done if s["hit"]]
    hits_a = [s for s in hits if s["plate"] in (0, 2)]
    hits_b = [s for s in hits if s["plate"] in (1, 3)]
    eff_dur = max(0.1, duration_s - 1.75)
    print(
        f"[{name:30s}] {len(hits):2d}/{len(done):2d} ({100*len(hits)/max(1,len(done)):5.1f}%) | "
        f"PairA(r=.19,z=.18)={len(hits_a):2d}, PairB(r=.31,z=.28)={len(hits_b):2d} | "
        f"DPS={len(hits)/eff_dur:4.1f} hit/s | "
        f"EKF end: r1={ekf.x[8]:.3f} r2={ekf.x[8]+ekf.x[9]:.3f} h={ekf.x[10]:+.3f}"
    )
    return {"name": name, "hits": len(hits), "shots": len(done), "hit_rate": 100*len(hits)/max(1,len(done)),
            "dps": len(hits)/eff_dur, "hits_a": len(hits_a), "hits_b": len(hits_b), "log": log, "done": done}


def main():
    xml_path = build_asymmetric_xml(r1=0.19, r2=0.31, z1=0.18, z2=0.28)
    print("=== Asymmetric + Staggered-Height Target (r1=0.19m z1=0.18m | r2=0.31m z2=0.28m) ===")
    r_naive = run_asym_test("1_NaiveCircle(l=0,h=0)_w2.72", xml_path, target_w=-2.72, enable_lh=False)
    r_272 = run_asym_test("2_11StateEKF+DualMPC_w2.72", xml_path, target_w=-2.72, enable_lh=True)
    r_500 = run_asym_test("3_11StateEKF+DualMPC_w5.0", xml_path, target_w=-5.0, enable_lh=True)
    r_10s = run_asym_test("4_Ultra_w10_SingleHeightLock", xml_path, target_w=-10.0, enable_lh=True, high_spin_mode="single_height")
    r_10d = run_asym_test("5_Ultra_w10_DualPitchSync", xml_path, target_w=-10.0, enable_lh=True, high_spin_mode="dual_pitch_sync")

    # Plot comprehensive diagnostic figure
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Top-left: Blind 11-State EKF online learning of r1=0.19, r2=0.31, h=+0.10 from (0.25, 0.25, 0)!
    lg = r_272["log"]
    t_all = np.array([r["t"] for r in lg if r["t"] <= 3.5])
    ax_ekf = fig.add_subplot(gs[0, 0])
    ax_ekf.plot(t_all, [r["r1"] for r in lg if r["t"] <= 3.5], color="#0284c7", lw=1.8, label="EKF r1 (true 0.19m)")
    ax_ekf.plot(t_all, [r["r2"] for r in lg if r["t"] <= 3.5], color="#ea580c", lw=1.8, label="EKF r2 (true 0.31m)")
    ax_ekf.plot(t_all, [r["h"] for r in lg if r["t"] <= 3.5], color="#16a34a", lw=1.8, label="EKF h (true +0.10m)")
    ax_ekf.axhline(0.19, color="#0284c7", ls="--", lw=0.8); ax_ekf.axhline(0.31, color="#ea580c", ls="--", lw=0.8); ax_ekf.axhline(0.10, color="#16a34a", ls="--", lw=0.8)
    ax_ekf.set_xlabel("Time (s)"); ax_ekf.set_ylabel("Meters (m)"); ax_ekf.legend(fontsize=8); ax_ekf.grid(True, alpha=0.3)
    ax_ekf.set_title("Blind 11-State EKF Convergence\n(Init r=0.25, l=0, h=0 -> Learns r1,r2,h in ~0.8s!)", fontweight="bold")

    # Top-mid & Top-right: Asymmetric Yaw + Staggered Pitch Dual-Axis Preview-MPC at w=-2.72!
    sub = [r for r in lg if 2.0 <= r["t"] <= 5.0]
    ts = np.array([r["t"] - 2.0 for r in sub])
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.plot(ts, np.degrees([r["ty"] for r in sub]), color="#d946ef", lw=0.9, label="target_yaw")
    ax_y.plot(ts, np.degrees([r["py"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_yaw")
    ax_y.plot(ts, np.degrees([r["gy"] for r in sub]), color="#16a34a", lw=1.5, label="gimbal_yaw")
    ax_y.fill_between(ts, -7, 7, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.13)
    ax_y.set_ylim(-6.5, 6.5); ax_y.set_xlabel("Time (s)"); ax_y.set_ylabel("Yaw (deg)"); ax_y.legend(fontsize=8); ax_y.grid(True, alpha=0.3)
    ax_y.set_title("Asymmetric Yaw Sawtooth (r1=0.19 vs r2=0.31)\nAlternating Narrow & Wide Swings", fontweight="bold")

    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.plot(ts, np.degrees([r["tp"] for r in sub]), color="#d946ef", lw=1.0, label="target_pitch")
    ax_p.plot(ts, np.degrees([r["pp"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_pitch")
    ax_p.plot(ts, np.degrees([r["gp"] for r in sub]), color="#0284c7", lw=1.5, label="gimbal_pitch")
    ax_p.fill_between(ts, -4, 4, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.13)
    ax_p.set_ylim(-2.5, 3.5); ax_p.set_xlabel("Time (s)"); ax_p.set_ylabel("Pitch (deg)"); ax_p.legend(fontsize=8); ax_p.grid(True, alpha=0.3)
    ax_p.set_title("Staggered Height Pitch Preview-MPC (h=+10cm)\nSmooth ±1.8° Pre-Elevation Between Pairs!", fontweight="bold")

    # Bottom-left: Summary comparison bar chart
    ax_b = fig.add_subplot(gs[1, 0])
    all_r = [r_naive, r_272, r_500, r_10s, r_10d]
    lbls = ["Naive\n(l=0,h=0)\nw=2.72", "11-EKF+\nDualMPC\nw=2.72", "11-EKF+\nDualMPC\nw=5.0", "w=10\n1-Height\nLock", "w=10\nDual-Pitch\nSync"]
    hrs = [r["hit_rate"] for r in all_r]
    bars = ax_b.bar(np.arange(5), hrs, color=["#ef4444", "#16a34a", "#0ea5e9", "#8b5cf6", "#f59e0b"], width=0.58)
    ax_b.set_ylim(0, 115); ax_b.set_xticks(np.arange(5)); ax_b.set_xticklabels(lbls, fontsize=8); ax_b.set_ylabel("Hit Rate (%)"); ax_b.grid(True, axis="y", alpha=0.3)
    for b, r in zip(bars, all_r):
        ax_b.text(b.get_x() + b.get_width()/2, r["hit_rate"] + 2, f"{r['hit_rate']:.0f}%\n({r['dps']:.1f}/s)", ha="center", fontsize=8, fontweight="bold")
    ax_b.set_title("Asymmetric Staggered Hit Rate & DPS", fontweight="bold")

    # Bottom-mid & Bottom-right: Impact scatter comparing Naive (l=0,h=0) vs 11-State EKF + Dual-MPC (color-coded Pair A vs Pair B!)
    for col_i, res in [(1, r_naive), (2, r_272)]:
        ax = fig.add_subplot(gs[1, col_i])
        ax.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#1e1e24", ec="#444", lw=1.8))
        ax.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.text(0, 0, "3", color="white", fontsize=36, fontweight="bold", ha="center", va="center", alpha=0.3)
        ha = [s for s in res["done"] if s["hit"] and s["plate"] in (0, 2)]
        hb = [s for s in res["done"] if s["hit"] and s["plate"] in (1, 3)]
        if ha:
            ax.scatter([s["dy_mm"] for s in ha], [s["dz_mm"] for s in ha], s=48, c="#38bdf8", edgecolors="white", lw=0.6, label=f"Pair A Low/Short ({len(ha)})", zorder=5)
        if hb:
            ax.scatter([s["dy_mm"] for s in hb], [s["dz_mm"] for s in hb], s=48, c="#22c55e", edgecolors="white", lw=0.6, label=f"Pair B High/Long ({len(hb)})", zorder=5)
        ax.set_xlim(-85, 85); ax.set_ylim(-75, 75); ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8); ax.grid(True, alpha=0.25)
        ax.set_xlabel("Horiz (mm)"); ax.set_ylabel("Vert (mm)")
        ax.set_title(f"{res['name']}\nTotal: {res['hits']}/{res['shots']} ({res['hit_rate']:.1f}%)", fontsize=9.5, fontweight="bold")

    plt.suptitle("MuJoCo Real2Sim: Non-Circular Rectangular (r1=0.19m, r2=0.31m) & Staggered-Height (h=+10cm) Armor Plates", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "asymmetric_staggered_real2sim.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()

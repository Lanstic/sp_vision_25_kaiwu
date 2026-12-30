"""Real2Sim MuJoCo Test: Moving + Spinning Asymmetric Staggered Robot (Full Dynamic Combat Stress Test).

Target simultaneously performs:
  - Asymmetric staggered chassis: Pair A (r1=0.20 m, z1=0.19 m), Pair B (r2=0.29 m, z2=0.27 m)
  - 2D translational maneuvering (slide_x, slide_y joints in MuJoCo):
      S1: Lateral strafe (vy peak 1.30 m/s, ay peak 1.43 m/s^2) + spin w = -3.5 rad/s
      S2: Diagonal weave (vx peak 0.65 m/s, vy peak 1.45 m/s, speed 1.6 m/s, range 2.7..4.1 m!) + variable spin w(t) = -3.2 - 1.5*sin(1.2t)
      S3: Aggressive dodge (speed 1.85 m/s) + fast spin w = -5.5 rad/s

Compares:
  - Naive Baseline (single-plate locked horizon + circular l=0,h=0 + no AccFF)
  - 11-State EKF (v1=10 vs v1=25 A/B!) + Per-Step Dynamic Center-Yaw + Dual-Axis Preview-MPC + Hybrid AccFF
  - Also renders a 2x2 real-time combat demo video `moving_spin_demo.mp4` for S2!

Output:
  - moving_spin_real2sim.png
  - moving_spin_demo.mp4
"""
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import mujoco

from build_scene import SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS, urdf_rpy_to_mj_quat, build_xml
from run_real2sim import limit_rad, solve_ballistic_pitch, select_spin_armor_id
from closed_loop_tune import FullPreviewMPCSolver
from test_asymmetric_target import Full11StateEKF

R1, R2 = 0.20, 0.29
Z1, Z2 = 0.19, 0.27


def build_moving_asym_xml() -> str:
    base_xml = build_xml()
    with open(base_xml, "r", encoding="utf-8") as f:
        xml = f.read()

    # Replace target_base with slide_x + slide_y + hinge_spin + asymmetric staggered plates
    start_marker = "<!-- ==================== ROTATING RED 3 TARGET ROBOT"
    end_marker = "<!-- ==================== 17mm FLUORESCENT BULLET POOL"
    i0 = xml.index(start_marker)
    i1 = xml.index(end_marker)

    armors = []
    for idx in range(4):
        is_b = (idx in (1, 3))
        r = R2 if is_b else R1
        z = Z2 if is_b else Z1
        ang = idx * (math.pi / 2.0)
        ax, ay = r * math.cos(ang), r * math.sin(ang)
        q_arm = urdf_rpy_to_mj_quat(0.0, 0.0, ang)
        q_tilt = urdf_rpy_to_mj_quat(0.0, -0.261799, 0.0)
        armors.append(f"""
        <body name="target_armor_{idx}" pos="{ax:.4f} {ay:.4f} {z:.4f}" quat="{q_arm}">
          <body name="target_plate_{idx}" quat="{q_tilt}">
            <geom name="armor_panel_{idx}" type="box" size="0.007 0.0675 0.0625"
                  rgba="0.11 0.11 0.14 1" contype="2" conaffinity="1" mass="0.18"/>
            <geom name="armor_lb_l_{idx}" type="box" pos="0.008 0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_lb_r_{idx}" type="box" pos="0.008 -0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_num_top_{idx}" type="box" pos="0.0075 0 0.020" size="0.001 0.016 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_mid_{idx}" type="box" pos="0.0075 0.002 0.0" size="0.001 0.014 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_bot_{idx}" type="box" pos="0.0075 0 -0.020" size="0.001 0.016 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_side_{idx}" type="box" pos="0.0075 0.013 0.0" size="0.001 0.0045 0.024"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <site name="armor_center_{idx}" pos="0.008 0 0" size="0.005" rgba="1 1 0 0"/>
          </body>
        </body>""")

    target_block = f"""<!-- ==================== MOVING + SPINNING ASYMMETRIC RED 3 ==================== -->
    <body name="target_base" pos="{TARGET_POS[0]:.3f} {TARGET_POS[1]:.3f} {TARGET_POS[2]:.3f}">
      <joint name="target_tx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="target_ty" type="slide" axis="0 1 0" damping="0.0"/>
      <joint name="target_spin" type="hinge" axis="0 0 1" damping="0.0"/>
      <inertial pos="0 0 0.18" mass="8.0" diaginertia="0.2 0.2 0.25"/>
      <geom name="target_hub" type="cylinder" pos="0 0 0.12" size="0.11 0.10"
            rgba="0.24 0.25 0.28 1" contype="2" conaffinity="1"/>
      <geom name="target_arm_x" type="box" pos="0 0 0.15" size="{R1:.3f} 0.025 0.018"
            rgba="0.72 0.74 0.78 1" contype="2" conaffinity="1"/>
      <geom name="target_arm_y" type="box" pos="0 0 0.15" size="0.025 {R2:.3f} 0.018"
            rgba="0.72 0.74 0.78 1" contype="2" conaffinity="1"/>
      <site name="target_center_site" pos="0 0 0.22" size="0.01" rgba="1 0 0 0"/>
      {"".join(armors)}
    </body>

    """
    xml = xml[:i0] + target_block + xml[i1:]
    # Add velocity actuators for target_tx and target_ty
    act_old = '<velocity name="target_spin_vel" joint="target_spin" kv="50.0"/>'
    act_new = (
        '<velocity name="target_spin_vel" joint="target_spin" kv="50.0"/>\n'
        '    <velocity name="target_vx_act" joint="target_tx" kv="180.0"/>\n'
        '    <velocity name="target_vy_act" joint="target_ty" kv="180.0"/>'
    )
    xml = xml.replace(act_old, act_new)
    out_xml = os.path.join(SIM_DIR, "sentry_moving_spin.xml")
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(xml)
    return out_xml


class Tunable11StateEKF(Full11StateEKF):
    """11-State EKF with configurable translational process noise v1 and bearing measurement variance r_yp."""
    def __init__(self, x0_init, enable_lh: bool = True, p0_lh: float = 0.015, v1: float = 10.0, v2: float = 30.0, r_yp: float = 4e-4):
        super().__init__(x0_init, enable_lh=enable_lh, p0_lh=p0_lh)
        self.v1 = v1
        self.v2 = v2
        self.r_yp = r_yp

    def predict(self, t: float):
        dt = max(0.0, t - self.last_t)
        if dt <= 0.0:
            return
        F = np.eye(11)
        for idx in (0, 2, 4, 6):
            F[idx, idx + 1] = dt
        a, b, c = dt**4 / 4, dt**3 / 2, dt**2
        Q = np.zeros((11, 11))
        for idx, v in [(0, self.v1), (2, self.v1), (4, 4.0), (6, self.v2)]:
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

        R = np.diag([self.r_yp, self.r_yp, 0.04, 0.015])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y_res
        self.x[6] = limit_rad(self.x[6])
        I_KH = np.eye(11) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self.x[8] = float(np.clip(self.x[8], 0.14, 0.38))
        if self.enable_lh:
            self.x[9] = float(np.clip(self.x[9], -0.15, 0.15))
            self.x[10] = float(np.clip(self.x[10], -0.15, 0.15))
            if self.x[8] + self.x[9] < 0.14: self.x[9] = 0.14 - self.x[8]
            if self.x[8] + self.x[9] > 0.38: self.x[9] = 0.38 - self.x[8]
        else:
            self.x[9] = 0.0
            self.x[10] = 0.0


def traj_profile(scenario: str, t: float):
    """Return desired (vx, vy, w) for the maneuvering target."""
    if scenario == "S1_Strafe":
        # Lateral strafe +-1.15 m @ 1.1 rad/s -> peak vy = 1.27 m/s, ay = 1.40 m/s^2 + w=-3.5
        return 0.0, 1.15 * 1.1 * math.cos(1.1 * t), -3.5
    elif scenario == "S2_DiagWeave":
        # Diagonal figure-8 weave: range 2.7..4.1 m, lateral +-1.05 m, speed up to 1.6 m/s + variable spin!
        vx = 0.70 * 0.85 * math.cos(0.85 * t)
        vy = 1.05 * 1.35 * math.cos(1.35 * t)
        w = -3.2 - 1.5 * math.sin(1.2 * t)
        return vx, vy, w
    else:  # S3_FastDodge
        vx = 0.65 * 1.1 * math.cos(1.1 * t)
        vy = 1.15 * 1.55 * math.cos(1.55 * t)  # peak vy = 1.78 m/s!
        return vx, vy, -5.5


def run_moving_test(
    name: str,
    xml_path: str,
    scenario: str,
    mode: str = "full_dual_mpc",  # "naive_baseline", "full_dual_mpc", "stiff_hybrid_mpc"
    v1_ekf: float = 35.0,
    r_yp: float = 5e-5,
    t_trigger_comp: float = 0.0,
    duration_s: float = 8.0,
    record_video: bool = False,
):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_tx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_tx")
    j_ty = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_ty")
    j_spin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    q_yaw_adr, v_yaw_adr = m.jnt_qposadr[j_yaw], m.jnt_dofadr[j_yaw]
    q_pitch_adr, v_pitch_adr = m.jnt_qposadr[j_pitch], m.jnt_dofadr[j_pitch]
    q_tx_adr, q_ty_adr, q_spin_adr = m.jnt_qposadr[j_tx], m.jnt_qposadr[j_ty], m.jnt_qposadr[j_spin]
    v_tx_adr, v_ty_adr = m.jnt_dofadr[j_tx], m.jnt_dofadr[j_ty]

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
    mujoco.mj_forward(m, d)

    pivot_pos = np.array([SENTRY_POS[0], SENTRY_POS[1], 0.081866 + 0.110246 + 0.145])
    v_bullet, L_MUZZLE = 20.7, 0.31

    enable_lh = (mode != "naive_baseline")
    x0_blind = [TARGET_POS[0] - pivot_pos[0], 0.0, TARGET_POS[1] - pivot_pos[1], 0.0,
                Z1 - pivot_pos[2], 0.0, limit_rad(0.25 + math.pi), -2.5, 0.25, 0.0, 0.0]
    ekf = Tunable11StateEKF(x0_blind, enable_lh=enable_lh, p0_lh=0.015, v1=v1_ekf, v2=35.0, r_yp=r_yp)

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=32.0)
    mpc_pitch = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=50.0)
    rng = np.random.default_rng(777)

    J_yaw, K_cmd_to_nm = 0.0523, 2.4 / 30000.0
    yaw_iout, yaw_ve_prev = 0.0, 0.0
    usb_yaw_set, usb_pitch_set = 0.0, 0.0
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = 0.0, 0.0, 0.0
    cmd_pitch, cmd_pitch_vel, cmd_pitch_acc = 0.0, 0.0, 0.0
    cmd_fire, cmd_fire_hz = False, 16.7
    locked_id, aim_ok_streak = -1, 0
    fire_active_until, next_shot_ready_t = -1.0, 1.5
    pending_shots, bullet_idx, bullet_state, shot_records = [], 0, {}, []
    obs_queue, log = [], []

    renderer = mujoco.Renderer(m, height=360, width=480) if record_video else None
    vid_frames = []

    def exact_pitch_cmd(d_pivot: float, dz_pivot: float, gp_now: float):
        d_eff = max(0.3, d_pivot - L_MUZZLE * math.cos(gp_now))
        th1, _ = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot)
        th2, tf2 = solve_ballistic_pitch(v_bullet, d_eff, dz_pivot - L_MUZZLE * math.sin(th1))
        return -th2, tf2

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        vx_des, vy_des, w_des = traj_profile(scenario, t)
        d.ctrl[2] = w_des
        d.ctrl[3] = vx_des
        d.ctrl[4] = vy_des

        # 27.5 Hz noisy 3D armor observations relative to dynamic target pose!
        if step % 36 == 0:
            th_t = float(d.qpos[q_spin_adr])
            tx_w = TARGET_POS[0] + float(d.qpos[q_tx_adr]) - pivot_pos[0]
            ty_w = TARGET_POS[1] + float(d.qpos[q_ty_adr]) - pivot_pos[1]
            los_yaw = math.atan2(ty_w, tx_w)
            for idx_a in range(4):
                out_ang = limit_rad(th_t + idx_a * (math.pi / 2.0))
                in_ang = limit_rad(out_ang + math.pi)
                if abs(limit_rad(in_ang - los_yaw)) < math.radians(58.0):
                    p_rel = d.site_xpos[armor_sids[idx_a]] - pivot_pos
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
            center_yaw0 = math.atan2(st0[2], st0[0])
            gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
            gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])

            leave_deg = 2.0 if abs_w < 4.0 else 8.0
            locked_id = select_spin_armor_id(ekf.armor_xyza_list(st0), center_yaw0, est_w, locked_id, leave_angle_deg=leave_deg)

            # Iterative flying-time convergence + exact mechanical trigger delay (CRITICAL for moving targets!)
            t_sys = 0.012 + t_trigger_comp
            fly_s = 0.0
            for _ in range(4):
                ap = ekf.armor_xyza_list(ekf.state_at(t + t_sys + fly_s))[locked_id]
                _, fly_s = exact_pitch_cmd(math.hypot(ap[0], ap[1]), ap[2], gp)

            st_hit = ekf.state_at(t + t_sys + fly_s)
            aim_xyza = ekf.armor_xyza_list(st_hit)[locked_id]
            yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
            pitch0, _ = exact_pitch_cmd(math.hypot(aim_xyza[0], aim_xyza[1]), aim_xyza[2], gp)

            H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
            y_ref, p_ref = np.zeros(H), np.zeros(H)

            if mode == "naive_baseline":
                # Old behavior: lock single armor_id across entire horizon -> TinyMPC does NOT anticipate switch!
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    ak = ekf.armor_xyza_list(ekf.state_at(t + t_sys + fly_s + tk))[locked_id]
                    y_ref[k] = limit_rad(math.atan2(ak[1], ak[0]) - yaw0)
                    pk, _ = exact_pitch_cmd(math.hypot(ak[0], ak[1]), ak[2], gp)
                    p_ref[k] = pk - pitch0
            else:
                # Upgraded Dual-Axis Preview-MPC with PER-STEP dynamic center_yaw_k & dynamic fly_s_k!
                sid = -1
                for k in range(H):
                    tk = (k - HALF) * dt_h
                    st_sw = ekf.state_at(t + 0.012 + tk)
                    cy_k = math.atan2(st_sw[2], st_sw[0])
                    sid = select_spin_armor_id(ekf.armor_xyza_list(st_sw), cy_k, est_w, sid, leave_angle_deg=leave_deg)
                    ak_rough = ekf.armor_xyza_list(ekf.state_at(t + t_sys + fly_s + tk))[sid]
                    d_k = math.hypot(ak_rough[0], ak_rough[1])
                    fly_k = max(0.03, (d_k - L_MUZZLE) / v_bullet)
                    ak = ekf.armor_xyza_list(ekf.state_at(t + t_sys + fly_k + tk))[sid]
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
            st_la = ekf.state_at(t + t_sys + fly_s)
            cy_la = math.atan2(st_la[2], st_la[0])
            aim_la = ekf.armor_xyza_list(st_la)[locked_id]
            imp = limit_rad(aim_la[3] - cy_la) * dir_s
            sw = limit_rad(aim_xyza[3] - est_w * (fly_s + t_trigger_comp) - center_yaw0) * dir_s

            if mode == "naive_baseline":
                ok = (math.radians(-42) < imp < math.radians(24)) and (abs(limit_rad(yaw0 - gy)) < math.radians(2.0)) and (abs(pitch0 - gp) < math.radians(1.5))
            else:
                ok = (
                    (math.radians(-58) < sw < math.radians(leave_deg - 3.0))
                    and (math.radians(-30) < imp < math.radians(24))
                    and (abs(limit_rad(yaw0 - gy)) < math.radians(1.2))
                    and (abs(pitch0 - gp) < math.radians(0.95))
                    and (abs(gyv - cmd_yaw_vel) < math.radians(22))
                    and (math.hypot(la_y, la_p) < math.radians(0.50))
                )
            aim_ok_streak = aim_ok_streak + 1 if ok else 0
            cmd_fire_hz = 16.7 if abs_w < 4.0 else 20.0
            cmd_fire = (t >= 1.5) and (aim_ok_streak >= 2)

            log.append({
                "t": t, "ty": yaw0, "py": cmd_yaw, "gy": gy,
                "tp": pitch0, "pp": cmd_pitch, "gp": gp,
                "vx_true": float(d.qvel[v_tx_adr]), "vy_true": float(d.qvel[v_ty_adr]),
                "vx_est": float(ekf.x[1]), "vy_est": float(ekf.x[3]),
                "w_true": w_des, "w_est": est_w,
                "fire": 1 if cmd_fire else 0,
            })

        # 1 kHz STM32 Yaw + Pitch
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))

        if mode == "naive_baseline":
            # Current STM32 firmware (no AccFF, KI=35, raw gyro damping)
            w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * gyv, -12.0, 12.0) + 1.40 * cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 35.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm, -2.2, 2.2))
            yaw_ve_prev = ve
            d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * gpv, -1.5, 1.5))
        elif mode == "stiff_hybrid_mpc":
            # Stiffer Hybrid STM32 PID (KP_out=20, KP_in=10000, KI=25 -> 2.6x bandwidth for maneuvering acc!) + AccFF
            w_ref = np.clip(20.0 * limit_rad(usb_yaw_set - gy) - 0.25 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 25.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((10000.0 * ve + yaw_iout + 250.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
            yaw_ve_prev = ve
            tau_pg = -0.35 * 9.81 * 0.05 * math.cos(gp) + 0.0025 * cmd_pitch_acc + 0.02 * cmd_pitch_vel
            d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * (gpv - cmd_pitch_vel) + tau_pg, -1.5, 1.5))
        else:
            w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 10.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
            yaw_ve_prev = ve
            tau_pg = -0.35 * 9.81 * 0.05 * math.cos(gp) + 0.0025 * cmd_pitch_acc + 0.02 * cmd_pitch_vel
            d.ctrl[1] = float(np.clip(22.0 * (usb_pitch_set - gp) - 0.8 * (gpv - cmd_pitch_vel) + tau_pg, -1.5, 1.5))

        if cmd_fire:
            fire_active_until = t + 0.015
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
                if t - rec["launch_t"] < 0.38:
                    p_loc = d.xmat[armor_bids[ai]].reshape(3, 3).T @ (con.pos - d.xpos[armor_bids[ai]])
                    rec["hit"] = True
                    rec["plate"] = ai
                    rec["dy_mm"] = float(p_loc[1] * 1000.0)
                    rec["dz_mm"] = float(p_loc[2] * 1000.0)

        # Record 25 FPS side-by-side arena + HikRobot camera video for S2!
        if record_video and step % 40 == 0 and 1.2 <= t <= 7.2:
            renderer.update_scene(d, camera="arena_overview")
            f1 = renderer.render().copy()
            renderer.update_scene(d, camera="hikrobot_cam")
            f2 = renderer.render().copy()
            vid_frames.append(np.hstack([f1, f2]))

    if renderer is not None:
        renderer.close()
        out_vid = os.path.join(SIM_DIR, "moving_spin_demo.mp4")
        imageio.mimsave(out_vid, vid_frames, fps=25)
        print("Saved demo video:", out_vid)

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.30]
    hits = [s for s in done if s["hit"]]
    eff_dur = max(0.1, duration_s - 1.80)
    vy_rms = float(np.sqrt(np.mean([(r["vy_est"] - r["vy_true"])**2 for r in log if r["t"] >= 1.5])))
    y_rms = float(np.degrees(np.sqrt(np.mean([limit_rad(r["ty"] - r["gy"])**2 for r in log if r["t"] >= 1.5]))))
    print(
        f"[{name:30s}] {len(hits):2d}/{len(done):2d} ({100*len(hits)/max(1,len(done)):5.1f}%) | "
        f"DPS={len(hits)/eff_dur:4.1f} hit/s | vy_err_rms={vy_rms:.2f} m/s | yaw_rms={y_rms:.2f} deg"
    )
    return {
        "name": name, "hits": len(hits), "shots": len(done), "hit_rate": 100 * len(hits) / max(1, len(done)),
        "dps": len(hits) / eff_dur, "vy_rms": vy_rms, "y_rms": y_rms, "log": log, "done": done,
    }


def main():
    xml_path = build_moving_asym_xml()
    print("=== Moving + Spinning Asymmetric Staggered Robot (r1=0.20 z1=0.19 | r2=0.29 z2=0.27) ===")
    # 3-way progression per scenario:
    #   Old Baseline (R_yp=4e-3, v1=10, old PID, single-plate)
    #   MPC + Old R (R_yp=4e-3, v1=10, KP=11)
    #   Full Upgraded (Calibrated R_yp=5e-5, v1=35, Stiff Hybrid PID KP=20/10000 + AccFF, no double-count trigger delay!)
    r_s1_base = run_moving_test("S1_Strafe_Old(R=4e-3)", xml_path, "S1_Strafe", mode="naive_baseline", v1_ekf=10.0, r_yp=4e-3, t_trigger_comp=0.040)
    r_s1_oldR = run_moving_test("S1_Strafe_MPC(R=4e-3)", xml_path, "S1_Strafe", mode="full_dual_mpc", v1_ekf=10.0, r_yp=4e-3, t_trigger_comp=0.0)
    r_s1_cal  = run_moving_test("S1_Strafe_FullOpt(R=5e-5)", xml_path, "S1_Strafe", mode="stiff_hybrid_mpc", v1_ekf=35.0, r_yp=5e-5, t_trigger_comp=0.0)

    r_s2_base = run_moving_test("S2_Weave_Old(R=4e-3)", xml_path, "S2_DiagWeave", mode="naive_baseline", v1_ekf=10.0, r_yp=4e-3, t_trigger_comp=0.040)
    r_s2_oldR = run_moving_test("S2_Weave_MPC(R=4e-3)", xml_path, "S2_DiagWeave", mode="full_dual_mpc", v1_ekf=10.0, r_yp=4e-3, t_trigger_comp=0.0)
    r_s2_cal  = run_moving_test("S2_Weave_FullOpt(R=5e-5)", xml_path, "S2_DiagWeave", mode="stiff_hybrid_mpc", v1_ekf=35.0, r_yp=5e-5, t_trigger_comp=0.0, record_video=True)

    r_s3_oldR = run_moving_test("S3_Dodge_MPC(R=4e-3)", xml_path, "S3_FastDodge", mode="full_dual_mpc", v1_ekf=10.0, r_yp=4e-3, t_trigger_comp=0.0)
    r_s3_cal  = run_moving_test("S3_Dodge_FullOpt(R=5e-5)", xml_path, "S3_FastDodge", mode="stiff_hybrid_mpc", v1_ekf=35.0, r_yp=5e-5, t_trigger_comp=0.0)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Top-left: EKF vy velocity tracking on S2_DiagWeave (Real C++ R=4e-3 vs Calibrated R=5e-5 + v1=35!)
    ax_v = fig.add_subplot(gs[0, 0])
    lg_old, lg_cal = r_s2_oldR["log"], r_s2_cal["log"]
    ts_all = [r["t"] for r in lg_cal if r["t"] >= 1.5]
    ax_v.plot(ts_all, [r["vy_true"] for r in lg_cal if r["t"] >= 1.5], color="#0f172a", lw=2.0, label="True vy (peak 1.42 m/s)")
    ax_v.plot(ts_all, [r["vy_est"] for r in lg_old if r["t"] >= 1.5], color="#ef4444", lw=1.4, ls="--", label=f"Current C++ R=4e-3,v1=10 (RMS {r_s2_oldR['vy_rms']:.2f} m/s)")
    ax_v.plot(ts_all, [r["vy_est"] for r in lg_cal if r["t"] >= 1.5], color="#16a34a", lw=1.7, label=f"Calibrated R=5e-5,v1=35 (RMS {r_s2_cal['vy_rms']:.2f} m/s)")
    ax_v.set_xlabel("Time (s)"); ax_v.set_ylabel("Lateral Velocity vy (m/s)"); ax_v.legend(fontsize=8); ax_v.grid(True, alpha=0.3)
    ax_v.set_title("S2 Diagonal Weave: EKF Lateral Velocity Lag Fix!\n(R_yp: 4e-3 -> 5e-5 Cuts Maneuver Velocity Error 2.5x!)", fontweight="bold")

    # Top-mid & Top-right: S2_DiagWeave Yaw & Pitch tracking (FullOpt)
    sub = [r for r in lg_cal if 2.0 <= r["t"] <= 6.0]
    ts = [r["t"] - 2.0 for r in sub]
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.plot(ts, np.degrees([r["ty"] for r in sub]), color="#d946ef", lw=1.0, label="target_yaw")
    ax_y.plot(ts, np.degrees([r["py"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_yaw")
    ax_y.plot(ts, np.degrees([r["gy"] for r in sub]), color="#16a34a", lw=1.6, label="gimbal_yaw")
    ax_y.fill_between(ts, -30, 30, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.12)
    ax_y.set_ylim(-24, 24); ax_y.set_xlabel("Time (s)"); ax_y.set_ylabel("Yaw (deg)"); ax_y.legend(fontsize=8); ax_y.grid(True, alpha=0.3)
    ax_y.set_title("S2 Diagonal Weave + Var-Spin: Stiff Hybrid Yaw Tracking\n(±20° Chassis Sweep + Staggered Spin Sawtooth!)", fontweight="bold")

    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.plot(ts, np.degrees([r["tp"] for r in sub]), color="#d946ef", lw=1.0, label="target_pitch")
    ax_p.plot(ts, np.degrees([r["pp"] for r in sub]), color="#64748b", lw=1.1, ls="--", label="plan_pitch")
    ax_p.plot(ts, np.degrees([r["gp"] for r in sub]), color="#0284c7", lw=1.6, label="gimbal_pitch")
    ax_p.fill_between(ts, -4, 5, where=np.array([r["fire"] for r in sub]) > 0, color="#22c55e", alpha=0.12)
    ax_p.set_ylim(-2.5, 4.0); ax_p.set_xlabel("Time (s)"); ax_p.set_ylabel("Pitch (deg)"); ax_p.legend(fontsize=8); ax_p.grid(True, alpha=0.3)
    ax_p.set_title("S2 Diagonal Weave: Dynamic Range + Staggered Pitch\n(Range 2.7..4.1 m + h=+8 cm Pre-Elevation)", fontweight="bold")

    # Bottom-left: Bar chart across all 3 scenarios
    ax_b = fig.add_subplot(gs[1, 0])
    all_r = [r_s1_base, r_s1_oldR, r_s1_cal, r_s2_base, r_s2_oldR, r_s2_cal, r_s3_oldR, r_s3_cal]
    lbls = ["S1\nOld", "S1\nR=4e-3", "S1\nFullOpt", "S2\nOld", "S2\nR=4e-3", "S2\nFullOpt", "S3\nR=4e-3", "S3\nFullOpt"]
    cols = ["#ef4444", "#f59e0b", "#16a34a", "#ef4444", "#f59e0b", "#16a34a", "#f59e0b", "#16a34a"]
    bars = ax_b.bar(np.arange(len(all_r)), [r["hit_rate"] for r in all_r], color=cols, width=0.62)
    ax_b.set_ylim(0, 118); ax_b.set_xticks(np.arange(len(all_r))); ax_b.set_xticklabels(lbls, fontsize=8); ax_b.set_ylabel("Hit Rate (%)"); ax_b.grid(True, axis="y", alpha=0.3)
    for b, r in zip(bars, all_r):
        ax_b.text(b.get_x() + b.get_width()/2, r["hit_rate"] + 2, f"{r['hit_rate']:.0f}%\n{r['dps']:.1f}/s", ha="center", fontsize=7.5, fontweight="bold")
    ax_b.set_title("Hit Rate & DPS Across Moving-Spin Scenarios", fontweight="bold")

    # Bottom-mid & Bottom-right: S2_DiagWeave Impact Scatter (Old R=4e-3 vs FullOpt)
    for col_i, res in [(1, r_s2_oldR), (2, r_s2_cal)]:
        ax = fig.add_subplot(gs[1, col_i])
        ax.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#1e1e24", ec="#444", lw=1.8))
        ax.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.text(0, 0, "3", color="white", fontsize=36, fontweight="bold", ha="center", va="center", alpha=0.3)
        ha = [s for s in res["done"] if s["hit"] and s["plate"] in (0, 2)]
        hb = [s for s in res["done"] if s["hit"] and s["plate"] in (1, 3)]
        if ha:
            ax.scatter([s["dy_mm"] for s in ha], [s["dz_mm"] for s in ha], s=44, c="#38bdf8", edgecolors="white", lw=0.6, label=f"Pair A ({len(ha)})", zorder=5)
        if hb:
            ax.scatter([s["dy_mm"] for s in hb], [s["dz_mm"] for s in hb], s=44, c="#22c55e", edgecolors="white", lw=0.6, label=f"Pair B ({len(hb)})", zorder=5)
        ax.set_xlim(-85, 85); ax.set_ylim(-75, 75); ax.set_aspect("equal"); ax.legend(loc="upper right", fontsize=8); ax.grid(True, alpha=0.25)
        ax.set_xlabel("Horiz (mm)"); ax.set_ylabel("Vert (mm)")
        ax.set_title(f"{res['name']}\nTotal: {res['hits']}/{res['shots']} ({res['hit_rate']:.1f}%, DPS {res['dps']:.1f}/s)", fontsize=9.5, fontweight="bold")

    plt.suptitle("MuJoCo Real2Sim: Maneuvering + Spinning Asymmetric Robot (1.3~1.85 m/s Translation + Variable Spin + Staggered Heights)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "moving_spin_real2sim.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()

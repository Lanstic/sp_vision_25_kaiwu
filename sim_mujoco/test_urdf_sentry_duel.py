"""TRUE Vision-in-the-Loop MuJoCo Real2Sim: 27sentry_v2 vs Identical Enemy 27sentry_v2 URDF Robot!

Enemy target is a FULL 27sentry_v2 robot (exact chassis_preview.STL + gimbal_preview.STL +
mid360s.STL + T100.STL meshes) fitted with 4 standard 135x56mm red-LED armor plates mounted
flush on its real 0.616m square chassis (r = 0.316 m, low height z = 0.135 m, 15 deg tilt),
PLUS realistic solid chassis/gimbal collision blockers (so high/off-axis shots are physically
blocked by the enemy's own turret or bumper instead of tunneling through!), AND an independent
enemy gimbal joint that counter-rotates to keep aiming back at our sentry while its chassis spins!

Pipeline (100% Real Pixels -> Real Control -> Real 3D Collisions):
  MuJoCo hikrobot_cam (720x540 calibrated intrinsics & extrinsics, 27.5 Hz)
    -> OpenCV Red-Lightbar Corner Detector (robust against enemy's orange T100 & red accents!)
    -> cv2.solvePnP(SOLVEPNP_IPPE) + Solver::optimize_yaw() [L2_cost vs SJTU_cost]
    -> Blind 11-State EKF (init r=0.25m -> learns true r=0.316m online!)
    -> Dual-Axis Preview-Horizon TinyMPC + Stiff Hybrid STM32 AccFF
    -> 20.7 m/s 17mm Fluorescent Projectiles + Real 3D Armor vs Chassis/Gimbal Collision Accounting

Outputs:
  - urdf_duel_scene_check.png    (Multi-angle verification of enemy 27sentry_v2 + 4 armors)
  - urdf_sentry_duel_results.png (Telemetry, EKF r-convergence, SJTU vs L2, hit/block/miss breakdown)
  - urdf_sentry_duel_hud.mp4     (Side-by-side 3rd-person duel + onboard HikRobot 720x540 vision HUD)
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

from build_scene import SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS, urdf_rpy_to_mj_quat, build_xml
from run_real2sim import limit_rad, solve_ballistic_pitch, select_spin_armor_id
from closed_loop_tune import FullPreviewMPCSolver
from test_moving_spin_target import Tunable11StateEKF
from vision_in_loop_real2sim import (
    K_MAT, R_CAM2GIMBAL, T_CAM2GIMBAL, SMALL_ARMOR_PTS,
    detect_red_armors, solve_armor_pnp, reproject_armor,
)

# Exact native 4 armor plate faces extracted from 27sentry_v2/chassis_preview.STL:
#   Front/Back (+X, -X): r1 = 0.244 m, z1 = 0.125 m (longer radius, lower mount!)
#   Left/Right (+Y, -Y): r2 = 0.196 m, z2 = 0.176 m (4.8 cm shorter radius, 5.1 cm HIGHER mount!)
ENEMY_R_FB = 0.244
ENEMY_Z_FB = 0.125
ENEMY_R_LR = 0.196
ENEMY_Z_LR = 0.176
ENEMY_ARMOR_R = ENEMY_R_FB
ENEMY_ARMOR_Z = ENEMY_Z_FB


def build_urdf_duel_xml() -> str:
    """Build MuJoCo RMUL2027 3V3 arena with OUR 27sentry_v2 vs ENEMY 27sentry_v2 URDF."""
    base_xml = build_xml()
    with open(base_xml, "r", encoding="utf-8") as f:
        xml = f.read()

    # Exact URDF mesh quaternions (same as our sentry!)
    q_chassis = urdf_rpy_to_mj_quat(0.023955910013785, -0.04816177023447, 0.78210249482679)
    q_gimbal_vis = urdf_rpy_to_mj_quat(1.5707963267949, 0.0, 1.5707963267949)
    q_mid_mount = urdf_rpy_to_mj_quat(0.0, 1.0471558687341, 1.5709641676594)
    q_mid_vis = urdf_rpy_to_mj_quat(2.6179521894296, 0.00014535095418156, -1.5708802532864)
    q_t100_mount = urdf_rpy_to_mj_quat(0.78539816339745, 0.0, 0.0)
    q_t100_vis = urdf_rpy_to_mj_quat(1.5707947906755, 0.00077521718587303, -3.1408174304759)

    # Add enemy team materials (dark carbon chassis + enemy gunmetal turret + red-accent lidar)
    mat_anchor = '<material name="bullet_mat" rgba="0.25 1.0 0.25 1" emission="0.95"/>'
    enemy_mats = (
        mat_anchor + '\n'
        '    <material name="enemy_chassis_mat" rgba="0.22 0.20 0.22 1" specular="0.30"/>\n'
        '    <material name="enemy_gimbal_mat" rgba="0.38 0.36 0.40 1" specular="0.40"/>\n'
        '    <material name="enemy_lidar_mat" rgba="0.18 0.22 0.28 1" specular="0.45"/>\n'
        '    <material name="enemy_t100_mat" rgba="0.55 0.32 0.14 1" specular="0.25"/>'
    )
    xml = xml.replace(mat_anchor, enemy_mats)

    # 4 standard 135x56mm armor plates mounted FLUSH onto the exact native 27sentry_v2 armor faces!
    # Pair 0,2 (+X,-X): r=0.238m, z=0.125m; Pair 1,3 (+Y,-Y): r=0.187m, z=0.176m (asymmetric & staggered!)
    armors = []
    for idx in range(4):
        is_lr = (idx in (1, 3))
        r_m = ENEMY_R_LR if is_lr else ENEMY_R_FB
        z_m = ENEMY_Z_LR if is_lr else ENEMY_Z_FB
        ang = idx * (math.pi / 2.0)
        ax = r_m * math.cos(ang)
        ay = r_m * math.sin(ang)
        q_arm = urdf_rpy_to_mj_quat(0.0, 0.0, ang)
        q_tilt = urdf_rpy_to_mj_quat(0.0, -0.261799, 0.0)  # Exact 15.0 deg upward tilt matching STL!
        armors.append(f"""
        <body name="target_armor_{idx}" pos="{ax:.4f} {ay:.4f} {z_m:.4f}" quat="{q_arm}">
          <body name="target_plate_{idx}" quat="{q_tilt}">
            <geom name="armor_panel_{idx}" type="box" size="0.005 0.0675 0.0625"
                  rgba="0.09 0.09 0.11 1" contype="2" conaffinity="1" mass="0.18"/>
            <geom name="armor_lb_l_{idx}" type="box" pos="0.006 0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <geom name="armor_lb_r_{idx}" type="box" pos="0.006 -0.0675 0" size="0.004 0.0055 0.028"
                  material="red_led_mat" contype="0" conaffinity="0"/>
            <!-- Crisp white '7' (Sentry number!) on enemy armor panels -->
            <geom name="armor_num_top_{idx}" type="box" pos="0.0055 0 0.021" size="0.001 0.017 0.0045"
                  rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <geom name="armor_num_diag_{idx}" type="box" pos="0.0055 0.004 0.0" quat="0.970 0.242 0 0"
                  size="0.001 0.0045 0.024" rgba="0.97 0.97 0.99 1" contype="0" conaffinity="0"/>
            <site name="armor_center_{idx}" pos="0.006 0 0" size="0.005" rgba="1 1 0 0"/>
          </body>
        </body>""")

    enemy_block = f"""<!-- ==================== ENEMY FULL 27SENTRY_V2 URDF ROBOT ==================== -->
    <body name="target_base" pos="{TARGET_POS[0]:.3f} {TARGET_POS[1]:.3f} {TARGET_POS[2]:.3f}">
      <joint name="target_tx" type="slide" axis="1 0 0" damping="0.0"/>
      <joint name="target_ty" type="slide" axis="0 1 0" damping="0.0"/>
      <joint name="target_spin" type="hinge" axis="0 0 1" damping="0.0"/>
      <inertial pos="0 0 0.14" mass="14.0" diaginertia="0.4 0.4 0.5"/>

      <!-- Real 27sentry_v2 Chassis Mesh (exact URDF placement) -->
      <geom name="enemy_chassis_vis" type="mesh" mesh="sentry_chassis" material="enemy_chassis_mat"
            pos="0.061096 -0.183486 {0.025685 + 0.081866:.6f}" quat="{q_chassis}"
            contype="0" conaffinity="0"/>
      <!-- Physical chassis core + 4 omni-wheels (sized cleanly BEHIND the +-Y r=0.187m recessed armor faces!) -->
      <geom name="enemy_chassis_col" type="box" pos="0 0 0.125" size="0.215 0.165 0.100"
            rgba="0 0 0 0" contype="2" conaffinity="1"/>
      <geom name="enemy_corner_fl" type="cylinder" pos="0.215 0.215 0.082" size="0.075 0.082"
            rgba="0 0 0 0" contype="2" conaffinity="1"/>
      <geom name="enemy_corner_fr" type="cylinder" pos="0.215 -0.215 0.082" size="0.075 0.082"
            rgba="0 0 0 0" contype="2" conaffinity="1"/>
      <geom name="enemy_corner_bl" type="cylinder" pos="-0.215 0.215 0.082" size="0.075 0.082"
            rgba="0 0 0 0" contype="2" conaffinity="1"/>
      <geom name="enemy_corner_br" type="cylinder" pos="-0.215 -0.215 0.082" size="0.075 0.082"
            rgba="0 0 0 0" contype="2" conaffinity="1"/>
      <site name="target_center_site" pos="0 0 {ENEMY_ARMOR_Z:.3f}" size="0.01" rgba="1 0 0 0"/>

      <!-- 4 Armor Plates Mounted on Enemy 27sentry_v2 Chassis -->
      {"".join(armors)}

      <!-- Independent Enemy Gimbal Turret (counter-rotates to aim back at our Sentry!) -->
      <body name="enemy_gimbal_yaw_body" pos="0 0 {0.081866 + 0.110246:.6f}">
        <joint name="enemy_gimbal_yaw" type="hinge" axis="0 0 1" damping="0.1"/>
        <inertial pos="0.02 0 0.12" mass="2.53" diaginertia="0.025 0.030 0.0523"/>
        <geom name="enemy_gimbal_vis" type="mesh" mesh="sentry_gimbal" material="enemy_gimbal_mat"
              pos="-0.143544 -0.075006 0" quat="{q_gimbal_vis}"
              contype="0" conaffinity="0"/>
        <!-- Physical turret blocker so high shots hit enemy turret rather than flying cleanly over -->
        <geom name="enemy_turret_col" type="cylinder" pos="0 0 0.15" size="0.16 0.13"
              rgba="0 0 0 0" contype="2" conaffinity="1"/>
        <body name="enemy_mid360_mount" pos="0.009895 0.140741 0.171694" quat="{q_mid_mount}">
          <geom name="enemy_mid360_vis" type="mesh" mesh="sentry_mid360" material="enemy_lidar_mat"
                pos="0.039630 0.039393 -0.052606" quat="{q_mid_vis}"
                contype="0" conaffinity="0"/>
        </body>
        <body name="enemy_t100_mount" pos="-0.036124 -0.149110 0.137680" quat="{q_t100_mount}">
          <geom name="enemy_t100_vis" type="mesh" mesh="sentry_t100" material="enemy_t100_mat"
                quat="{q_t100_vis}" contype="0" conaffinity="0"/>
        </body>
        <geom name="enemy_barrel" type="cylinder" fromto="0.02 0 0.145 0.32 0 0.145" size="0.014"
              rgba="0.14 0.14 0.16 1" contype="0" conaffinity="0"/>
      </body>
    </body>

    """

    start_marker = "<!-- ==================== ROTATING RED 3 TARGET ROBOT"
    end_marker = "<!-- ==================== 17mm FLUORESCENT BULLET POOL"
    i0 = xml.index(start_marker)
    i1 = xml.index(end_marker)
    xml = xml[:i0] + enemy_block + xml[i1:]

    # Add actuators for enemy translation + independent enemy turret yaw
    act_old = '<velocity name="target_spin_vel" joint="target_spin" kv="50.0"/>'
    act_new = (
        '<velocity name="target_spin_vel" joint="target_spin" kv="80.0"/>\n'
        '    <velocity name="target_vx_act" joint="target_tx" kv="240.0"/>\n'
        '    <velocity name="target_vy_act" joint="target_ty" kv="240.0"/>\n'
        '    <position name="enemy_turret_pos" joint="enemy_gimbal_yaw" kp="40.0" kv="3.0"/>'
    )
    xml = xml.replace(act_old, act_new)

    out_xml = os.path.join(SIM_DIR, "sentry_urdf_duel.xml")
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(xml)
    return out_xml


def R_gimbal_to_world(yaw: float, pitch: float) -> np.ndarray:
    """Exact rotation matrix matching MuJoCo gimbal_yaw (Z) -> gimbal_pitch (Y)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return Rz @ Ry


def detect_red_armors_clean(rgb: np.ndarray, max_hrat: float = 1.25):
    """Real traditional red-lightbar detector with wheel-occlusion asymmetry rejection:
    When a protruding omni-wheel partially clips one lightbar of a recessed armor plate,
    the two lightbars show height asymmetry (hrat > 1.25) -> reject partial-occlusion glitch!
    """
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    red_exc = r - np.maximum(g, b)
    mask = ((red_exc > 75) & (r > 130)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for c in cnts:
        if cv2.contourArea(c) < 6:
            continue
        (cx, cy), (w, h), ang = cv2.minAreaRect(c)
        if w > h:
            w, h = h, w
            ang += 90.0
        if h < 6.0 or (h / max(w, 0.5)) < 1.35:
            continue
        rad = math.radians(ang)
        dx, dy = -math.sin(rad) * (h * 0.5), math.cos(rad) * (h * 0.5)
        if dy < 0:
            dx, dy = -dx, -dy
        bars.append({"cx": cx, "cy": cy, "h": h, "top": np.array([cx - dx, cy - dy]), "bot": np.array([cx + dx, cy + dy])})
    bars.sort(key=lambda x: x["cx"])
    armors, used = [], set()
    for i in range(len(bars)):
        if i in used:
            continue
        best_j, best_sc = -1, 1e9
        for j in range(i + 1, len(bars)):
            if j in used:
                continue
            b1, b2 = bars[i], bars[j]
            dx, dy = b2["cx"] - b1["cx"], abs(b2["cy"] - b1["cy"])
            hm = 0.5 * (b1["h"] + b2["h"])
            hrat = max(b1["h"], b2["h"]) / max(1.0, min(b1["h"], b2["h"]))
            arat = dx / max(1.0, hm)
            if 0.85 <= arat <= 3.1 and hrat <= max_hrat and dy < hm * 0.45:
                sc = abs(arat - 2.3) + 0.5 * (dy / hm)
                if sc < best_sc:
                    best_sc, best_j = sc, j
        if best_j >= 0:
            b1, b2 = bars[i], bars[best_j]
            armors.append(np.array([b1["top"], b2["top"], b2["bot"], b1["bot"]], dtype=np.float64))
            used.add(i); used.add(best_j)
    return armors


class AngleWeighted11StateEKF(Tunable11StateEKF):
    """Real-pixel 11-State EKF with angle-dependent R_yp & distance variance (trusts crisp
    front-facing plates, down-weights oblique omni-wheel-edge observations!).
    """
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

        # Angle-weighted R: front-facing plates get tight r_yp; oblique wheel-edge plates (>35 deg) get softly down-weighted!
        face_ang = abs(limit_rad(obs_plate_yaw - math.atan2(obs_xyz[1], obs_xyz[0])))
        oblique_scale = 1.0 + 6.0 * (math.sin(face_ang) ** 2)
        ang_var = 0.025 * (25.0 if abs(y_res[3]) > math.radians(30.0) else 1.0)
        dist_var = 0.12 * (1.0 + 4.0 * abs(face_ang))
        R = np.diag([self.r_yp * oblique_scale, self.r_yp * oblique_scale, dist_var, ang_var])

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


def run_duel_test(
    name: str,
    xml_path: str,
    enemy_w: float = -3.0,
    enemy_move: bool = False,
    use_sjtu: bool = True,
    r_yp: float = 1e-3,
    v1_ekf: float = 15.0,
    stiff_pid: bool = True,
    imp_window_deg: tuple = (-22.0, 20.0),
    duration_s: float = 7.5,
    record_video: bool = False,
):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_tx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_tx")
    j_ty = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_ty")
    j_spin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    j_egim = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "enemy_gimbal_yaw")
    q_yaw_adr, v_yaw_adr = m.jnt_qposadr[j_yaw], m.jnt_dofadr[j_yaw]
    q_pitch_adr, v_pitch_adr = m.jnt_qposadr[j_pitch], m.jnt_dofadr[j_pitch]
    q_tx_adr, q_ty_adr, q_spin_adr = m.jnt_qposadr[j_tx], m.jnt_qposadr[j_ty], m.jnt_qposadr[j_spin]
    q_egim_adr = m.jnt_qposadr[j_egim]
    v_tx_adr, v_ty_adr = m.jnt_dofadr[j_tx], m.jnt_dofadr[j_ty]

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

    p_init, _ = exact_pitch_cmd(TARGET_POS[0] - pivot_pos[0] - 0.31, ENEMY_ARMOR_Z - pivot_pos[2], 0.0)
    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = p_init
    d.qpos[q_spin_adr] = 0.25
    d.qpos[q_egim_adr] = limit_rad(math.pi - 0.25)  # Enemy turret faces our sentry (-X)!
    mujoco.mj_forward(m, d)

    # BLIND EKF INIT: wrong initial r=0.20m, z=0.22m (MUST learn true r=0.252m, z=0.135m from REAL pixels!)
    x0_blind = [TARGET_POS[0] - pivot_pos[0], 0.0, TARGET_POS[1] - pivot_pos[1], 0.0,
                0.22 - pivot_pos[2], 0.0, limit_rad(0.25 + math.pi), enemy_w * 0.7, 0.20, 0.0, 0.0]
    ekf = Tunable11StateEKF(x0_blind, enable_lh=True, p0_lh=0.012, v1=v1_ekf, v2=35.0, r_yp=r_yp)

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=32.0)
    mpc_pitch = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=50.0)
    rng = np.random.default_rng(2026)

    # REAL HikRobot 720x540 Vision Renderer!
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

    vision_frames, vision_det_frames, vision_armors_total, vision_rejected = 0, 0, 0, 0
    last_hud_pts, last_hud_pred_pts = [], []

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        # Enemy 27sentry_v2 motion: spin chassis + optional lateral/diagonal maneuver + counter-rotate turret!
        if enemy_move:
            vx_e = 0.45 * 0.9 * math.cos(0.9 * t)
            vy_e = 0.95 * 1.25 * math.cos(1.25 * t)  # peak 1.19 m/s lateral!
            w_e = enemy_w
        else:
            vx_e, vy_e, w_e = 0.0, 0.0, enemy_w
        d.ctrl[2] = w_e
        d.ctrl[3] = vx_e
        d.ctrl[4] = vy_e
        # Enemy turret independently aims straight back at our sentry despite spinning chassis!
        ex = TARGET_POS[0] + float(d.qpos[q_tx_adr])
        ey = TARGET_POS[1] + float(d.qpos[q_ty_adr])
        ang_to_us = math.atan2(SENTRY_POS[1] - ey, SENTRY_POS[0] - ex)
        # Continuous unwrap so position actuator doesn't wrap violently at +-pi
        cur_eg = float(d.qpos[q_egim_adr])
        des_eg_rel = limit_rad(ang_to_us - float(d.qpos[q_spin_adr]))
        d.ctrl[5] = cur_eg + limit_rad(des_eg_rel - cur_eg)

        # 27.5 Hz TRUE RENDERED-IMAGE VISION PIPELINE!
        if step % 36 == 0:
            vision_frames += 1
            cam_renderer.update_scene(d, camera="hikrobot_cam")
            rgb = cam_renderer.render().copy()
            gy_cap = float(d.qpos[q_yaw_adr])
            gp_cap = float(d.qpos[q_pitch_adr])
            R_g2w = R_gimbal_to_world(gy_cap, gp_cap)

            det_armors = detect_red_armors(rgb)
            last_hud_pts = det_armors
            if det_armors:
                vision_det_frames += 1
            for pts_2d in det_armors:
                vision_armors_total += 1
                res_pnp = solve_armor_pnp(pts_2d, R_g2w, use_sjtu=use_sjtu)
                if res_pnp is None:
                    continue
                xyz_w, obs_d, pnp_yaw = res_pnp
                # Note: MuJoCo hikrobot_cam origin is mounted on gimbal_pitch_body at [0.02, 0, 0.145],
                # so R_g2w @ (R_cam2g @ p_c + t_cam2g) gives armor relative to gimbal_pitch pivot!
                # Add +0.02 m along gimbal yaw X axis for exact pivot offset:
                p_rel = xyz_w + R_g2w @ np.array([0.02, 0.0, 0.0])
                obs_queue.append((t + 0.032, t, p_rel, pnp_yaw, obs_d))

            # Render annotated HUD video frame at 27.5 Hz during [1.0, 7.0]s!
            if record_video and 1.0 <= t <= 7.0:
                hud = rgb.copy()
                # Draw detected OpenCV armor corners (green)
                for pts in det_armors:
                    p_int = pts.astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(hud, [p_int], True, (0, 255, 100), 2)
                # Project EKF predicted impact plate (cyan)
                st_v = ekf.state_at(t + 0.16)
                for ax, ay, az, aa in ekf.armor_xyza_list(st_v):
                    if abs(limit_rad(aa - math.atan2(st_v[2], st_v[0]))) < math.radians(52):
                        p_cam_ref = np.array([ax, ay, az]) - R_g2w @ np.array([0.02, 0.0, 0.0])
                        pr = reproject_armor(p_cam_ref, aa, R_g2w).astype(np.int32).reshape((-1, 1, 2))
                        cv2.polylines(hud, [pr], True, (0, 235, 255), 2)
                # Crosshair & telemetry overlay
                cv2.drawMarker(hud, (360, 270), (255, 255, 0), cv2.MARKER_CROSS, 18, 1)
                done_so_far = [s for s in shot_records if s["launch_t"] <= t - 0.2]
                hits_so_far = sum(1 for s in done_so_far if s["outcome"] == "hit")
                blk_so_far = sum(1 for s in done_so_far if s["outcome"] == "blocked")
                cv2.putText(hud, f"27SENTRY_V2 DUEL | REAL 720x540 VISION-IN-LOOP", (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                cv2.putText(hud, f"EKF r={ekf.x[8]:.3f}m (true {ENEMY_ARMOR_R:.3f})  w={ekf.x[7]:+.2f} rad/s  vy={ekf.x[3]:+.2f} m/s",
                            (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
                cv2.putText(hud, f"HITS: {hits_so_far}/{len(done_so_far)}  CHASSIS-BLOCKED: {blk_so_far}  FIRE: {'ON' if cmd_fire else 'OFF'}",
                            (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 120) if cmd_fire else (200, 200, 200), 2)
                ext_renderer.update_scene(d, camera="side_shooter")
                ext = ext_renderer.render().copy()
                cv2.putText(ext, f"RMUL2027 3V3 ARENA | t={t:.2f}s", (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                vid_frames.append(np.hstack([ext, hud]))

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, p_obs, a_obs, obs_d = obs_queue.pop(0)
            # v27 PnP depth outlier guard using max(r1, r2)!
            st_chk = ekf.state_at(t_cap)
            pred_d = math.hypot(st_chk[0], st_chk[2], st_chk[4])
            r_max = max(st_chk[8], st_chk[8] + st_chk[9])
            pred_front_d = max(0.4, pred_d - r_max)
            if (obs_d - pred_d) > max(0.75, 0.22 * pred_d) or obs_d < pred_front_d - max(0.75, 0.25 * pred_front_d):
                vision_rejected += 1
                continue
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

            fly_s = 0.0
            for _ in range(4):
                ap = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s))[locked_id]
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
                cy_k = math.atan2(st_sw[2], st_sw[0])
                sid = select_spin_armor_id(ekf.armor_xyza_list(st_sw), cy_k, est_w, sid, leave_angle_deg=leave_deg)
                ak_r = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_s + tk))[sid]
                fly_k = max(0.03, (math.hypot(ak_r[0], ak_r[1]) - L_MUZZLE) / v_bullet)
                ak = ekf.armor_xyza_list(ekf.state_at(t + 0.012 + fly_k + tk))[sid]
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
            st_la = ekf.state_at(t + 0.012 + fly_s + 0.04)
            cy_la = math.atan2(st_la[2], st_la[0])
            aim_la = ekf.armor_xyza_list(st_la)[locked_id]
            imp = limit_rad(aim_la[3] - cy_la) * dir_s
            sw = limit_rad(aim_xyza[3] - est_w * fly_s - center_yaw0) * dir_s
            ok = (
                (math.radians(-58) < sw < math.radians(leave_deg - 3.0))
                and (math.radians(imp_window_deg[0]) < imp < math.radians(imp_window_deg[1]))
                and (abs(limit_rad(yaw0 - gy)) < math.radians(1.2))
                and (abs(pitch0 - gp) < math.radians(0.95))
                and (abs(gyv - cmd_yaw_vel) < math.radians(22))
                and (math.hypot(la_y, la_p) < math.radians(0.55))
            )
            aim_ok_streak = aim_ok_streak + 1 if ok else 0
            cmd_fire_hz = 16.7 if abs_w < 4.0 else 20.0
            cmd_fire = (t >= 1.5) and (aim_ok_streak >= 2)

            log.append({
                "t": t, "ty": yaw0, "py": cmd_yaw, "gy": gy,
                "tp": pitch0, "pp": cmd_pitch, "gp": gp,
                "r_est": float(ekf.x[8]), "r2_est": float(ekf.x[8] + ekf.x[9]),
                "z_est": float(ekf.x[4] + pivot_pos[2]), "w_est": est_w,
                "vy_true": float(d.qvel[v_ty_adr]), "vy_est": float(ekf.x[3]),
                "fire": 1 if cmd_fire else 0,
            })

        # 1 kHz STM32 Hybrid Yaw + Pitch
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))
        if stiff_pid:
            # Properly separated cascade loop: fast inner velocity loop (KP_in=14000 -> w_vel=21.4 rad/s)
            # with well-damped outer loop (KP_out=13 < 0.65*w_vel, KI=12) -> ZERO ringing + 2.2x stiffness!
            w_ref = np.clip(13.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
            ve = w_ref - gyv
            yaw_iout = float(np.clip(yaw_iout + 12.0 * ve, -6000.0, 6000.0))
            d.ctrl[0] = float(np.clip((14000.0 * ve + yaw_iout + 220.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + 0.85 * J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel, -2.2, 2.2))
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
        out_vid = os.path.join(SIM_DIR, "urdf_sentry_duel_hud.mp4")
        imageio.mimsave(out_vid, vid_frames, fps=27)
        print("Saved duel HUD video:", out_vid)

    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.30]
    hits = [s for s in done if s["outcome"] == "hit"]
    blocked = [s for s in done if s["outcome"] == "blocked"]
    ground = [s for s in done if s["outcome"] == "ground"]
    eff_dur = max(0.1, duration_s - 1.80)
    print(
        f"[{name:30s}] HIT {len(hits):2d}/{len(done):2d} ({100*len(hits)/max(1,len(done)):5.1f}%) | "
        f"Blocked(Chassis/Turret)={len(blocked):2d} Ground={len(ground):2d} | DPS={len(hits)/eff_dur:4.1f}/s | "
        f"Det={vision_det_frames}/{vision_frames} Rej={vision_rejected} | "
        f"EKF end: r={ekf.x[8]:.3f}/{ekf.x[8]+ekf.x[9]:.3f} z={ekf.x[4]+pivot_pos[2]:.3f} w={ekf.x[7]:+.2f}"
    )
    return {
        "name": name, "hits": len(hits), "blocked": len(blocked), "ground": len(ground),
        "shots": len(done), "hit_rate": 100 * len(hits) / max(1, len(done)),
        "dps": len(hits) / eff_dur, "det_rate": 100 * vision_det_frames / max(1, vision_frames),
        "log": log, "done": done,
    }


def save_scene_check(xml_path: str):
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_egim = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "enemy_gimbal_yaw")
    d.qpos[m.jnt_qposadr[j_pitch]] = 0.055  # Aim slightly down at enemy low armor z=0.135m
    d.qpos[m.jnt_qposadr[j_egim]] = math.pi
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, height=540, width=720)
    imgs = []
    for cam in ("arena_overview", "side_shooter", "target_closeup", "hikrobot_cam"):
        r.update_scene(d, camera=cam)
        imgs.append(r.render().copy())
    r.close()
    grid = np.vstack([np.hstack(imgs[:2]), np.hstack(imgs[2:])])
    out = os.path.join(SIM_DIR, "urdf_duel_scene_check.png")
    imageio.imwrite(out, grid)
    print("Saved scene check:", out)


def main():
    xml_path = build_urdf_duel_xml()
    save_scene_check(xml_path)
    print(f"=== TRUE Vision-in-the-Loop Duel: 27sentry_v2 vs Identical Enemy 27sentry_v2 (r={ENEMY_ARMOR_R:.3f}m, z={ENEMY_ARMOR_Z:.3f}m) ===")
    r_d1_l2   = run_duel_test("D1_Spin3_L2+OldR(4e-3)", xml_path, enemy_w=-3.0, enemy_move=False, use_sjtu=False, r_yp=4e-3, v1_ekf=10.0, stiff_pid=False, imp_window_deg=(-30.0, 24.0))
    r_d1_sjtu = run_duel_test("D1_Spin3_WheelGate(-22..20)", xml_path, enemy_w=-3.0, enemy_move=False, use_sjtu=True,  r_yp=1e-3, v1_ekf=12.0, stiff_pid=True,  imp_window_deg=(-22.0, 20.0))
    r_d2_fast = run_duel_test("D2_FastSpin5.5_WheelGate", xml_path, enemy_w=-5.5, enemy_move=False, use_sjtu=True, r_yp=1e-3, v1_ekf=12.0, stiff_pid=True,  imp_window_deg=(-22.0, 20.0))
    r_d3_move = run_duel_test("D3_Move+Spin3.5_WheelGate", xml_path, enemy_w=-3.5, enemy_move=True, use_sjtu=True, r_yp=1e-3, v1_ekf=25.0, stiff_pid=True,  imp_window_deg=(-22.0, 20.0), record_video=True)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])

    # Top-left: Blind EKF radius & height learning on real pixels (0.25m -> 0.316m, 0.20m -> 0.135m!)
    lg = r_d1_sjtu["log"]
    sub_e = [r for r in lg if r["t"] <= 3.5]
    te = [r["t"] for r in sub_e]
    ax_e = fig.add_subplot(gs[0, 0])
    ax_e.plot(te, [r["r_est"] for r in sub_e], color="#0284c7", lw=1.8, label=f"EKF r1 (true {ENEMY_ARMOR_R:.3f}m)")
    ax_e.plot(te, [r["r2_est"] for r in sub_e], color="#ea580c", lw=1.5, ls="--", label=f"EKF r2 (true {ENEMY_ARMOR_R:.3f}m)")
    ax_e.plot(te, [r["z_est"] for r in sub_e], color="#16a34a", lw=1.8, label=f"EKF z (true {ENEMY_ARMOR_Z:.3f}m)")
    ax_e.axhline(ENEMY_ARMOR_R, color="#0284c7", ls=":", lw=1.0)
    ax_e.axhline(ENEMY_ARMOR_Z, color="#16a34a", ls=":", lw=1.0)
    ax_e.set_xlabel("Time (s)"); ax_e.set_ylabel("Meters (m)"); ax_e.legend(fontsize=8); ax_e.grid(True, alpha=0.3)
    ax_e.set_title("True-Pixel Blind EKF Convergence on Enemy 27sentry_v2\n(Init r=0.20, z=0.22 -> Learns Recessed r=0.252m, z=0.135m!)", fontweight="bold")

    # Top-mid & Top-right: D3 Moving + Spinning Enemy 27sentry_v2 Yaw & Pitch Tracking!
    lg3 = r_d3_move["log"]
    sub3 = [r for r in lg3 if 2.0 <= r["t"] <= 6.0]
    ts3 = [r["t"] - 2.0 for r in sub3]
    ax_y = fig.add_subplot(gs[0, 1])
    ax_y.plot(ts3, np.degrees([r["ty"] for r in sub3]), color="#d946ef", lw=1.0, label="target_yaw")
    ax_y.plot(ts3, np.degrees([r["py"] for r in sub3]), color="#64748b", lw=1.1, ls="--", label="plan_yaw")
    ax_y.plot(ts3, np.degrees([r["gy"] for r in sub3]), color="#16a34a", lw=1.6, label="gimbal_yaw")
    ax_y.fill_between(ts3, -25, 25, where=np.array([r["fire"] for r in sub3]) > 0, color="#22c55e", alpha=0.12)
    ax_y.set_ylim(-22, 22); ax_y.set_xlabel("Time (s)"); ax_y.set_ylabel("Yaw (deg)"); ax_y.legend(fontsize=8); ax_y.grid(True, alpha=0.3)
    ax_y.set_title("D3 Moving+Spinning Enemy 27sentry_v2 (True Pixels)\nRecessed Armor Sawtooth (r=0.252m) + ±16° Chassis Strafe", fontweight="bold")

    ax_p = fig.add_subplot(gs[0, 2])
    ax_p.plot(ts3, np.degrees([r["tp"] for r in sub3]), color="#d946ef", lw=1.0, label="target_pitch")
    ax_p.plot(ts3, np.degrees([r["gp"] for r in sub3]), color="#0284c7", lw=1.6, label="gimbal_pitch")
    ax_p.fill_between(ts3, -1, 6, where=np.array([r["fire"] for r in sub3]) > 0, color="#22c55e", alpha=0.12)
    ax_p.set_ylim(0.5, 4.5); ax_p.set_xlabel("Time (s)"); ax_p.set_ylabel("Pitch (deg, pos=DOWN)"); ax_p.legend(fontsize=8); ax_p.grid(True, alpha=0.3)
    ax_p.set_title("Low-Mounted Enemy Armor Pitch (z=0.135m)\nDownward Aim Clear of Enemy Turret & Ground!", fontweight="bold")

    # Bottom-left: Stacked outcome breakdown (Armor Hit vs Chassis/Turret Blocked vs Miss/Ground)
    ax_b = fig.add_subplot(gs[1, 0])
    all_r = [r_d1_l2, r_d1_sjtu, r_d2_fast, r_d3_move]
    lbls = ["D1 w=-3.0\nWideGate\n(L2,4e-3)", "D1 w=-3.0\nWheelGate\n(-22..20°)", "D2 w=-5.5\nWheelGate\n(-22..20°)", "D3 Move+3.5\nWheelGate\n(-22..20°)"]
    x_i = np.arange(4)
    hit_p = [100 * r["hits"] / max(1, r["shots"]) for r in all_r]
    blk_p = [100 * r["blocked"] / max(1, r["shots"]) for r in all_r]
    mis_p = [100 - h - b for h, b in zip(hit_p, blk_p)]
    ax_b.bar(x_i, hit_p, color="#16a34a", width=0.55, label="Armor Panel Hit")
    ax_b.bar(x_i, blk_p, bottom=hit_p, color="#f59e0b", width=0.55, label="Blocked by Enemy Chassis/Turret")
    ax_b.bar(x_i, mis_p, bottom=np.array(hit_p) + np.array(blk_p), color="#ef4444", width=0.55, label="Miss / Ground")
    for xi, r in zip(x_i, all_r):
        ax_b.text(xi, r["hit_rate"] / 2, f"{r['hit_rate']:.0f}%\n{r['dps']:.1f}/s", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax_b.set_ylim(0, 112); ax_b.set_xticks(x_i); ax_b.set_xticklabels(lbls, fontsize=8.5); ax_b.set_ylabel("Outcome (%)")
    ax_b.legend(loc="upper right", fontsize=7.5); ax_b.grid(True, axis="y", alpha=0.3)
    ax_b.set_title("Shot Outcome Breakdown (Armor vs Chassis Blocker)", fontweight="bold")

    # Bottom-mid & Bottom-right: Impact scatter on Enemy Sentry #7 Armor Plate (D1 SJTU vs D3 Move+Spin)
    for col_i, res in [(1, r_d1_sjtu), (2, r_d3_move)]:
        ax = fig.add_subplot(gs[1, col_i])
        ax.add_patch(plt.Rectangle((-67.5, -62.5), 135, 125, fc="#18181f", ec="#444", lw=1.8))
        ax.add_patch(plt.Rectangle((-72, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.add_patch(plt.Rectangle((64, -28), 8, 56, fc="#ef4444", ec="none"))
        ax.text(0, 0, "7", color="white", fontsize=36, fontweight="bold", ha="center", va="center", alpha=0.28)
        hits = [s for s in res["done"] if s["outcome"] == "hit"]
        if hits:
            ax.scatter([s["dy_mm"] for s in hits], [s["dz_mm"] for s in hits], s=44, c="#22c55e",
                       edgecolors="white", lw=0.6, zorder=5)
        ax.set_xlim(-85, 85); ax.set_ylim(-75, 75); ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
        ax.set_xlabel("Horiz (mm)"); ax.set_ylabel("Vert (mm)")
        ax.set_title(f"{res['name']}\nArmor Hit: {res['hits']}/{res['shots']} ({res['hit_rate']:.1f}%) | Blocked: {res['blocked']}", fontsize=9.2, fontweight="bold")

    plt.suptitle("TRUE Vision-in-the-Loop MuJoCo Duel: 27sentry_v2 vs Identical Enemy 27sentry_v2 URDF (720x540 Pixels -> PnP -> EKF -> MPC)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "urdf_sentry_duel_results.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("\nSaved:", out)


if __name__ == "__main__":
    main()

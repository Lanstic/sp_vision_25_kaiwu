"""TRUE Image-in-the-Loop Real2Sim in MuJoCo:
  MuJoCo hikrobot_cam (720x540, exact R_camera2gimbal & t_camera2gimbal, fovy=33.51 deg)
    -> Real OpenCV Red-Lightbar Corner Detector
    -> Real cv2.solvePnP(SOLVEPNP_IPPE) + Solver::optimize_yaw() [A/B: L2_cost vs SJTU_cost!]
    -> Real EKF (with v27 outlier & angle-flip R-weighting)
    -> Preview-Horizon TinyMPC + Hybrid STM32 AccFF (KI=12)
    -> Real 3D MuJoCo 20.7 m/s Ballistics & Armor Panel Collisions!

Outputs:
  - pnp_l2_vs_sjtu.png      (Direct PnP yaw RMSE & distance error: L2 vs SJTU_cost across -55..+55 deg)
  - vision_in_loop_hud.mp4  (Annotated 720x540 onboard HikRobot HUD showing detected corners, PnP box, EKF & hits!)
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

from build_scene import build_xml, SIM_DIR, SENTRY_POS, TARGET_POS, NUM_BULLETS
from run_real2sim import limit_rad, solve_ballistic_pitch, armor_positions_from_state, select_spin_armor_id
from closed_loop_tune import FullPreviewMPCSolver, RotatingTargetEKF

# Exact calibrated camera intrinsics & extrinsics from configs/sentry_main.yaml
K_MAT = np.array([
    [889.35414803811602, 0.0, 360.0],
    [0.0, 897.00131101616387, 270.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros(5, dtype=np.float64)  # MuJoCo pinhole renderer is distortion-free

R_CAM2GIMBAL = np.array([
    [-0.010306855224365696,  0.090407193089159524,  0.99585154926481068],
    [-0.99993798457698846,   0.0032695902323391923, -0.010645974817896628],
    [-0.0042184991993319935, -0.99589951763089646,   0.090367887255669022],
], dtype=np.float64)
T_CAM2GIMBAL = np.array([0.11420047514637587, -0.014498779217838579, 0.096454066273598038], dtype=np.float64)

# Exact SMALL_ARMOR_POINTS from tasks/auto_aim/solver.cpp
LIGHTBAR_LENGTH = 56e-3
SMALL_ARMOR_WIDTH = 135e-3
SMALL_ARMOR_PTS = np.array([
    [0.0,  SMALL_ARMOR_WIDTH / 2,  LIGHTBAR_LENGTH / 2],
    [0.0, -SMALL_ARMOR_WIDTH / 2,  LIGHTBAR_LENGTH / 2],
    [0.0, -SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2],
    [0.0,  SMALL_ARMOR_WIDTH / 2, -LIGHTBAR_LENGTH / 2],
], dtype=np.float64)


def detect_red_armors(rgb: np.ndarray):
    """Real traditional red-lightbar detector on 720x540 RGB frame.
    Returns list of 4-corner arrays [TL, TR, BR, BL] (matching SMALL_ARMOR_PTS order!).
    """
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    red_exc = r - np.maximum(g, b)
    mask = ((red_exc > 75) & (r > 130)).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bars = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 6:
            continue
        rect = cv2.minAreaRect(c)
        (cx, cy), (w, h), ang = rect
        # Ensure length is along vertical bar axis
        if w > h:
            w, h = h, w
            ang += 90.0
        if h < 5.0 or (h / max(w, 0.5)) < 1.3:
            continue
        # Extract top & bottom endpoints of the lightbar
        rad = math.radians(ang)
        # Direction vector along long axis (pointing downward +y in image)
        dx = -math.sin(rad) * (h * 0.5)
        dy = math.cos(rad) * (h * 0.5)
        if dy < 0:
            dx, dy = -dx, -dy
        top = np.array([cx - dx, cy - dy], dtype=np.float64)
        bot = np.array([cx + dx, cy + dy], dtype=np.float64)
        bars.append({"cx": cx, "cy": cy, "h": h, "top": top, "bot": bot})

    bars.sort(key=lambda x: x["cx"])
    # Score ALL candidate (i, j) pairs globally (matching real C++ detector.cpp + number classifier!)
    # rather than greedy i=0 first, which could cross-pair an edge-on side plate lightbar with the
    # front plate on asymmetric robots (r_FB > r_LR)!
    candidates = []
    h_img, w_img = rgb.shape[:2]
    for i in range(len(bars)):
        for j in range(i + 1, len(bars)):
            b1, b2 = bars[i], bars[j]
            dx = b2["cx"] - b1["cx"]
            dy = abs(b2["cy"] - b1["cy"])
            hm = 0.5 * (b1["h"] + b2["h"])
            hrat = max(b1["h"], b2["h"]) / max(1.0, min(b1["h"], b2["h"]))
            arat = dx / max(1.0, hm)
            if not (0.65 <= arat <= 3.1 and hrat < 1.55 and dy < hm * 0.75):
                continue
            # Reject pairs that contain another vertical lightbar strictly in between (cross-plate pair!)
            has_inner_bar = any(
                (b1["cx"] + 3.0 < bars[k]["cx"] < b2["cx"] - 3.0)
                and (abs(bars[k]["cy"] - 0.5 * (b1["cy"] + b2["cy"])) < hm * 1.2)
                for k in range(len(bars)) if k != i and k != j
            )
            if has_inner_bar:
                continue
            # Check dark armor panel + white digit center contrast (mimics TinyResNet classifier!)
            mx = int(np.clip(0.5 * (b1["cx"] + b2["cx"]), 2, w_img - 3))
            my = int(np.clip(0.5 * (b1["cy"] + b2["cy"]), 2, h_img - 3))
            rx = max(2, int(dx * 0.28))
            ry = max(2, int(hm * 0.45))
            patch = rgb[max(0, my - ry):min(h_img, my + ry + 1), max(0, mx - rx):min(w_img, mx + rx + 1)]
            gray_p = patch.mean(axis=2) if patch.size > 0 else np.zeros((1, 1))
            has_digit = (float(gray_p.max()) > 135.0) and (float(gray_p.min()) < 85.0)
            sc = abs(arat - 2.35) + 0.5 * (dy / hm) + (0.0 if has_digit else 3.0)
            candidates.append((sc, i, j))

    candidates.sort(key=lambda x: x[0])
    armors = []
    used = set()
    for sc, i, j in candidates:
        if i in used or j in used:
            continue
        b1, b2 = bars[i], bars[j]
        # Order matching SMALL_ARMOR_PTS: [TL(+y,+z), TR(-y,+z), BR(-y,-z), BL(+y,-z)]
        pts = np.array([b1["top"], b2["top"], b2["bot"], b1["bot"]], dtype=np.float64)
        armors.append(pts)
        used.add(i)
        used.add(j)
    return armors


def reproject_armor(xyz_world: np.ndarray, yaw: float, R_g2w: np.ndarray) -> np.ndarray:
    """Exact replica of Solver::reproject_armor() in tasks/auto_aim/solver.cpp."""
    sy, cy = math.sin(yaw), math.cos(yaw)
    pitch = math.radians(15.0)
    sp, cp = math.sin(pitch), math.cos(pitch)
    R_a2w = np.array([
        [cy * cp, -sy, cy * sp],
        [sy * cp,  cy, sy * sp],
        [    -sp, 0.0,      cp],
    ], dtype=np.float64)
    R_w2c = R_CAM2GIMBAL.T @ R_g2w.T
    R_a2c = R_w2c @ R_a2w
    t_a2c = R_CAM2GIMBAL.T @ (R_g2w.T @ xyz_world - T_CAM2GIMBAL)
    pts_c = (R_a2c @ SMALL_ARMOR_PTS.T).T + t_a2c
    pts_2d = (K_MAT @ (pts_c.T / np.maximum(pts_c[:, 2], 1e-4))).T[:, :2]
    return pts_2d


def sjtu_cost(refs: np.ndarray, pts: np.ndarray, inclined: float) -> float:
    """Exact replica of Solver::SJTU_cost() in tasks/auto_aim/solver.cpp."""
    cost = 0.0
    for i in range(4):
        p = (i + 1) % 4
        ref_d = refs[p] - refs[i]
        pt_d = pts[p] - pts[i]
        rn = max(1e-6, float(np.linalg.norm(ref_d)))
        pn = max(1e-6, float(np.linalg.norm(pt_d)))
        pixel_dis = (0.5 * (np.linalg.norm(refs[i] - pts[i]) + np.linalg.norm(refs[p] - pts[p])) + abs(rn - pn)) / rn
        cos_a = float(np.clip(np.dot(ref_d, pt_d) / (rn * pn), -1.0, 1.0))
        ang_dis = math.acos(cos_a)
        cost_i = (pixel_dis * math.sin(inclined)) ** 2 + (ang_dis * math.cos(inclined)) ** 2 * 2.0
        cost += math.sqrt(max(0.0, cost_i))
    return cost


def solve_armor_pnp(pts_2d: np.ndarray, R_g2w: np.ndarray, use_sjtu: bool = False):
    """Exact replica of Solver::solve() + Solver::optimize_yaw()."""
    ok, rvec, tvec = cv2.solvePnP(SMALL_ARMOR_PTS, pts_2d, K_MAT, DIST_COEFFS, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    xyz_c = tvec.flatten()
    xyz_g = R_CAM2GIMBAL @ xyz_c + T_CAM2GIMBAL
    xyz_w = R_g2w @ xyz_g
    obs_d = float(np.linalg.norm(xyz_w))

    # Gimbal yaw from R_g2w
    gimbal_yaw = math.atan2(R_g2w[1, 0], R_g2w[0, 0])
    # Sweep +-70 deg at 1 deg resolution (identical to Solver::optimize_yaw!)
    best_err = 1e18
    best_yaw = gimbal_yaw
    for i in range(-70, 71):
        inc = math.radians(i)
        yaw = limit_rad(gimbal_yaw + inc)
        proj = reproject_armor(xyz_w, yaw, R_g2w)
        if use_sjtu:
            err = sjtu_cost(proj, pts_2d, inc)
        else:
            err = float(np.sum(np.linalg.norm(pts_2d - proj, axis=1)))
        if err < best_err:
            best_err = err
            best_yaw = yaw
    return xyz_w, obs_d, best_yaw


def gimbal_rot_matrix(yaw: float, pitch: float) -> np.ndarray:
    """World rotation matrix of gimbal_pitch_body (Rz(yaw) @ Ry(pitch))."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    return Rz @ Ry


def benchmark_pnp_l2_vs_sjtu(xml_path: str):
    """Direct A/B test of L2_cost vs SJTU_cost on real rendered 720x540 MuJoCo HikRobot frames!"""
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    j_p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    d.qpos[m.jnt_qposadr[j_p]] = -0.0085
    r = mujoco.Renderer(m, height=540, width=720)
    R_g2w = gimbal_rot_matrix(0.0, -0.0085)

    angles_deg = np.linspace(-52, 52, 53)
    gt_list, err_l2, err_sjtu, d_err_list = [], [], [], []
    for a_deg in angles_deg:
        # Target front plate 2 (ang=pi) faces -X when q_spin=0 -> inward_yaw = 0 when a_deg=0
        th = math.radians(a_deg)
        d.qpos[m.jnt_qposadr[j_s]] = th
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera="hikrobot_cam")
        rgb = r.render().copy()
        armors = detect_red_armors(rgb)
        if not armors:
            continue
        # Pick armor closest to image horizontal center x=360
        pts = min(armors, key=lambda p: abs(np.mean(p[:, 0]) - 360.0))
        res_l2 = solve_armor_pnp(pts, R_g2w, use_sjtu=False)
        res_sj = solve_armor_pnp(pts, R_g2w, use_sjtu=True)
        if res_l2 is None or res_sj is None:
            continue
        # Ground truth inward_yaw = th (mod pi/2 near 0)
        gt_yaw = limit_rad(th)
        gt_d = math.hypot(3.40 - 0.25 * math.cos(th), -0.25 * math.sin(th))
        gt_list.append(a_deg)
        err_l2.append(math.degrees(limit_rad(res_l2[2] - gt_yaw)))
        err_sjtu.append(math.degrees(limit_rad(res_sj[2] - gt_yaw)))
        d_err_list.append(res_l2[1] - gt_d)
    r.close()

    el2 = np.array(err_l2)
    esj = np.array(err_sjtu)
    ed = np.array(d_err_list)
    print(f"=== Rendered-Image PnP Benchmark (N={len(gt_list)} angles in [-52,+52] deg) ===")
    print(f"  L2_cost   yaw RMSE = {np.sqrt(np.mean(el2**2)):.2f} deg (max={np.max(np.abs(el2)):.2f} deg, |err|>15d: {np.sum(np.abs(el2)>15)})")
    print(f"  SJTU_cost yaw RMSE = {np.sqrt(np.mean(esj**2)):.2f} deg (max={np.max(np.abs(esj)):.2f} deg, |err|>15d: {np.sum(np.abs(esj)>15)})")
    print(f"  PnP depth error    = {np.mean(ed):+.3f} +- {np.std(ed):.3f} m")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(gt_list, el2, "o-", ms=4, lw=1.4, color="#ef4444", label=f"Corner L2_cost (current solver.cpp) | RMSE={np.sqrt(np.mean(el2**2)):.2f}°")
    ax1.plot(gt_list, esj, "s-", ms=4, lw=1.4, color="#16a34a", label=f"SJTU_cost (solver.cpp L261) | RMSE={np.sqrt(np.mean(esj**2)):.2f}°")
    ax1.axhline(0, color="gray", ls="--", lw=0.8)
    ax1.set_ylabel("PnP Optimized Yaw Error (deg)"); ax1.legend(); ax1.grid(True, alpha=0.3)
    ax1.set_title("Real Rendered MuJoCo 720x540 HikRobot Camera: Solver::optimize_yaw() L2 vs SJTU_cost")
    ax2.plot(gt_list, ed * 100.0, "o-", ms=4, color="#0284c7", label=f"IPPE Depth Error (mean={np.mean(ed)*100:+.1f} cm)")
    ax2.axhline(0, color="gray", ls="--", lw=0.8)
    ax2.set_ylabel("Depth Error (cm)"); ax2.set_xlabel("True Plate Angle (deg)"); ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    out = os.path.join(SIM_DIR, "pnp_l2_vs_sjtu.png")
    plt.savefig(out, dpi=140); plt.close(fig)
    print("Saved:", out)
    return float(np.sqrt(np.mean(el2**2))), float(np.sqrt(np.mean(esj**2)))


def run_true_vision_in_loop(xml_path: str, use_sjtu: bool = True, target_w: float = -2.72, duration_s: float = 5.5):
    """Full end-to-end Image-in-the-Loop closed-loop test:
    Render 720x540 hikrobot_cam -> OpenCV detector -> IPPE PnP + optimize_yaw -> EKF -> Preview-MPC -> Hybrid STM32 -> 3D Bullets!
    """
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
    d.qpos[q_pitch_adr] = -0.0085
    d.qpos[q_spin_adr] = 0.25
    d.ctrl[2] = target_w
    mujoco.mj_forward(m, d)

    pivot_z = 0.081866 + 0.110246 + 0.145
    rel_cx, rel_cy, rel_cz = TARGET_POS[0] - SENTRY_POS[0], TARGET_POS[1] - SENTRY_POS[1], 0.22 - pivot_z
    center_yaw = math.atan2(rel_cy, rel_cx)
    v_bullet = 20.7
    L_MUZZLE = 0.31

    mpc_yaw = FullPreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=28.0)
    ekf = RotatingTargetEKF(0.0, target_w * 0.8)
    rng = np.random.default_rng(7)

    J_yaw = 0.0523
    K_cmd_to_nm = 2.4 / 30000.0
    yaw_iout, yaw_ve_prev = 0.0, 0.0
    usb_yaw_set, usb_pitch_set = 0.0, -0.0085
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc, cmd_pitch = 0.0, 0.0, 0.0, -0.0085
    cmd_fire = False
    locked_id, aim_ok_streak = -1, 0
    fire_active_until, next_shot_ready_t = -1.0, 1.0
    pending_shots, bullet_idx, bullet_state, shot_records = [], 0, {}, []
    obs_queue = []
    det_frames, total_cam_frames = 0, 0

    renderer = mujoco.Renderer(m, height=540, width=720)
    hud_path = os.path.join(SIM_DIR, "vision_in_loop_hud.mp4")
    writer = imageio.get_writer(hud_path, fps=28, codec="libx264", quality=8, macro_block_size=1)

    for step in range(int(duration_s * 1000)):
        t = step * 0.001
        d.ctrl[2] = target_w

        # 27.5 Hz TRUE Rendered Camera -> Real OpenCV Detector -> Real IPPE PnP + optimize_yaw!
        if step % 36 == 0:
            total_cam_frames += 1
            renderer.update_scene(d, camera="hikrobot_cam")
            rgb = renderer.render().copy()
            gy_cap, gp_cap = float(d.qpos[q_yaw_adr]), float(d.qpos[q_pitch_adr])
            R_g2w = gimbal_rot_matrix(gy_cap, gp_cap)
            armors_2d = detect_red_armors(rgb)
            hud = rgb.copy()
            if armors_2d:
                det_frames += 1
                for pts in armors_2d:
                    res = solve_armor_pnp(pts, R_g2w, use_sjtu=use_sjtu)
                    if res is not None:
                        xyz_w, obs_d, opt_yaw = res
                        # Convert inward_yaw back to target_spin convention (front plate has inward_yaw ~ 0 -> spin_th ~ 0)
                        obs_queue.append((t + 0.032, t, opt_yaw, obs_d))
                        # Draw yellow detected armor quad on HUD!
                        cv2.polylines(hud, [pts.astype(np.int32)], True, (255, 255, 0), 2)
                        cx_p, cy_p = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
                        cv2.putText(hud, f"{obs_d:.2f}m {math.degrees(opt_yaw):+.0f}d", (cx_p - 30, cy_p - 12),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
            # Draw green EKF projected 4 plates on HUD (just like auto_aim_debug_mpc!)
            th_now, w_now = ekf.state_at(t)
            for idx_a, a_xyza in enumerate(armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_now)):
                # Note armor_positions_from_state uses inward_yaw = ang + pi -> match reproject convention
                p_proj = reproject_armor(np.array(a_xyza[:3]), a_xyza[3], R_g2w)
                col = (255, 60, 60) if idx_a == locked_id else (0, 255, 0)
                cv2.polylines(hud, [p_proj.astype(np.int32)], True, col, 1)
            cv2.putText(hud, f"IMAGE-IN-LOOP REAL2SIM ({'SJTU' if use_sjtu else 'L2'}) t={t:.2f}s w={w_now:+.2f} rad/s {'FIRE' if cmd_fire else 'HOLD'}",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255) if not cmd_fire else (255, 80, 80), 2)
            hits_so_far = sum(1 for s in shot_records if s["hit"])
            cv2.putText(hud, f"3D Hits: {hits_so_far}/{len(shot_records)} | EKF rej={ekf.rejected} inf={ekf.angle_inflated}",
                        (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 255, 120), 2)
            writer.append_data(hud)

        while obs_queue and obs_queue[0][0] <= t:
            _, t_cap, obs_ang, obs_d = obs_queue.pop(0)
            ekf.update(t_cap, obs_ang, obs_d, pred_d=math.hypot(rel_cx, rel_cy))

        if step % 10 == 0:
            th_plan0, est_w = ekf.state_at(t + 0.012)
            gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
            armors_0 = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0)
            locked_id = select_spin_armor_id(armors_0, center_yaw, est_w, locked_id, leave_angle_deg=2.0)
            fly_s = 0.0
            for _ in range(3):
                ap = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0 + est_w * fly_s)[locked_id]
                _, fly_s = solve_ballistic_pitch(v_bullet, max(0.3, math.hypot(ap[0], ap[1]) - L_MUZZLE), ap[2])
            th_hit0 = th_plan0 + est_w * fly_s
            aim_xyza = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0)[locked_id]
            yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
            # Exact muzzle-to-target vertical elevation (fixes dz=-30mm!)
            d_horiz = math.hypot(aim_xyza[0], aim_xyza[1]) - L_MUZZLE
            dz_muzzle = aim_xyza[2] + L_MUZZLE * math.sin(float(d.qpos[q_pitch_adr]))
            pu0, _ = solve_ballistic_pitch(v_bullet, max(0.3, d_horiz), dz_muzzle)
            cmd_pitch = -pu0

            H, HALF, dt_h = mpc_yaw.H, mpc_yaw.HALF, mpc_yaw.dt
            pos_ref = np.zeros(H)
            sid = -1
            for k in range(H):
                tk = (k - HALF) * dt_h
                sid = select_spin_armor_id(armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_plan0 + est_w * tk), center_yaw, est_w, sid, leave_angle_deg=2.0)
                ak = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0 + est_w * tk)[sid]
                pos_ref[k] = limit_rad(math.atan2(ak[1], ak[0]) - yaw0)
            v0_h = float(np.median(np.diff(pos_ref[:6]) / dt_h))
            pt, vt, at = mpc_yaw.solve_full(np.array([pos_ref[0], v0_h]), pos_ref, n_iter=35)
            cmd_yaw = limit_rad(yaw0 + float(pt[HALF]))
            cmd_yaw_vel = float(vt[HALF])
            cmd_yaw_acc = float(at[HALF])

            k_la = min(H - 1, HALF + 4)
            la_err = max(abs(float(pos_ref[HALF] - pt[HALF])), abs(float(pos_ref[k_la] - pt[k_la])))
            dir_s = 1.0 if est_w > 0 else -1.0
            aim_la = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_hit0 + est_w * 0.04)[locked_id]
            imp = limit_rad(aim_la[3] - center_yaw) * dir_s
            sw = limit_rad(aim_xyza[3] - est_w * fly_s - center_yaw) * dir_s
            ok = (
                (math.radians(-58) < sw < math.radians(-1))
                and (math.radians(-32) < imp < math.radians(24))
                and (abs(limit_rad(yaw0 - gy)) < math.radians(1.1))
                and (abs(gyv - cmd_yaw_vel) < math.radians(20))
                and (la_err < math.radians(0.35))
            )
            aim_ok_streak = aim_ok_streak + 1 if ok else 0
            cmd_fire = (t >= 1.0) and (aim_ok_streak >= 2)

        # 1 kHz Hybrid STM32 controller (KI=12 + J_yaw * acc_ff + B * vel_ff)
        gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
        gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
        usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
        usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))
        w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * (gyv - cmd_yaw_vel), -12.0, 12.0) + cmd_yaw_vel
        ve = w_ref - gyv
        yaw_iout = float(np.clip(yaw_iout + 12.0 * ve, -6000.0, 6000.0))
        tau_ff = J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel
        d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm + tau_ff, -2.2, 2.2))
        yaw_ve_prev = ve
        d.ctrl[1] = float(np.clip(18.0 * (usb_pitch_set - gp) - 0.8 * gpv, -1.5, 1.5))

        if cmd_fire:
            fire_active_until = t + 0.015
        if t <= fire_active_until and t >= next_shot_ready_t:
            pending_shots.append(t + 0.040)
            next_shot_ready_t = t + 0.060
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
            rec = {"shot_id": bullet_idx, "launch_t": t, "hit": False, "dy_mm": None, "dz_mm": None}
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
                    rec["dy_mm"] = float(p_loc[1] * 1000.0)
                    rec["dz_mm"] = float(p_loc[2] * 1000.0)

    writer.close()
    renderer.close()
    done = [s for s in shot_records if s["launch_t"] <= duration_s - 0.25]
    hits = [s for s in done if s["hit"]]
    dx = [s["dy_mm"] for s in hits]
    dz = [s["dz_mm"] for s in hits]
    print(
        f"=== TRUE IMAGE-IN-LOOP REAL2SIM ({'SJTU' if use_sjtu else 'L2'}, w={target_w}) ===\n"
        f"  Detected frames: {det_frames}/{total_cam_frames} ({100.0*det_frames/max(1,total_cam_frames):.1f}%)\n"
        f"  3D Hits: {len(hits)}/{len(done)} ({100.0*len(hits)/max(1,len(done)):.1f}%) | "
        f"DPS={len(hits)/max(0.1, duration_s-1.25):.1f} hit/s\n"
        f"  Bullseye: x={np.mean(dx) if dx else 0:+.1f}+-{np.std(dx) if dx else 0:.1f} mm, "
        f"z={np.mean(dz) if dz else 0:+.1f}+-{np.std(dz) if dz else 0:.1f} mm\n"
        f"  Saved HUD video: {hud_path}"
    )


if __name__ == "__main__":
    xml_path = build_xml()
    rmse_l2, rmse_sjtu = benchmark_pnp_l2_vs_sjtu(xml_path)
    run_true_vision_in_loop(xml_path, use_sjtu=(rmse_sjtu <= rmse_l2), target_w=-2.72, duration_s=5.5)

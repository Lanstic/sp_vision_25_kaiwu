"""Launch interactive 3D MuJoCo viewer for 27sentry_v2 inside RMUL2027 3V3 arena.

Usage:
    e:\RM\sp_vision_25_kaiwu\sim_mujoco\.venv\Scripts\python.exe e:\RM\sp_vision_25_kaiwu\sim_mujoco\launch_viewer.py [--mode A|B|C] [--w -2.72]

Modes:
    A : Current v27 (locked-ID, vel_ff=1.40x, no acc FF)
    B : Preview-Horizon MPC + current STM32 (no acc FF)
    C : Preview-Horizon MPC + Computed-Torque AccFF (default, README Figure 2.1 level!)
"""
import argparse
import math
import time
import numpy as np
import mujoco
import mujoco.viewer

from build_scene import build_xml, SENTRY_POS, TARGET_POS, NUM_BULLETS
from run_real2sim import (
    PreviewMPCSolver,
    armor_positions_from_state,
    limit_rad,
    select_spin_armor_id,
    solve_ballistic_pitch,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["A", "B", "C"], default="C")
    parser.add_argument("--w", type=float, default=-2.72, help="Target spin speed (rad/s)")
    args = parser.parse_args()

    xml_path = build_xml()
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)

    j_yaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_yaw")
    j_pitch = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gimbal_pitch")
    j_spin = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "target_spin")
    q_yaw_adr, v_yaw_adr = m.jnt_qposadr[j_yaw], m.jnt_dofadr[j_yaw]
    q_pitch_adr, v_pitch_adr = m.jnt_qposadr[j_pitch], m.jnt_dofadr[j_pitch]
    q_spin_adr = m.jnt_qposadr[j_spin]

    muzzle_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "muzzle_site")
    bullet_qadrs = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]
    bullet_vadrs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"bullet_j_{i}")] for i in range(NUM_BULLETS)]

    target_w = args.w
    d.qpos[q_yaw_adr] = 0.0
    d.qpos[q_pitch_adr] = 0.02
    d.ctrl[2] = target_w
    mujoco.mj_forward(m, d)

    pivot_z = 0.081866 + 0.110246 + 0.145
    rel_cx = TARGET_POS[0] - SENTRY_POS[0]
    rel_cy = TARGET_POS[1] - SENTRY_POS[1]
    rel_cz = 0.22 - pivot_z
    mpc_yaw = PreviewMPCSolver(horizon=100, dt=0.01, q_pos=9e6, r_acc=1.0, max_acc=25.0)
    rng = np.random.default_rng(0)

    J_yaw = 0.0523
    K_cmd_to_nm = 2.4 / 30000.0
    yaw_iout = 0.0
    yaw_ve_prev = 0.0
    usb_yaw_set = 0.0
    usb_pitch_set = 0.02
    cmd_yaw, cmd_yaw_vel, cmd_yaw_acc, cmd_pitch = 0.0, 0.0, 0.0, 0.02
    locked_id = -1
    aim_ok_streak = 0
    fire_until = -1.0
    next_shot_t = 0.5
    pending = []
    b_idx = 0

    print(f"Launching MuJoCo 3D Interactive Viewer [Mode={args.mode}, target_w={target_w:.2f} rad/s]...")
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat[:] = [2.3, 2.4, 0.35]
        viewer.cam.distance = 4.6
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 105.0
        step = 0
        while viewer.is_running():
            t_wall = time.perf_counter()
            for _ in range(16):
                t = step * 0.001
                d.ctrl[2] = target_w
                if step % 10 == 0:
                    th = float(d.qpos[q_spin_adr]) + target_w * 0.038
                    armors_0 = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th)
                    center_yaw = math.atan2(rel_cy, rel_cx)
                    locked_id = select_spin_armor_id(armors_0, center_yaw, target_w, locked_id, 2.0)
                    fly_s = 0.0
                    for _ in range(3):
                        ap = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th + target_w * fly_s)[locked_id]
                        _, fly_s = solve_ballistic_pitch(20.7, math.hypot(ap[0], ap[1]), ap[2])
                    th_h = th + target_w * fly_s
                    aim_xyza = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_h)[locked_id]
                    yaw0 = limit_rad(math.atan2(aim_xyza[1], aim_xyza[0]))
                    pu, _ = solve_ballistic_pitch(20.7, math.hypot(aim_xyza[0], aim_xyza[1]), aim_xyza[2])
                    cmd_pitch = -pu
                    if args.mode == "A":
                        ap0 = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_h - target_w * 0.01)[locked_id]
                        ap1 = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_h + target_w * 0.01)[locked_id]
                        vy = limit_rad(math.atan2(ap1[1], ap1[0]) - math.atan2(ap0[1], ap0[0])) / 0.02
                        cmd_yaw, cmd_yaw_vel, cmd_yaw_acc = yaw0, 1.40 * vy, 0.0
                        plan_vel_chk = vy
                        imp_lo, sw_lo = -42.0, -65.0
                    else:
                        pos_ref = np.zeros(mpc_yaw.H)
                        sid = -1
                        for k in range(mpc_yaw.H):
                            tk = (k - mpc_yaw.HALF) * mpc_yaw.dt
                            sid = select_spin_armor_id(armor_positions_from_state(rel_cx, rel_cy, rel_cz, th + target_w * tk), center_yaw, target_w, sid, 2.0)
                            ak = armor_positions_from_state(rel_cx, rel_cy, rel_cz, th_h + target_w * tk)[sid]
                            pos_ref[k] = limit_rad(math.atan2(ak[1], ak[0]) - yaw0)
                        v0_h = float(np.median(np.diff(pos_ref[:6]) / mpc_yaw.dt))
                        pr, vo, ao = mpc_yaw.solve(np.array([pos_ref[0], v0_h]), pos_ref, n_iter=35)
                        cmd_yaw = limit_rad(yaw0 + pr)
                        cmd_yaw_vel = (0.85 if args.mode == "B" else 1.0) * vo
                        cmd_yaw_acc = ao if args.mode == "C" else 0.0
                        plan_vel_chk = vo
                        imp_lo, sw_lo = -30.0, -55.0
                    gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
                    dir_s = -1.0 if target_w < 0 else 1.0
                    imp = limit_rad(aim_xyza[3] - center_yaw) * dir_s
                    sw = limit_rad(aim_xyza[3] - target_w * fly_s - center_yaw) * dir_s
                    ok = (math.radians(sw_lo) < sw < math.radians(-2) and math.radians(imp_lo) < imp < math.radians(18)
                          and abs(limit_rad(yaw0 - gy)) < math.radians(1.25)
                          and abs(gyv - plan_vel_chk) < math.radians(22.0)
                          and abs(limit_rad(yaw0 - cmd_yaw)) < math.radians(0.8))
                    aim_ok_streak = aim_ok_streak + 1 if ok else 0
                    if aim_ok_streak >= 2:
                        fire_until = t + 0.025

                gy, gyv = float(d.qpos[q_yaw_adr]), float(d.qvel[v_yaw_adr])
                gp, gpv = float(d.qpos[q_pitch_adr]), float(d.qvel[v_pitch_adr])
                usb_yaw_set = limit_rad(usb_yaw_set + np.clip(limit_rad(cmd_yaw - usb_yaw_set), -0.01, 0.01))
                usb_pitch_set += float(np.clip(cmd_pitch - usb_pitch_set, -0.01, 0.01))
                if args.mode == "C":
                    tau_ff = J_yaw * cmd_yaw_acc + 0.045 * cmd_yaw_vel + 0.025 * np.tanh(cmd_yaw_vel * 8.0)
                    tau_fb = 12.0 * limit_rad(cmd_yaw - gy) + 1.15 * (cmd_yaw_vel - gyv)
                    d.ctrl[0] = float(np.clip(tau_ff + tau_fb, -2.2, 2.2))
                else:
                    w_ref = np.clip(11.0 * limit_rad(usb_yaw_set - gy) - 0.30 * gyv, -12.0, 12.0) + cmd_yaw_vel
                    ve = w_ref - gyv
                    yaw_iout = float(np.clip(yaw_iout + 35.0 * ve, -12000.0, 12000.0))
                    d.ctrl[0] = float(np.clip((7000.0 * ve + yaw_iout + 200.0 * (ve - yaw_ve_prev)) * K_cmd_to_nm, -2.2, 2.2))
                    yaw_ve_prev = ve
                d.ctrl[1] = float(np.clip(18.0 * (usb_pitch_set - gp) - 0.8 * gpv - 0.35 * 9.81 * 0.05 * math.cos(gp), -1.5, 1.5))

                if t <= fire_until and t >= next_shot_t:
                    pending.append(t + 0.040)
                    next_shot_t = t + 0.060
                while pending and pending[0] <= t:
                    pending.pop(0)
                    bi = b_idx % NUM_BULLETS
                    b_idx += 1
                    mp = d.site_xpos[muzzle_sid].copy()
                    mm = d.site_xmat[muzzle_sid].reshape(3, 3)
                    dl = np.array([1.0, rng.normal(0, 0.003), rng.normal(0, 0.003)])
                    dl /= np.linalg.norm(dl)
                    qa, va = bullet_qadrs[bi], bullet_vadrs[bi]
                    d.qpos[qa:qa + 3] = mp
                    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
                    d.qvel[va:va + 3] = mm @ (dl * 20.7)
                    d.qvel[va + 3:va + 6] = 0
                mujoco.mj_step(m, d)
                step += 1

            viewer.sync()
            dt_rem = 0.016 - (time.perf_counter() - t_wall)
            if dt_rem > 0:
                time.sleep(dt_rem)


if __name__ == "__main__":
    main()

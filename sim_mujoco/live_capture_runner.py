#!/usr/bin/env python3
"""
Mandatory Pre-Fire ESC Check + Structured Real2Sim Data Acquisition Runner.

Usage examples:
  # 1) Pre-fire ESC check only (safe, no motors moved):
  python sim_mujoco/live_capture_runner.py --check-only

  # 2) No-fire tracking + full 100Hz Real2Sim capture:
  python sim_mujoco/live_capture_runner.py --run-id v30_nofire --duration 10 --target-note "3m -0.42r/s no-fire"

  # 3) Live-fire run (ALWAYS enforces 5-ESC pre-check first; aborts if any ESC is offline/faulted):
  python sim_mujoco/live_capture_runner.py --run-id v30_live --duration 22 --allow-fire --spinup-s 5.0 --burst-ms 15000 --target-note "3m -0.42r/s red3"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

JETSON_HOST = os.environ.get("JETSON_HOST", "192.168.123.50")
JETSON_USER = "paimiomio"
JETSON_PASS = "062858"
JETSON_ROOT = "/home/paimiomio/sp_vision_25_kaiwu_main"

LOCAL_VISION_ROOT = Path(r"e:\RM\sp_vision_25_kaiwu")
LOCAL_CTRL_ROOT = Path(r"e:\RM\sentry_ctrl")
REAL_LOGS_DIR = LOCAL_VISION_ROOT / "sim_mujoco" / "real_logs"
VENV_PYTHON = LOCAL_VISION_ROOT / "sim_mujoco" / ".venv" / "Scripts" / "python.exe"

ESC_NAMES = [
    (0, "CH1"),
    (1, "CH2"),
    (2, "CH3"),
    (3, "CH4"),
    (4, "YAW"),
    (5, "PITCH"),
    (6, "TRIG"),
    (7, "FRIC_L"),
    (8, "FRIC_R"),
]
FIRE_CRITICAL_MASK = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8)


def ssh_connect():
    import paramiko

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(JETSON_HOST, username=JETSON_USER, password=JETSON_PASS, timeout=10)
    return c


def ssh_exec(c, cmd: str, timeout: int = 120) -> tuple[int, str, str]:
    _, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def git_info(repo: Path) -> dict:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--short"], text=True
        ).strip()
        return {"head": head, "dirty": bool(status), "status": status.splitlines()[:20]}
    except Exception as e:
        return {"error": str(e)}


def run_esc_precheck(c, config_rel: str) -> tuple[bool, str]:
    ssh_exec(c, "pkill -x auto_aim_debug_mpc || true; sleep 0.3", timeout=15)
    cmd = f"cd {JETSON_ROOT} && ./build/auto_aim_debug_mpc {config_rel} --check-esc-only"
    rc, out, err = ssh_exec(c, cmd, timeout=20)
    combined = (out + "\n" + err).strip()
    return (rc == 0), combined


def summarize_and_plot(jsonl_path: Path, plot_path: Path, run_id: str, note: str) -> dict:
    try:
        import numpy as np
    except ModuleNotFoundError:
        if VENV_PYTHON.exists():
            proc = subprocess.run(
                [
                    str(VENV_PYTHON),
                    str(Path(__file__).resolve()),
                    "--plot-only",
                    str(jsonl_path),
                    "--plot-out",
                    str(plot_path),
                    "--run-id",
                    run_id,
                    "--target-note",
                    note,
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0:
                for line in reversed(proc.stdout.splitlines()):
                    if line.startswith("SUMMARY_JSON="):
                        return json.loads(line[len("SUMMARY_JSON=") :])
            return {"plot_error": proc.stderr.strip() or proc.stdout.strip()}
        return {"error": "numpy not installed"}

    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if not rows:
        return {"rows": 0, "error": "empty telemetry"}

    t = np.array([r.get("t", 0.0) for r in rows], dtype=float)
    gy = np.array([r.get("gimbal_yaw", 0.0) for r in rows], dtype=float)
    gyv = np.array([r.get("gimbal_yaw_vel", 0.0) for r in rows], dtype=float)
    gp = np.array([r.get("gimbal_pitch", 0.0) for r in rows], dtype=float)
    py = np.array([r.get("plan_yaw", 0.0) for r in rows], dtype=float)
    pyv = np.array([r.get("plan_yaw_vel", 0.0) for r in rows], dtype=float)
    pya = np.array([r.get("plan_yaw_acc", 0.0) for r in rows], dtype=float)
    pp = np.array([r.get("plan_pitch", 0.0) for r in rows], dtype=float)
    ye = np.degrees(np.array([r.get("yaw_err", 0.0) for r in rows], dtype=float))
    pe = np.degrees(np.array([r.get("pitch_err", 0.0) for r in rows], dtype=float))
    ctrl = np.array([r.get("control", 0) for r in rows], dtype=int)
    s_fric = np.array([r.get("send_fric", 0) for r in rows], dtype=int)
    s_fire = np.array([r.get("send_fire", 0) for r in rows], dtype=int)
    aim_ok = np.array([r.get("aim_on_ok", 0) for r in rows], dtype=int)
    blind = np.array([r.get("blind_locked", 0) for r in rows], dtype=int)
    w = np.array([r.get("ekf_w", r.get("w", 0.0)) for r in rows], dtype=float)
    ekf_r = np.array([r.get("ekf_r", 0.0) for r in rows], dtype=float)
    ekf_l = np.array([r.get("ekf_l", 0.0) for r in rows], dtype=float)
    ekf_h = np.array([r.get("ekf_h", 0.0) for r in rows], dtype=float)
    obs_d = np.array([r.get("obs_d", 0.0) for r in rows], dtype=float)
    obs_v = np.array([r.get("obs_valid", 0) for r in rows], dtype=int)
    fps = np.array([r.get("fps", 0.0) for r in rows], dtype=float)
    esc_ok = np.array([r.get("esc_ok", 0) for r in rows], dtype=int)
    esc_mask = np.array([r.get("esc_mask", 0) for r in rows], dtype=int)
    f1_rpm = np.array([r.get("fric1_rpm", 0) for r in rows], dtype=float)
    f2_rpm = np.array([r.get("fric2_rpm", 0) for r in rows], dtype=float)
    tr_rpm = np.array([r.get("trig_rpm", 0) for r in rows], dtype=float)
    y_cur = np.array([r.get("yaw_cur", 0) for r in rows], dtype=float)
    p_cur = np.array([r.get("pitch_cur", 0) for r in rows], dtype=float)

    dt_med = float(np.median(np.diff(t))) if len(t) > 2 else 0.01
    trk_mask = ctrl == 1
    valid_fps = fps[fps > 1.0]

    # Yaw-vel cross-correlation & lag (for Real2Sim servo latency tracking)
    best_r, best_lag_ms = 0.0, 0.0
    if np.sum(trk_mask) > 50 and np.std(pyv[trk_mask]) > 0.05 and np.std(gyv[trk_mask]) > 0.05:
        a = pyv[trk_mask] - np.mean(pyv[trk_mask])
        b = gyv[trk_mask] - np.mean(gyv[trk_mask])
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom > 1e-6:
            for lag in range(-15, 16):
                if lag >= 0:
                    aa, bb = a[: len(a) - lag] if lag else a, b[lag:]
                else:
                    aa, bb = a[-lag:], b[: len(b) + lag]
                if len(aa) < 20:
                    continue
                r_val = float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-9))
                if r_val > best_r:
                    best_r = r_val
                    best_lag_ms = lag * dt_med * 1000.0

    # Detect approximate shot dips on friction wheels when firing
    f1_fwd = np.abs(f1_rpm)
    f2_fwd = np.abs(f2_rpm)
    f_avg = 0.5 * (f1_fwd + f2_fwd)
    fire_idxs = np.where(s_fire == 1)[0]
    shot_dip_count = 0
    if len(fire_idxs) > 10:
        df = np.diff(f_avg)
        in_dip = False
        for i in range(1, len(df)):
            if s_fric[i] == 1 and f_avg[i] > 3500 and df[i] < -80:
                if not in_dip:
                    shot_dip_count += 1
                    in_dip = True
            elif df[i] > 10:
                in_dip = False

    summary = {
        "rows": int(len(rows)),
        "duration_s": round(float(t[-1] - t[0]), 2) if len(t) > 1 else 0.0,
        "dt_median_ms": round(dt_med * 1000.0, 2),
        "fps_median": round(float(np.median(valid_fps)), 1) if len(valid_fps) else 0.0,
        "esc_ok_pct": round(100.0 * float(np.mean(esc_ok)), 2),
        "esc_mask_min": int(np.min(esc_mask)),
        "control_pct": round(100.0 * float(np.mean(trk_mask)), 1),
        "fire_cmd_ticks": int(np.sum(s_fire == 1)),
        "yaw_err_rms_deg": round(float(np.sqrt(np.mean(ye[trk_mask] ** 2))), 3) if np.any(trk_mask) else 0.0,
        "yaw_err_mean_deg": round(float(np.mean(ye[trk_mask])), 3) if np.any(trk_mask) else 0.0,
        "pitch_err_rms_deg": round(float(np.sqrt(np.mean(pe[trk_mask] ** 2))), 3) if np.any(trk_mask) else 0.0,
        "pitch_err_mean_deg": round(float(np.mean(pe[trk_mask])), 3) if np.any(trk_mask) else 0.0,
        "yaw_vel_corr_r": round(best_r, 3),
        "yaw_vel_lag_ms": round(best_lag_ms, 1),
        "w_median_radps": round(float(np.median(w[trk_mask])), 3) if np.any(trk_mask) else 0.0,
        "obs_d_median_m": round(float(np.median(obs_d[obs_v == 1])), 3) if np.any(obs_v == 1) else 0.0,
        "fric_peak_rpm": round(float(np.max(f_avg)), 0) if len(f_avg) else 0.0,
        "trig_peak_rpm": round(float(np.max(np.abs(tr_rpm))), 0) if len(tr_rpm) else 0.0,
        "fric_dip_events": int(shot_dip_count),
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(6, 1, figsize=(14, 16), sharex=True)
        fig.suptitle(
            f"Real2Sim Capture: {run_id} ({note}) | FPS={summary['fps_median']} | "
            f"YawRMS={summary['yaw_err_rms_deg']}° PitchMean={summary['pitch_err_mean_deg']}° | "
            f"VelCorr r={summary['yaw_vel_corr_r']}@{summary['yaw_vel_lag_ms']}ms | ESC={summary['esc_ok_pct']}%",
            fontsize=11,
        )

        # 1) Yaw angle & vel
        ax = axes[0]
        ax.plot(t, np.degrees(py), label="plan_yaw (deg)", alpha=0.85)
        ax.plot(t, np.degrees(gy), label="gimbal_yaw (deg)", alpha=0.85)
        ax2 = ax.twinx()
        ax2.plot(t, pyv, "--", color="tab:green", alpha=0.55, label="plan_yaw_vel")
        ax2.plot(t, gyv, ":", color="tab:red", alpha=0.7, label="gimbal_yaw_vel")
        ax.set_ylabel("Yaw (deg)")
        ax2.set_ylabel("Yaw Vel (rad/s)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2) Pitch & tracking errors
        ax = axes[1]
        ax.plot(t, np.degrees(pp), label="plan_pitch (deg)")
        ax.plot(t, np.degrees(gp), label="gimbal_pitch (deg)")
        ax2 = ax.twinx()
        ax2.plot(t, ye, color="tab:purple", alpha=0.5, label="yaw_err (deg)")
        ax2.plot(t, pe, color="tab:brown", alpha=0.5, label="pitch_err (deg)")
        ax2.set_ylim(-6, 6)
        ax.set_ylabel("Pitch (deg)")
        ax2.set_ylabel("Err (deg)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3) Real2Sim Plant ID: GM6020 currents vs plan_yaw_acc
        ax = axes[2]
        ax.plot(t, y_cur, label="yaw_cur (GM6020)", color="tab:blue")
        ax.plot(t, p_cur, label="pitch_cur (GM6020)", color="tab:orange", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(t, pya, "--", color="tab:red", alpha=0.55, label="plan_yaw_acc (rad/s²)")
        ax.set_ylabel("Current (counts)")
        ax2.set_ylabel("Acc (rad/s²)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # 4) EKF states + Raw PnP obs_d
        ax = axes[3]
        ax.plot(t, w, label="ekf_w (rad/s)", color="tab:blue")
        ax2 = ax.twinx()
        ax2.plot(t, ekf_r, label="ekf_r (m)", color="tab:green")
        ax2.plot(t, ekf_l, label="ekf_l (m)", color="tab:orange")
        ax2.plot(t, ekf_h, label="ekf_h (m)", color="tab:purple")
        valid_o = obs_v == 1
        if np.any(valid_o):
            ax2.scatter(t[valid_o], obs_d[valid_o] - np.median(obs_d[valid_o]), s=4, color="gray", alpha=0.4, label="obs_d - med (m)")
        ax.set_ylabel("w (rad/s)")
        ax2.set_ylabel("Geom / d_dev (m)")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # 5) Friction wheels & Trigger RPM
        ax = axes[4]
        ax.plot(t, f1_fwd, label="|fric1_rpm|", color="tab:blue")
        ax.plot(t, f2_fwd, label="|fric2_rpm|", color="tab:cyan", alpha=0.85)
        ax.plot(t, np.abs(tr_rpm), label="|trig_rpm|", color="tab:red", alpha=0.8)
        ax.set_ylabel("RPM")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)

        # 6) ESC Health + Fire Gate
        ax = axes[5]
        ax.fill_between(t, 0, s_fric * 0.8, alpha=0.2, color="orange", label="send_fric")
        ax.fill_between(t, 0, s_fire * 1.0, alpha=0.45, color="red", label="send_fire")
        ax.plot(t, esc_ok * 1.15, color="green", lw=1.5, label="esc_ok")
        ax.plot(t, aim_ok * 0.9, "--", color="blue", alpha=0.6, label="aim_on_ok")
        ax.plot(t, blind * 0.5, ":", color="black", label="blind_locked")
        ax.set_ylim(-0.05, 1.3)
        ax.set_ylabel("Flags")
        ax.set_xlabel("Time (s)")
        ax.legend(loc="upper left", ncol=5, fontsize=8)
        ax.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(plot_path, dpi=130)
        plt.close(fig)
    except Exception as e:
        summary["plot_error"] = str(e)

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-Fire ESC Check + Real2Sim Live Capture Runner")
    ap.add_argument("--check-only", action="store_true", help="Only run STM32/Jetson 9-ESC health check and exit")
    ap.add_argument("--plot-only", default="", help="Internal: summarize and plot an existing JSONL file")
    ap.add_argument("--plot-out", default="", help="Internal: output PNG path for --plot-only")
    ap.add_argument("--run-id", default="test", help="Short label for this capture (e.g. v30_r26)")
    ap.add_argument("--config", default="configs/sentry_main.yaml", help="Config path relative to Jetson repo root")
    ap.add_argument("--duration", type=float, default=10.0, help="Run duration in seconds")
    ap.add_argument("--allow-fire", action="store_true", help="Enable firing (REQUIRES 5-ESC pre-check PASS)")
    ap.add_argument("--spinup-s", type=float, default=5.0, help="Friction wheel spinup seconds before burst")
    ap.add_argument("--burst-ms", type=int, default=0, help="Burst duration in ms (0=continuous gate)")
    ap.add_argument("--init-pitch", type=float, default=999.0, help="Initial pitch hold in rad (999=disabled)")
    ap.add_argument("--no-control", action="store_true", help="Read-only vision/telemetry (no gimbal commands)")
    ap.add_argument("--plot-host", default="", help="Optional PlotJuggler UDP target IP")
    ap.add_argument("--target-note", default="", help="Scenario note saved in meta.json for Real2Sim")
    args = ap.parse_args()

    if args.plot_only:
        jp = Path(args.plot_only)
        pp = Path(args.plot_out) if args.plot_out else jp.with_name("real2sim_summary.png")
        summary = summarize_and_plot(jp, pp, args.run_id, args.target_note)
        print("SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False))
        return 0

    c = ssh_connect()
    try:
        print("=== [1/3] Running Mandatory Pre-Fire ESC Online Check ===")
        esc_ok, esc_out = run_esc_precheck(c, args.config)
        print(esc_out)

        if args.check_only:
            print(f"\nESC_PRECHECK_RESULT={'PASS' if esc_ok else 'FAIL'}")
            return 0 if esc_ok else 2

        if args.allow_fire and not esc_ok:
            print("\n[ABORT] Pre-fire ESC check FAILED! Refusing to spin friction wheels or fire.")
            return 2

        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REAL_LOGS_DIR / f"{stamp}_{args.run_id}"
        out_dir.mkdir(parents=True, exist_ok=True)

        remote_jsonl = f"/tmp/r2s_{args.run_id}.jsonl"
        remote_video = f"/tmp/r2s_{args.run_id}.avi"
        remote_log = f"/tmp/r2s_{args.run_id}.log"

        cmd_parts = [
            f"cd {JETSON_ROOT}",
            "&&",
            f"rm -f {remote_jsonl} {remote_video} {remote_log}",
            "&&",
            f"timeout -s INT {args.duration:.1f}s ./build/auto_aim_debug_mpc {args.config}",
            "--headless",
            f"--log-jsonl={remote_jsonl}",
            f"--save-video={remote_video}",
        ]
        if args.no_control:
            cmd_parts.append("--no-control")
        if args.allow_fire:
            cmd_parts.append("--allow-fire")
            cmd_parts.append(f"--spinup-s={args.spinup_s:.2f}")
            if args.burst_ms > 0:
                cmd_parts.append(f"--burst-ms={args.burst_ms}")
        if args.init_pitch < 100.0:
            cmd_parts.append(f"--init-pitch={args.init_pitch:.3f}")
        if args.plot_host:
            cmd_parts.append(f"--plot-host={args.plot_host}")

        full_cmd = " ".join(cmd_parts) + f" > {remote_log} 2>&1; echo EXIT_CODE=$?"
        print(f"\n=== [2/3] Running Capture ({args.duration:.1f}s, allow_fire={args.allow_fire}) ===")
        print("CMD:", full_cmd)
        rc, out, err = ssh_exec(c, full_cmd, timeout=int(args.duration) + 40)
        print(out.strip())
        if err.strip():
            print("STDERR:", err.strip())

        print(f"\n=== [3/3] Archiving Real2Sim Bundle -> {out_dir} ===")
        sftp = c.open_sftp()
        for rpath, lname in [
            (remote_log, "stdout.log"),
            (remote_jsonl, "telemetry.jsonl"),
            (remote_video, "onboard.avi"),
            (f"{JETSON_ROOT}/{args.config}", "sentry_main.yaml"),
        ]:
            try:
                sftp.get(rpath, str(out_dir / lname))
                sz = (out_dir / lname).stat().st_size
                print(f"  PULLED {lname}: {sz / 1024.0:.1f} KB")
            except Exception as e:
                print(f"  WARN missing {lname}: {e}")
        sftp.close()

        summary = {}
        jsonl_local = out_dir / "telemetry.jsonl"
        if jsonl_local.exists() and jsonl_local.stat().st_size > 0:
            summary = summarize_and_plot(
                jsonl_local, out_dir / "real2sim_summary.png", args.run_id, args.target_note
            )

        meta = {
            "run_id": args.run_id,
            "timestamp": stamp,
            "target_note": args.target_note,
            "args": vars(args),
            "esc_precheck_ok": esc_ok,
            "esc_precheck_output": esc_out,
            "git_vision": git_info(LOCAL_VISION_ROOT),
            "git_ctrl": git_info(LOCAL_CTRL_ROOT),
            "summary": summary,
        }
        (out_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("\n=== Real2Sim Summary ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"ARCHIVE_DIR={out_dir}")
        return 0
    finally:
        c.close()


if __name__ == "__main__":
    sys.exit(main())

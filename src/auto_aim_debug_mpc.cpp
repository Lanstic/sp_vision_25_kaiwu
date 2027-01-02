#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <thread>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/thread_safe_queue.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                          | 输出命令行参数说明}"
  "{headless       |                          | 无界面模式（不调用cv::imshow，适合Jetson远程运行）}"
  "{no-control     |                          | 仅识别预测与PlotJuggler遥测，不下发云台控制指令}"
  "{allow-fire     |                          | 允许向电控下发开火位（默认强制禁止，开火前强制电调全在线自检）}"
  "{check-esc-only |                          | 仅连接下位机检查9路电调在线与发射故障状态后退出(0=通过,2=异常)}"
  "{log-jsonl      |                          | 100Hz Real2Sim全量遥测JSONL保存路径}"
  "{plot-host      | 127.0.0.1                | PlotJuggler UDP目标IP（默认本机供ROS2桥转发）}"
  "{plot-port      | 9870                     | PlotJuggler UDP目标端口}"
  "{init-pitch     | 999                      | 若非999，启动无目标时先保持该pitch指令(rad)以便抬头寻靶}"
  "{save-snap      |                          | 每1秒保存一张带重投影调试框的图片路径}"
  "{burst-ms       | 0                        | 受控短点射校准时长(ms)，>0且allow-fire=true时：锁定1s->摩擦轮预转->点射burst-ms->停火}"
  "{@config-path   | configs/sentry_main.yaml | 位置参数，yaml配置文件路径 }";

namespace
{
struct ObsSnapshot
{
  uint64_t frame_id = 0;
  std::chrono::steady_clock::time_point stamp{};
  bool valid = false;
  int n_solved = 0;
  int tracker_state_id = 0;
  double x = 0.0, y = 0.0, z = 0.0, d = 0.0;
  double yaw = 0.0, yaw_raw = 0.0, conf = 0.0;
  int name = -1;
  double cx = 0.0, cy = 0.0, px_w = 0.0, px_h = 0.0;
  bool valid2 = false;
  double x2 = 0.0, y2 = 0.0, z2 = 0.0, yaw2 = 0.0;
};

int encode_tracker_state(const std::string & s)
{
  if (s == "detecting") return 1;
  if (s == "tracking") return 2;
  if (s == "temp_lost") return 3;
  if (s == "switching") return 4;
  return 0;
}

double r4(double v)
{
  return std::isfinite(v) ? (std::round(v * 10000.0) * 1e-4) : 0.0;
}

std::string format_missing_fire_escs(uint16_t mask)
{
  std::ostringstream oss;
  bool first = true;
  auto add = [&](uint16_t bit, const char * name) {
    if ((mask & bit) == 0U) {
      if (!first) oss << ",";
      oss << name;
      first = false;
    }
  };
  add(io::ESC_BIT_YAW, "YAW");
  add(io::ESC_BIT_PITCH, "PITCH");
  add(io::ESC_BIT_TRIG, "TRIG");
  add(io::ESC_BIT_FRIC_L, "FRIC_L");
  add(io::ESC_BIT_FRIC_R, "FRIC_R");
  return first ? "NONE" : oss.str();
}

bool is_fire_esc_healthy(const io::GimbalState & gs)
{
  const bool fresh = gs.shoot_telem_valid && (gs.shoot_telem_age_ms <= 300);
  const bool mask_ok =
    ((gs.esc_online_mask & io::ESC_MASK_FIRE_CRITICAL) == io::ESC_MASK_FIRE_CRITICAL);
  const bool no_fric_fault = ((gs.shoot_flags & 0x02U) == 0U);
  const bool no_jam_lock = ((gs.shoot_flags & 0x04U) == 0U);
  return fresh && mask_ok && no_fric_fault && no_jam_lock;
}

bool run_esc_precheck(io::Gimbal & gimbal, double timeout_s)
{
  const auto start = std::chrono::steady_clock::now();
  io::GimbalState gs{};
  while (tools::delta_time(std::chrono::steady_clock::now(), start) < timeout_s) {
    gs = gimbal.state();
    if (gs.shoot_telem_valid && gs.shoot_telem_rx_count >= 3U) {
      break;
    }
    std::this_thread::sleep_for(20ms);
  }
  gs = gimbal.state();
  const auto b = [&](uint16_t bit) { return (gs.esc_online_mask & bit) ? "OK" : "OFF"; };

  if (!gs.shoot_telem_valid) {
    tools::logger()->error(
      "[ESC_CHECK] TIMEOUT ({:.1f}s) waiting for STM32 0x0D telemetry! imu_rx={} info_rx={} info_state=0x{:02X}",
      timeout_s, gs.imu_rx_count, gs.robot_info_rx_count, gs.robot_info_state);
    return false;
  }

  const bool ok = is_fire_esc_healthy(gs);
  const bool fric_ready = (gs.shoot_flags & 0x01U) != 0U;
  const bool fric_fault = (gs.shoot_flags & 0x02U) != 0U;
  const bool jam_lock = (gs.shoot_flags & 0x04U) != 0U;
  const bool rc_ok = (gs.shoot_flags & 0x08U) != 0U;
  const std::string line = fmt::format(
    "[ESC_CHECK] {} | YAW={}({}C) PITCH={}({}C) TRIG={} FRIC_L={}({}C,{}rpm) FRIC_R={}({}C,{}rpm) | "
    "CH1={} CH2={} CH3={} CH4={} | mask=0x{:03X} fric_ready={} fault={} jam={} rc={} rx={} age={}ms missing=[{}]",
    ok ? "PASS" : "FAIL",
    b(io::ESC_BIT_YAW), gs.yaw_temp,
    b(io::ESC_BIT_PITCH), gs.pitch_temp,
    b(io::ESC_BIT_TRIG),
    b(io::ESC_BIT_FRIC_L), gs.fric1_temp, gs.fric1_rpm,
    b(io::ESC_BIT_FRIC_R), gs.fric2_temp, gs.fric2_rpm,
    b(io::ESC_BIT_CH1), b(io::ESC_BIT_CH2), b(io::ESC_BIT_CH3), b(io::ESC_BIT_CH4),
    gs.esc_online_mask, fric_ready ? 1 : 0, fric_fault ? 1 : 0, jam_lock ? 1 : 0, rc_ok ? 1 : 0,
    gs.shoot_telem_rx_count, gs.shoot_telem_age_ms,
    format_missing_fire_escs(gs.esc_online_mask));
  if (ok) {
    tools::logger()->info("{}", line);
  } else {
    tools::logger()->error("{}", line);
  }
  return ok;
}
}  // namespace

int main(int argc, char * argv[])
{
  std::string config_path = "configs/sentry_main.yaml";
  const bool no_display = (std::getenv("DISPLAY") == nullptr || std::string(std::getenv("DISPLAY")).empty());
  bool headless = no_display;
  bool no_control = false;
  bool allow_fire = false;
  bool check_esc_only = false;
  std::string plot_host = "127.0.0.1";
  uint16_t plot_port = 9870;
  double init_pitch = 999.0;
  std::string save_snap;
  std::string save_video;
  std::string log_jsonl;
  int burst_ms = 0;
  double spinup_s = 5.0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: auto_aim_debug_mpc [config.yaml] [--headless] [--no-control] [--allow-fire] [--check-esc-only] [--log-jsonl=/tmp/r2s.jsonl] [--spinup-s=5.0] [--burst-ms=700] [--init-pitch=-0.28] [--save-snap=/tmp/snap.jpg] [--save-video=/tmp/out.avi]\n";
      return 0;
    } else if (arg == "--headless" || arg == "--headless=true") {
      headless = true;
    } else if (arg == "--no-control" || arg == "--no-control=true") {
      no_control = true;
    } else if (arg == "--allow-fire" || arg == "--allow-fire=true") {
      allow_fire = true;
    } else if (arg == "--check-esc-only" || arg == "--check-esc-only=true") {
      check_esc_only = true;
    } else if (arg.rfind("--log-jsonl=", 0) == 0) {
      log_jsonl = arg.substr(12);
    } else if (arg.rfind("--plot-host=", 0) == 0) {
      plot_host = arg.substr(12);
    } else if (arg.rfind("--plot-port=", 0) == 0) {
      plot_port = static_cast<uint16_t>(std::stoi(arg.substr(12)));
    } else if (arg.rfind("--init-pitch=", 0) == 0) {
      init_pitch = std::stod(arg.substr(13));
    } else if (arg.rfind("--save-snap=", 0) == 0) {
      save_snap = arg.substr(12);
    } else if (arg.rfind("--save-video=", 0) == 0) {
      save_video = arg.substr(13);
    } else if (arg.rfind("--burst-ms=", 0) == 0) {
      burst_ms = std::stoi(arg.substr(11));
    } else if (arg.rfind("--spinup-s=", 0) == 0) {
      spinup_s = std::stod(arg.substr(11));
    } else if (!arg.empty() && arg[0] != '-') {
      config_path = arg;
    }
  }

  tools::logger()->info(
    "[auto_aim_debug_mpc] config={} headless={} no_control={} allow_fire={} check_esc_only={} log_jsonl={} spinup_s={:.1f} burst_ms={} init_pitch={:.2f} plot={}:{}",
    config_path, headless, no_control, allow_fire, check_esc_only, log_jsonl, spinup_s, burst_ms,
    init_pitch, plot_host, plot_port);

  tools::Exiter exiter;
  tools::Plotter plotter(plot_host, plot_port);

  io::Gimbal gimbal(config_path);

  // 每次开火前必须强制执行电调在线自检（YAW/PITCH/TRIG/FRIC_L/FRIC_R 全部在线且无故障）
  if (check_esc_only) {
    const bool esc_ok = run_esc_precheck(gimbal, 2.5);
    return esc_ok ? 0 : 2;
  }
  if (allow_fire && !no_control) {
    const bool esc_ok = run_esc_precheck(gimbal, 2.5);
    if (!esc_ok) {
      tools::logger()->error(
        "[ESC_CHECK] Pre-fire ESC check FAILED! Refusing to spin friction wheels or fire. Exiting with code 2.");
      gimbal.send(false, false, 0, 0, 0, 0, 0, 0, false);
      return 2;
    }
  } else {
    (void)run_esc_precheck(gimbal, 1.0);
  }

  io::Camera camera(config_path);

  auto_aim::YOLO yolo(config_path, !headless);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  const auto cfg_yaml = tools::load(config_path);
  const double yaw_offset_rad =
    (cfg_yaml["yaw_offset"] ? cfg_yaml["yaw_offset"].as<double>() : 0.0) / 57.3;
  const double pitch_offset_rad =
    (cfg_yaml["pitch_offset"] ? cfg_yaml["pitch_offset"].as<double>() : 0.0) / 57.3;
  const double cam_muzzle_z =
    cfg_yaml["camera_muzzle_vertical_offset_m"]
      ? cfg_yaml["camera_muzzle_vertical_offset_m"].as<double>()
      : 0.0;
  const double low_delay_s =
    cfg_yaml["low_speed_delay_time"] ? cfg_yaml["low_speed_delay_time"].as<double>() : 0.028;
  const double high_delay_s =
    cfg_yaml["high_speed_delay_time"] ? cfg_yaml["high_speed_delay_time"].as<double>() : 0.028;
  const double decision_speed_cfg =
    cfg_yaml["decision_speed"] ? cfg_yaml["decision_speed"].as<double>() : 7.0;
  constexpr double TRIGGER_DELAY_S = 0.045; // 开火门限前瞻补偿（round28 实测 0.060s 略偏早，收回到 0.045s 对齐正心）
  constexpr double ANTI_SPIN_LEAD_S = 0.158; // 超高速反陀螺前瞻（扣除枪管长度缩短的飞行时间，配合 +8°±8° 窗口使前沿锁存精准落在 0° 正心）

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);

  std::atomic<double> latest_fps{0.0};
  std::atomic<double> latest_detect_ms{0.0};
  std::atomic<int> latest_armor_count{0};
  std::atomic<int> latest_lost_frames{0};
  std::atomic<bool> latest_blind_locked{false};
  std::atomic<bool> latest_send_fric{false};
  std::atomic<bool> latest_send_fire{false};
  std::atomic<double> latest_dyn_err_deg{0.0};
  std::atomic<double> latest_w{0.0};
  std::atomic<uint64_t> latest_frame_id{0};
  std::mutex obs_mutex;
  ObsSnapshot latest_obs{};
  std::mutex hit_vis_mutex;
  bool latest_has_hit_xyza = false;
  Eigen::Vector4d latest_hit_xyza = Eigen::Vector4d::Zero();

  std::ofstream jsonl_out;
  if (!log_jsonl.empty()) {
    jsonl_out.open(log_jsonl, std::ios::out | std::ios::trunc);
    if (jsonl_out.is_open()) {
      tools::logger()->info("[Real2Sim] Logging 100Hz full telemetry to {}", log_jsonl);
    } else {
      tools::logger()->warn("[Real2Sim] Failed to open jsonl output: {}", log_jsonl);
    }
  }

  std::atomic<bool> quit = false;
  auto plan_thread = std::thread([&]() {
    auto t0 = std::chrono::steady_clock::now();
    auto last_esc_warn_t = t0 - 10s;
    uint64_t log_line_count = 0;
    uint16_t last_bullet_count = 0;
    bool has_init_yaw = false;
    float hold_yaw = 0.0f;
    bool lock_timer_started = false;
    std::chrono::steady_clock::time_point lock_start_t;
    bool burst_done = false;
    bool logged_spinup = false;
    bool logged_firing = false;
    int as_latch_rem_ms = 0;
    auto as_cooldown_until = t0 - 10s;

    while (!quit) {
      auto target = target_queue.front();
      auto gs = gimbal.state();
      auto plan = planner.plan(target, gs.bullet_speed);

      if (!has_init_yaw && std::isfinite(gs.yaw) && (gs.yaw != 0.0f || gs.pitch != 0.0f)) {
        hold_yaw = gs.yaw;
        has_init_yaw = true;
      }
      bool send_control = (!no_control) && plan.control;
      float cmd_yaw = plan.yaw;
      float cmd_pitch = plan.pitch;
      if (!no_control && !plan.control && init_pitch < 100.0 && has_init_yaw) {
        send_control = true;
        cmd_yaw = hold_yaw;
        cmd_pitch = static_cast<float>(init_pitch);
      }
      bool send_fric = false;
      bool send_fire = false;

      // 真实命中时刻开火门限：
      // 1) 开火判据：预测“此刻下发开火后，弹丸于 t_exit = now + TRIGGER_DELAY_S 出膛并飞行 fly_s 命中”时
      //    的装甲板位置，与云台在 t_exit 时刻的预计指向 (gs + gs_vel * TRIGGER_DELAY_S) 对比！
      // 2) 青色框可视化：绘制“此刻出膛弹丸飞行 fly_s 后的命中靶位 (now + fly_s)”，
      //    与当前相机帧中心（枪口当前指向 gs）严格同刻对应。
      double hit_yaw_err = 99.0;
      double hit_pitch_err = 99.0;
      double hit_face_err = 99.0;
      bool aim_on_ok = false;
      bool has_best_hit = false;
      Eigen::Vector4d best_hit_xyza = Eigen::Vector4d::Zero();
      if (plan.control && target.has_value()) {
        const double v_bullet = (gs.bullet_speed >= 10.0 && gs.bullet_speed <= 25.0) ? gs.bullet_speed : 16.0;
        const auto now_tp = std::chrono::steady_clock::now();
        const bool is_anti_spin = plan.in_anti_spin;
        const double lead_trig_s = is_anti_spin ? ANTI_SPIN_LEAD_S : TRIGGER_DELAY_S;
        auto_aim::Target hit_t = *target;
        hit_t.predict(now_tp + std::chrono::microseconds(static_cast<int>(lead_trig_s * 1e6)));
        const auto st0 = hit_t.ekf_x();
        const double r_max0 = std::clamp(std::max(st0[8], st0[8] + st0[9]), 0.14, 0.38);
        const double dist0 = std::max(0.3, std::hypot(st0[0], st0[2]) - r_max0);
        const double fly_s = std::clamp(dist0 / v_bullet, 0.02, 0.50);
        hit_t.predict(fly_s);

        const double exit_yaw = tools::limit_rad(
          gs.yaw + std::clamp(static_cast<double>(gs.yaw_vel), -6.0, 6.0) * TRIGGER_DELAY_S);
        const double exit_pitch =
          gs.pitch + std::clamp(static_cast<double>(gs.pitch_vel), -6.0, 6.0) * TRIGGER_DELAY_S;

        const auto st_hit = hit_t.ekf_x();
        const double center_yaw_hit = std::atan2(st_hit[2], st_hit[0]);
        for (const auto & xyza : hit_t.armor_xyza_list()) {
          const double face_err = std::abs(tools::limit_rad(xyza[3] - center_yaw_hit));
          if (face_err > 68.0 / 57.3) continue;  // 覆盖进场早切板阶段（imp≈-55°），确保纯进场早开火不漏判
          const double d = std::hypot(xyza[0], xyza[1]);
          const auto traj = tools::Trajectory(v_bullet, d, xyza[2] + cam_muzzle_z);
          if (traj.unsolvable) continue;
          const double req_yaw = tools::limit_rad(std::atan2(xyza[1], xyza[0]) + yaw_offset_rad);
          const double req_pitch = -traj.pitch - pitch_offset_rad;
          const double ye = std::abs(tools::limit_rad(req_yaw - exit_yaw));
          const double pe = std::abs(req_pitch - exit_pitch);
          if (ye < hit_yaw_err) {
            hit_yaw_err = ye;
            hit_pitch_err = pe;
            hit_face_err = face_err;
            has_best_hit = true;
          }
        }

        // 可视化青色框：now + fly_s 时刻离膛命中靶位（与当前画面中心严格同刻）
        auto_aim::Target vis_t = *target;
        vis_t.predict(now_tp);
        vis_t.predict(fly_s);
        const auto st_vis = vis_t.ekf_x();
        const double center_yaw_vis = std::atan2(st_vis[2], st_vis[0]);
        double vis_best_ye = 99.0;
        bool has_vis_hit = false;
        for (const auto & xyza : vis_t.armor_xyza_list()) {
          const double face_err = std::abs(tools::limit_rad(xyza[3] - center_yaw_vis));
          if (face_err > 68.0 / 57.3) continue;
          const double req_yaw = tools::limit_rad(std::atan2(xyza[1], xyza[0]) + yaw_offset_rad);
          const double ye = std::abs(tools::limit_rad(req_yaw - gs.yaw));
          if (ye < vis_best_ye) {
            vis_best_ye = ye;
            best_hit_xyza = xyza;
            has_vis_hit = true;
          }
        }
        has_best_hit = has_best_hit && has_vis_hit;
        const double plan_delay_s =
          (std::abs(target->ekf_x()[7]) > decision_speed_cfg) ? high_delay_s : low_delay_s;
        const double gy_plan = tools::limit_rad(
          gs.yaw + std::clamp(static_cast<double>(gs.yaw_vel), -6.0, 6.0) * plan_delay_s);
        const double gp_plan =
          gs.pitch + std::clamp(static_cast<double>(gs.pitch_vel), -6.0, 6.0) * plan_delay_s;
        const double center_yaw_err = is_anti_spin
                                        ? std::abs(tools::limit_rad(plan.target_yaw - gy_plan))
                                        : std::abs(tools::limit_rad(plan.target_yaw - gs.yaw));
        const double center_pitch_err = is_anti_spin
                                          ? std::abs(plan.target_pitch - gp_plan)
                                          : std::abs(plan.target_pitch - gs.pitch);
        if (is_anti_spin) {
          // 超高速小陀螺打中心模式 (6.2/5.4 rad/s 迟滞)：Yaw 稳锁旋转中心 + Pitch 同步高低错层
          // + 158ms 前瞻 + [0°, +16°] 触发窗（前沿 0° 锁存对正靶心）+ 40ms 单发脉冲 / 165ms 清膛冷却
          hit_yaw_err = center_yaw_err;
          hit_pitch_err = center_pitch_err;
          const double dir_a = (st_hit[7] >= 0.0) ? 1.0 : -1.0;
          double min_front_rel = 99.0;
          for (const auto & xyza : hit_t.armor_xyza_list()) {
            const double s_rel = tools::limit_rad(xyza[3] - center_yaw_hit) * dir_a;
            const double ar = std::abs(s_rel - 8.0 / 57.3);
            if (ar < min_front_rel) min_front_rel = ar;
          }
          const bool raw_as_ok = (!latest_blind_locked.load()) &&
                                 (min_front_rel < 8.0 / 57.3) &&
                                 (center_yaw_err < 1.3 / 57.3) &&
                                 (center_pitch_err < 1.2 / 57.3);
          if (as_latch_rem_ms > 0) {
            aim_on_ok = !latest_blind_locked.load();
            as_latch_rem_ms -= 10;
            if (as_latch_rem_ms <= 0) {
              as_cooldown_until = now_tp + 165ms;
            }
          } else if (now_tp < as_cooldown_until) {
            aim_on_ok = false;
          } else if (raw_as_ok) {
            aim_on_ok = true;
            as_latch_rem_ms = 30;  // 含本拍共 4 拍 = 40ms 单发脉冲，杜绝第 2 发尾弹打轮
          } else {
            aim_on_ok = false;
          }
        } else {
          as_latch_rem_ms = 0;
          // 静止与中高速追板模式：双轴 Preview-MPC + Hybrid AccFF 跟板 + 避全向轮开火窗口
          bool pre_switch_ok = true;
          const double w_now = st_hit[7];
          if (std::abs(w_now) > 1.2) {
            const double dir = (w_now > 0.0) ? 1.0 : -1.0;
            const double plan_center_yaw = std::atan2(st_hit[2], st_hit[0]);
            // 纯进场+正心开火窗（不给离场靶落点，配合 planner 按真实命中角 +20°/26° 早切板）：
            // 1) 首弹延迟 160ms：命中角过 -54° 稳锁即开火，使首弹精准落在 -28°~-15° 纯进场迎面板；
            // 2) 清膛尾弹 165ms：解锁高速尾弹上限至 55°、imp_max 下探至 -30°，消除 4.3~5.6 rad/s 尾弹打轮与回摆误射。
            const double leave_imp_deg = 26.0;
            const double chute_first_deg = std::abs(w_now) * 0.160 * 57.3;
            const double chute_tail_deg = std::clamp(std::abs(w_now) * 0.165 * 57.3, 14.0, 55.0);
            const double imp_min_deg = std::clamp(-28.0 - chute_first_deg, -58.0, -28.0);
            const double imp_max_deg = std::min(
              std::clamp(6.0 - chute_tail_deg, -30.0, 4.0),
              leave_imp_deg - chute_tail_deg);
            const double impact_signed =
              tools::limit_rad(planner.debug_xyza[3] - plan_center_yaw) * dir;
            pre_switch_ok = (impact_signed > imp_min_deg / 57.3) &&
                            (impact_signed < imp_max_deg / 57.3);
          }
          const bool slew_settled =
            (std::abs(static_cast<double>(gs.yaw_vel) - plan.yaw_vel) < 20.0 / 57.3) &&
            (center_yaw_err < 1.05 / 57.3);
          const bool mpc_ok = (plan.mpc_ref_err < 1.1 / 57.3);
          const bool raw_aim_ok = (!latest_blind_locked.load()) && has_best_hit && pre_switch_ok &&
                                  slew_settled && mpc_ok && (hit_yaw_err < 2.0 / 57.3) &&
                                  (hit_pitch_err < 2.0 / 57.3);
          // 20ms (2 tick) 稳态消抖：滤除换板瞬间 0~10ms 瞬态毛刺点射
          static int aim_ok_streak = 0;
          aim_ok_streak = raw_aim_ok ? std::min(aim_ok_streak + 1, 10) : 0;
          aim_on_ok = (aim_ok_streak >= 2);
        }
      } else {
        as_latch_rem_ms = 0;
      }
      {
        std::lock_guard<std::mutex> lk(hit_vis_mutex);
        latest_has_hit_xyza = has_best_hit;
        latest_hit_xyza = best_hit_xyza;
      }
      const double cur_yaw_err = hit_yaw_err;
      const bool esc_fire_ok = is_fire_esc_healthy(gs);

      if (!no_control && allow_fire) {
        if (!esc_fire_ok) {
          send_fric = false;
          send_fire = false;
          const auto now_warn = std::chrono::steady_clock::now();
          if (tools::delta_time(now_warn, last_esc_warn_t) >= 0.5) {
            last_esc_warn_t = now_warn;
            tools::logger()->error(
              "[ESC_WATCHDOG] Critical ESC offline/fault during run! Fire & fric CUT! mask=0x{:03X} flags=0x{:02X} age={}ms missing=[{}]",
              gs.esc_online_mask, gs.shoot_flags, gs.shoot_telem_age_ms,
              format_missing_fire_escs(gs.esc_online_mask));
          }
        } else if (burst_ms > 0) {
          if (!burst_done) {
            if (!lock_timer_started && plan.control) {
              lock_timer_started = true;
              lock_start_t = std::chrono::steady_clock::now();
              tools::logger()->info("[CAL_SHOT] Locked on target (hit_yaw_err={:.2f} deg). Settling 0.8s...", cur_yaw_err * 57.3);
            }
            if (lock_timer_started) {
              double lt = tools::delta_time(std::chrono::steady_clock::now(), lock_start_t);
              const double spinup_start = 0.8;
              const double fire_start = spinup_start + spinup_s;
              const double fire_end = fire_start + burst_ms * 0.001;
              const double fric_end = fire_end + 0.4;
              if (lt >= spinup_start && lt < fric_end) {
                send_fric = true;
                if (!logged_spinup) { logged_spinup = true; tools::logger()->info("[CAL_SHOT] Friction wheels ON (warming up {:.1f}s)...", spinup_s); }
              }
              if (plan.control && lt >= fire_start && lt < fire_end && aim_on_ok) {
                send_fire = true;
                if (!logged_firing) { logged_firing = true; tools::logger()->info("[CAL_SHOT] Firing burst ({} ms)! imu_y={:.4f} plan_y={:.4f} imu_p={:.4f}({:.2f}deg) hit_err={:.2f}deg face={:.1f}deg", burst_ms, gs.yaw, plan.yaw, gs.pitch, gs.pitch*57.3, hit_yaw_err*57.3, hit_face_err*57.3); }
              }
              if (lt >= fric_end) {
                burst_done = true;
                tools::logger()->info("[CAL_SHOT] Calibration burst finished ({} ms). Fire & fric OFF.", burst_ms);
              }
            }
          }
        } else {
          // 持续自动开火模式（--allow-fire 且未指定 --burst-ms）：
          // 已通过启动9路电调自检与100Hz看门狗；自动起转摩擦轮，等待 STM32 反馈 fric_ready=1 后才放行拨弹
          const bool fric_ready_now = (gs.shoot_flags & 0x01U) != 0U;
          send_fric = true;
          if (!logged_spinup && send_control) {
            logged_spinup = true;
            tools::logger()->info("[AUTO_FIRE] Friction wheels ON, waiting for STM32 fric_ready...");
          }
          if (fric_ready_now && !logged_firing) {
            logged_firing = true;
            tools::logger()->info(
              "[AUTO_FIRE] Friction wheels READY (L={} R={} rpm). Auto-fire ARMED!",
              gs.fric1_rpm, gs.fric2_rpm);
          }
          send_fire = plan.control && fric_ready_now && aim_on_ok;
        }
      }

      latest_send_fric = send_fric;
      latest_send_fire = send_fire;
      latest_dyn_err_deg = plan.control ? (cur_yaw_err * 57.3) : 99.0;
      latest_w = target.has_value() ? target->ekf_x()[7] : 0.0;

      if (!no_control) {
        // 下位机已升级为误差阻尼 -KD*(motor_gyro - vel_ff) + 惯量加速度前馈 YAW_ACC_FF_GAIN*yaw_acc，
        // 上位机直接发送 1:1 真实 plan.yaw_vel 与 plan.yaw_acc / plan.pitch_acc，不再人为乘 1.40x。
        const float ff_yaw_vel = std::clamp(static_cast<float>(plan.yaw_vel), -10.0F, 10.0F);
        gimbal.send(
          send_control, send_fire, cmd_yaw, ff_yaw_vel, plan.yaw_acc,
          cmd_pitch, plan.pitch_vel, plan.pitch_acc, send_fric);
      }

      auto fired = gs.bullet_count > last_bullet_count;
      last_bullet_count = gs.bullet_count;

      const auto now_log = std::chrono::steady_clock::now();
      const double t_rel = tools::delta_time(now_log, t0);
      const double yaw_err_rad = plan.control ? tools::limit_rad(plan.target_yaw - gs.yaw) : 0.0;
      const double pitch_err_rad = plan.control ? (plan.target_pitch - gs.pitch) : 0.0;
      const bool fric_ready_flag = (gs.shoot_flags & 0x01U) != 0U;

      ObsSnapshot obs{};
      {
        std::lock_guard<std::mutex> lk(obs_mutex);
        obs = latest_obs;
      }
      const double obs_age_ms =
        obs.valid ? (tools::delta_time(now_log, obs.stamp) * 1000.0) : 9999.0;

      // 紧凑 UDP JSON（<1100 字节，避免以太网 1500 MTU 分片），保持 PlotJuggler 全兼容
      nlohmann::json data;
      data["t"] = r4(t_rel);

      data["gimbal_yaw"] = r4(gs.yaw);
      data["gimbal_yaw_vel"] = r4(gs.yaw_vel);
      data["gimbal_pitch"] = r4(gs.pitch);
      data["gimbal_pitch_vel"] = r4(gs.pitch_vel);

      data["target_yaw"] = r4(plan.control ? plan.target_yaw : gs.yaw);
      data["target_pitch"] = r4(plan.control ? plan.target_pitch : gs.pitch);

      data["plan_yaw"] = r4(plan.control ? plan.yaw : gs.yaw);
      data["plan_yaw_vel"] = r4(plan.control ? plan.yaw_vel : 0.0);
      data["plan_yaw_acc"] = r4(plan.control ? plan.yaw_acc : 0.0);

      data["plan_pitch"] = r4(plan.control ? plan.pitch : gs.pitch);
      data["plan_pitch_vel"] = r4(plan.control ? plan.pitch_vel : 0.0);
      data["plan_pitch_acc"] = r4(plan.control ? plan.pitch_acc : 0.0);

      data["yaw_err"] = r4(yaw_err_rad);
      data["pitch_err"] = r4(pitch_err_rad);

      data["control"] = plan.control ? 1 : 0;
      data["fire"] = (allow_fire ? send_fire : (plan.control && aim_on_ok)) ? 1 : 0;
      data["fired"] = fired ? 1 : 0;
      data["send_fric"] = send_fric ? 1 : 0;
      data["send_fire"] = send_fire ? 1 : 0;

      if (target.has_value()) {
        const auto x_ekf = target->ekf_x();
        data["target_z"] = r4(x_ekf[4]);
        data["target_vz"] = r4(x_ekf[5]);
        data["w"] = r4(x_ekf[7]);
        data["ekf_r"] = r4(x_ekf[8]);
        data["ekf_l"] = r4(x_ekf[9]);
        data["ekf_h"] = r4(x_ekf[10]);
      } else {
        data["target_z"] = 0.0;
        data["target_vz"] = 0.0;
        data["w"] = 0.0;
        data["ekf_r"] = 0.0;
        data["ekf_l"] = 0.0;
        data["ekf_h"] = 0.0;
      }

      data["fps"] = r4(latest_fps.load());
      data["detect_ms"] = r4(latest_detect_ms.load());
      data["armor_count"] = latest_armor_count.load();
      data["blind_locked"] = latest_blind_locked.load() ? 1 : 0;
      data["esc_mask"] = gs.esc_online_mask;
      data["esc_ok"] = esc_fire_ok ? 1 : 0;
      data["fric_ready"] = fric_ready_flag ? 1 : 0;
      data["fric1_rpm"] = gs.fric1_rpm;
      data["fric2_rpm"] = gs.fric2_rpm;
      data["trig_rpm"] = gs.trig_rpm;
      data["yaw_cur"] = gs.yaw_current;
      data["pitch_cur"] = gs.pitch_current;

      plotter.plot(data);

      // 完整 Real2Sim 100Hz JSONL 落盘（零丢包：11维EKF + 原始PnP双板观测 + 关节角 + 电机电流/转速/温度 + 指令）
      if (jsonl_out.is_open()) {
        nlohmann::json r2s = data;
        r2s["frame_id"] = latest_frame_id.load();
        r2s["tracker_state"] = obs.tracker_state_id;
        r2s["aim_on_ok"] = aim_on_ok ? 1 : 0;
        r2s["cmd_yaw"] = r4(cmd_yaw);
        r2s["cmd_pitch"] = r4(cmd_pitch);
        r2s["hit_yaw_err"] = r4(hit_yaw_err < 90.0 ? hit_yaw_err : 0.0);
        r2s["hit_pitch_err"] = r4(hit_pitch_err < 90.0 ? hit_pitch_err : 0.0);
        r2s["hit_face_err"] = r4(hit_face_err < 90.0 ? hit_face_err : 0.0);

        r2s["joint_yaw"] = r4(gs.joint_yaw);
        r2s["joint_pitch"] = r4(gs.joint_pitch);
        r2s["joint_yaw_set"] = r4(gs.joint_yaw_set);
        r2s["joint_pitch_set"] = r4(gs.joint_pitch_set);
        r2s["fric1_cur"] = gs.fric1_current;
        r2s["fric2_cur"] = gs.fric2_current;
        r2s["trig_cur"] = gs.trig_current;
        r2s["fric1_temp"] = gs.fric1_temp;
        r2s["fric2_temp"] = gs.fric2_temp;
        r2s["yaw_temp"] = gs.yaw_temp;
        r2s["pitch_temp"] = gs.pitch_temp;
        r2s["shoot_mode"] = gs.shoot_mode;
        r2s["shoot_flags"] = gs.shoot_flags;

        r2s["aim_x"] = r4(planner.debug_xyza[0]);
        r2s["aim_y"] = r4(planner.debug_xyza[1]);
        r2s["aim_z"] = r4(planner.debug_xyza[2]);
        r2s["aim_a"] = r4(planner.debug_xyza[3]);

        if (target.has_value()) {
          const auto x_ekf = target->ekf_x();
          r2s["ekf_valid"] = 1;
          r2s["ekf_x"] = r4(x_ekf[0]);
          r2s["ekf_vx"] = r4(x_ekf[1]);
          r2s["ekf_y"] = r4(x_ekf[2]);
          r2s["ekf_vy"] = r4(x_ekf[3]);
          r2s["ekf_z"] = r4(x_ekf[4]);
          r2s["ekf_vz"] = r4(x_ekf[5]);
          r2s["ekf_a"] = r4(x_ekf[6]);
          r2s["ekf_w"] = r4(x_ekf[7]);
          r2s["target_id"] = target->last_id;
          r2s["target_jumped"] = target->jumped ? 1 : 0;
        } else {
          r2s["ekf_valid"] = 0;
          r2s["ekf_x"] = 0.0;
          r2s["ekf_vx"] = 0.0;
          r2s["ekf_y"] = 0.0;
          r2s["ekf_vy"] = 0.0;
          r2s["ekf_z"] = 0.0;
          r2s["ekf_vz"] = 0.0;
          r2s["ekf_a"] = 0.0;
          r2s["ekf_w"] = 0.0;
          r2s["target_id"] = -1;
          r2s["target_jumped"] = 0;
        }

        r2s["obs_frame_id"] = obs.frame_id;
        r2s["obs_valid"] = obs.valid ? 1 : 0;
        r2s["obs_age_ms"] = r4(obs_age_ms);
        r2s["obs_n_solved"] = obs.n_solved;
        r2s["obs_x"] = r4(obs.x);
        r2s["obs_y"] = r4(obs.y);
        r2s["obs_z"] = r4(obs.z);
        r2s["obs_d"] = r4(obs.d);
        r2s["obs_yaw"] = r4(obs.yaw);
        r2s["obs_yaw_raw"] = r4(obs.yaw_raw);
        r2s["obs_conf"] = r4(obs.conf);
        r2s["obs_name"] = obs.name;
        r2s["obs_cx"] = r4(obs.cx);
        r2s["obs_cy"] = r4(obs.cy);
        r2s["obs_px_w"] = r4(obs.px_w);
        r2s["obs_px_h"] = r4(obs.px_h);
        r2s["obs2_valid"] = obs.valid2 ? 1 : 0;
        r2s["obs2_x"] = r4(obs.x2);
        r2s["obs2_y"] = r4(obs.y2);
        r2s["obs2_z"] = r4(obs.z2);
        r2s["obs2_yaw"] = r4(obs.yaw2);

        jsonl_out << r2s.dump() << '\n';
        log_line_count++;
        if ((log_line_count % 50U) == 0U) jsonl_out.flush();
      }

      std::this_thread::sleep_for(10ms);
    }
    if (jsonl_out.is_open()) {
      jsonl_out.flush();
      jsonl_out.close();
      tools::logger()->info("[Real2Sim] Closed JSONL log ({} rows): {}", log_line_count, log_jsonl);
    }
  });

  cv::Mat img;
  std::chrono::steady_clock::time_point t;
  auto last_frame_time = std::chrono::steady_clock::now();

  // 异步写视频线程：防止 MJPG 编码阻塞主视觉循环，保持 35+ FPS 满帧率
  tools::ThreadSafeQueue<cv::Mat, true> video_queue(2);
  std::atomic<bool> video_quit{false};
  std::atomic<int> recorded_frames{0};
  std::thread video_thread;
  if (!save_video.empty()) {
    video_thread = std::thread([&]() {
      cv::VideoWriter writer;
      while (!video_quit || !video_queue.empty()) {
        cv::Mat frame;
        if (!video_queue.pop(frame, 20ms)) continue;
        if (frame.empty()) continue;
        if (!writer.isOpened()) {
          writer.open(save_video, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, frame.size());
          if (writer.isOpened()) {
            tools::logger()->info("[auto_aim_debug_mpc] Recording async video to {} ({}x{})",
                                  save_video, frame.cols, frame.rows);
          } else {
            tools::logger()->warn("[auto_aim_debug_mpc] Failed to open video writer: {}", save_video);
            break;
          }
        }
        writer.write(frame);
        recorded_frames++;
      }
      if (writer.isOpened()) {
        writer.release();
        tools::logger()->info("[auto_aim_debug_mpc] Saved {} async video frames to {}",
                              recorded_frames.load(), save_video);
      }
    });
  }

  while (!exiter.exit()) {
    camera.read(img, t);
    auto t_proc0 = std::chrono::steady_clock::now();
    auto q = gimbal.q(t);

    solver.set_R_gimbal2world(q);
    auto armors = yolo.detect(img);
    auto targets = tracker.track(armors, t);
    const uint64_t cur_frame_id = latest_frame_id.fetch_add(1) + 1;

    // 抓取本帧原始 PnP 观测（单/双板）供 Real2Sim 100Hz JSONL 完整记录
    {
      ObsSnapshot snap{};
      snap.frame_id = cur_frame_id;
      snap.stamp = t;
      snap.tracker_state_id = encode_tracker_state(tracker.state());
      for (const auto & a : armors) {
        const double d_a = a.xyz_in_world.norm();
        if (!(d_a > 0.05 && std::isfinite(d_a))) continue;
        snap.n_solved++;
        if (!snap.valid) {
          snap.valid = true;
          snap.x = a.xyz_in_world.x();
          snap.y = a.xyz_in_world.y();
          snap.z = a.xyz_in_world.z();
          snap.d = d_a;
          snap.yaw = a.ypr_in_world[0];
          snap.yaw_raw = a.yaw_raw;
          snap.conf = a.confidence;
          snap.name = static_cast<int>(a.name);
          snap.cx = a.center.x;
          snap.cy = a.center.y;
          snap.px_w = a.box.width;
          snap.px_h = a.box.height;
        } else if (!snap.valid2) {
          snap.valid2 = true;
          snap.x2 = a.xyz_in_world.x();
          snap.y2 = a.xyz_in_world.y();
          snap.z2 = a.xyz_in_world.z();
          snap.yaw2 = a.ypr_in_world[0];
        }
      }
      std::lock_guard<std::mutex> lk(obs_mutex);
      latest_obs = snap;
    }

    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    // 丢板盲扫迟滞保护：允许 1~3 帧弹丸飞过瞬时遮挡不停火；连续 >=4 帧无有效装甲板观测则锁火，
    // 稳态旋转且缺口 <=14 帧时 1 帧即可恢复开火，其余情形等连续 2 帧有效观测后再恢复。
    static int lost_streak = 0;
    static int seen_streak = 0;
    static int last_gap_len = 0;
    const bool valid_obs = (!targets.empty()) && (tracker.state() == "tracking");
    if (valid_obs) {
      if (lost_streak > 0) last_gap_len = lost_streak;
      int need_seen = 2;
      if (
        targets.front().update_count() > 15 && std::abs(targets.front().ekf_x()[7]) > 1.2 &&
        last_gap_len <= 14) {
        need_seen = 1;
      }
      lost_streak = 0;
      seen_streak++;
      if (seen_streak >= need_seen) latest_blind_locked = false;
    } else {
      seen_streak = 0;
      lost_streak++;
      if (lost_streak >= 4) latest_blind_locked = true;
    }
    latest_lost_frames = lost_streak;

    auto t_proc1 = std::chrono::steady_clock::now();
    double dt_frame = tools::delta_time(t_proc1, last_frame_time);
    last_frame_time = t_proc1;
    if (dt_frame > 1e-4) latest_fps = 1.0 / dt_frame;
    latest_detect_ms = tools::delta_time(t_proc1, t_proc0) * 1000.0;
    latest_armor_count = static_cast<int>(armors.size());

    static auto last_snap_t = std::chrono::steady_clock::now() - 10s;
    const bool do_snap = !save_snap.empty() && tools::delta_time(t_proc1, last_snap_t) >= 0.8;
    const bool do_video = !save_video.empty();
    if (!headless || do_snap || do_video) {
      cv::Mat vis = (do_snap || do_video) && headless ? img.clone() : img;
      for (const auto & armor : armors) {
        tools::draw_points(vis, armor.points, {0, 255, 255}, 2);
        tools::draw_text(vis, fmt::format("{} {:.2f} {:.2f}m", auto_aim::ARMOR_NAMES[armor.name], armor.confidence, armor.xyz_in_world.norm()),
                         armor.center, {0, 255, 255}, 0.5, 1);
      }
      if (!targets.empty()) {
        auto target = targets.front();
        std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
        for (const Eigen::Vector4d & xyza : armor_xyza_list) {
          auto image_points =
            solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
          tools::draw_points(vis, image_points, {0, 255, 0}, 2);
        }
        Eigen::Vector4d aim_xyza = planner.debug_xyza;
        auto image_points =
          solver.reproject_armor(aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
        tools::draw_points(vis, image_points, {0, 0, 255}, 2);
        bool draw_hit = false;
        Eigen::Vector4d hit_xyza;
        {
          std::lock_guard<std::mutex> lk(hit_vis_mutex);
          draw_hit = latest_has_hit_xyza;
          hit_xyza = latest_hit_xyza;
        }
        if (draw_hit) {
          auto hit_pts =
            solver.reproject_armor(hit_xyza.head(3), hit_xyza[3], target.armor_type, target.name);
          tools::draw_points(vis, hit_pts, {255, 255, 0}, 2);  // 青色框：真实子弹到达时刻的命中目标板
        }
      }
      auto gs_vis = gimbal.state();
      const bool esc_ok_vis = is_fire_esc_healthy(gs_vis);
      tools::draw_text(vis, fmt::format("F#{} IMU y={:.3f} p={:.3f}({:.1f}deg) armors={} fps={:.1f}",
                       cur_frame_id, gs_vis.yaw, gs_vis.pitch, gs_vis.pitch * 57.3, armors.size(), latest_fps.load()),
                       {10, 25}, {255, 255, 0}, 0.52, 1);
      const bool is_fire = latest_send_fire.load();
      const bool is_fric = latest_send_fric.load();
      tools::draw_text(
        vis,
        fmt::format("w={:+.2f} rad/s | hit_err={:.2f}deg | FRIC:{} | {}",
                    latest_w.load(), latest_dyn_err_deg.load(),
                    is_fric ? "ON" : "OFF", is_fire ? "FIRING" : "HOLD"),
        {10, 50}, is_fire ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0), 0.58, 2);
      tools::draw_text(
        vis,
        fmt::format("ESC:{} (0x{:03X}) | FRIC L/R:{}/{} rpm | TRIG:{} rpm",
                    esc_ok_vis ? "OK" : "FAIL", gs_vis.esc_online_mask,
                    gs_vis.fric1_rpm, gs_vis.fric2_rpm, gs_vis.trig_rpm),
        {10, 74}, esc_ok_vis ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255), 0.50, 1);
      if (do_video) {
        video_queue.push(vis.clone());
      }
      if (do_snap) {
        cv::imwrite(save_snap, vis);
        last_snap_t = t_proc1;
      }
      if (!headless) {
        cv::resize(vis, vis, {}, 0.5, 0.5);
        cv::imshow("reprojection", vis);
        auto key = cv::waitKey(1);
        if (key == 'q') break;
      }
    }
    if (false) {
      if (!targets.empty()) {
        auto target = targets.front();
        std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
        for (const Eigen::Vector4d & xyza : armor_xyza_list) {
          auto image_points =
            solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
          tools::draw_points(img, image_points, {0, 255, 0});
        }
        Eigen::Vector4d aim_xyza = planner.debug_xyza;
        auto image_points =
          solver.reproject_armor(aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
        tools::draw_points(img, image_points, {0, 0, 255});
      }
      cv::resize(img, img, {}, 0.5, 0.5);
      cv::imshow("reprojection", img);
      auto key = cv::waitKey(1);
      if (key == 'q') break;
    }
  }

  video_quit = true;
  if (video_thread.joinable()) video_thread.join();
  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  if (!no_control) {
    gimbal.send(false, false, 0, 0, 0, 0, 0, 0);
  }
  return 0;
}

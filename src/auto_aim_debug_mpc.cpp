#include <fmt/core.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/searcher.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/freshness.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/telemetry_csv.hpp"
#include "tools/thread_safe_queue.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

// 当前哨兵自瞄调试主入口：相机主线程负责“检测/解算/跟踪”，独立规划线程负责
// “预测/MPC/搜索/开火门控/0x5A下发”，两级容量为1的队列始终保留最新状态。
namespace
{
constexpr double STATS_INTERVAL_S = 5.0;
constexpr double DEFAULT_FRAME_TIMEOUT_S = 0.30;
constexpr double DEFAULT_IMU_TIMEOUT_S = 0.30;

// 规划线程消费的帧快照：即使没有目标也携带该帧采集时间，才能区分“确实无目标”和“没有新帧”
struct ControlFrame
{
  std::optional<auto_aim::Target> target;
  std::chrono::steady_clock::time_point capture_time{};
  bool valid = false;
};

enum class DisplayState
{
  no_frame,
  hold,
  search,
  track
};

const char * display_state_text(DisplayState state)
{
  switch (state) {
    case DisplayState::hold:
      return "HOLD";
    case DisplayState::search:
      return "SEARCH";
    case DisplayState::track:
      return "TRACK";
    case DisplayState::no_frame:
    default:
      return "NO FRAME";
  }
}

// 相机线程写原始/保留框和板号，规划线程写控制阶段；显示线程只读快照用于叠加
std::atomic<int> overlay_raw{0};
std::atomic<int> overlay_kept{0};
std::atomic<int> overlay_id{-1};
std::atomic<int> overlay_next{-1};
std::atomic<DisplayState> overlay_state{DisplayState::no_frame};

struct StageStats
{
  double sum_ms = 0.0;
  double max_ms = 0.0;
  int count = 0;
  void add(double ms)
  {
    sum_ms += ms;
    if (ms > max_ms) max_ms = ms;
    ++count;
  }
};

double elapsed_ms(
  std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
{
  return std::chrono::duration<double, std::milli>(to - from).count();
}

double elapsed_s(
  std::chrono::steady_clock::time_point from, std::chrono::steady_clock::time_point to)
{
  return std::chrono::duration<double>(to - from).count();
}

// PlotJuggler离线CSV表头；列顺序必须与各线程填写的行严格一致，单位见文档。
const std::vector<std::string> camera_telemetry_columns()
{
  return {
    "t_s",         "frame_t_s",        "age_ms",          "camera_read_ms",
    "gimbal_q_ms", "detect_ms",        "track_ms",        "draw_ms",
    "display_ms",  "ui_ms",            "loop_ms",         "raw_detections",
    "kept_detections", "target_count", "target_last_id",   "tracker_state",
    "displayed"};
}

const std::vector<std::string> control_telemetry_columns()
{
  return {
    "t_s",             "frame_t_s",      "frame_age_ms",    "imu_age_ms",
    "inputs_fresh",    "gimbal_valid",   "gimbal_yaw",      "gimbal_yaw_vel",
    "gimbal_pitch",    "gimbal_pitch_vel", "bullet_speed",  "state",
    "plan_ms",         "loop_ms",        "planner_control", "target_present",
    "plan_yaw",        "plan_yaw_vel",   "plan_yaw_acc",    "plan_pitch",
    "plan_pitch_vel",  "plan_pitch_acc", "target_yaw",      "target_pitch",
    "yaw_error",       "pitch_error",    "fire_candidate",  "physically_aligned",
    "fire_wait_active", "fire",          "fric_on",         "fired",
    "target_name",     "target_type",    "target_last_id",  "target_jumped",
    "target_x",        "target_vx",      "target_y",        "target_vy",
    "target_z",        "target_vz",      "target_a",        "target_w",
    "target_r",        "target_l",       "target_h"};
}

// CSV用稳定数值码，避免中文字符串或状态拼写变化影响PlotJuggler解析。
int tracker_state_code(const std::string & state)
{
  if (state == "detecting") return 1;
  if (state == "tracking") return 2;
  if (state == "temp_lost") return 3;
  if (state == "switching") return 4;
  return 0;  // lost
}

int display_state_code(DisplayState state)
{
  switch (state) {
    case DisplayState::hold: return 1;
    case DisplayState::search: return 2;
    case DisplayState::track: return 3;
    case DisplayState::no_frame:
    default: return 0;
  }
}
}  // namespace

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/sentry.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  tools::Exiter exiter;
  tools::Plotter plotter;

  cv::CommandLineParser cli(argc, argv, keys);
  auto config_path = cli.get<std::string>(0);
  if (cli.has("help") || config_path.empty()) {
    cli.printMessage();
    return 0;
  }

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  auto config = tools::load(config_path);
  // 调试画面可选关闭/限频：默认保留窗口但降到30Hz，避免GUI刷新拖慢相机主循环
  const bool debug_display = config["debug_display"] ? config["debug_display"].as<bool>() : true;
  const double display_hz =
    (config["display_hz"] && config["display_hz"].as<double>() >= 1.0)
      ? config["display_hz"].as<double>()
      : 30.0;
  auto read_timeout = [&config](const std::string & key, double fallback) {
    if (!config[key]) return fallback;
    return tools::valid_timeout_or(config[key].as<double>(), fallback);
  };
  const double frame_timeout_s = read_timeout("frame_timeout_s", DEFAULT_FRAME_TIMEOUT_S);
  const double imu_timeout_s = read_timeout("imu_timeout_s", DEFAULT_IMU_TIMEOUT_S);

  // 离线分析日志默认开启；只旁路记录，不参与规划、云台发送或开火门控。
  const bool telemetry_enabled =
    config["telemetry_log"] ? config["telemetry_log"].as<bool>() : true;
  const std::string telemetry_base_dir =
    config["telemetry_log_dir"] ? config["telemetry_log_dir"].as<std::string>() :
                                    std::string("logs/telemetry");
  // 相机与规划线程共用的单调钟起点，两个CSV按t_s对齐；文件时间戳用于人为找运行批次。
  const auto telemetry_epoch = std::chrono::steady_clock::now();
  std::unique_ptr<tools::TelemetryCsv> camera_telemetry;
  std::unique_ptr<tools::TelemetryCsv> control_telemetry;
  if (telemetry_enabled) {
    const auto run_dir = tools::TelemetryCsv::make_run_directory(telemetry_base_dir);
    if (run_dir.empty()) {
      tools::logger()->warn(
        "telemetry log disabled: cannot create directory {}", telemetry_base_dir);
    } else {
      // 列名和记录器的分配失败只能关闭对应日志，不能让原本可运行的控制程序在启动时退出。
      auto create_recorder = [&](const char * name, const char * filename,
                                 auto && make_columns) -> std::unique_ptr<tools::TelemetryCsv> {
        try {
          auto columns = make_columns();
          auto recorder = std::make_unique<tools::TelemetryCsv>(
            run_dir + "/" + filename, std::move(columns));
          if (recorder->opened()) {
            tools::logger()->info("telemetry {} log: {}", name, recorder->path());
            return recorder;
          }
          tools::logger()->warn("cannot open telemetry {} log in {}", name, run_dir);
        } catch (const std::exception & e) {
          try {
            tools::logger()->warn("telemetry {} init failed: {}", name, e.what());
          } catch (...) {
          }
        } catch (...) {
          try {
            tools::logger()->warn("telemetry {} init failed with unknown exception", name);
          } catch (...) {
          }
        }
        return nullptr;
      };
      camera_telemetry =
        create_recorder("camera", "camera.csv", [] { return camera_telemetry_columns(); });
      control_telemetry =
        create_recorder("control", "control.csv", [] { return control_telemetry_columns(); });
    }
  }

  auto_aim::YOLO yolo(config_path, debug_display);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);
  auto_aim::Searcher searcher(config_path);

  const double auto_fire_gimbal_tolerance =
    (config["auto_fire_gimbal_tolerance"]
       ? config["auto_fire_gimbal_tolerance"].as<double>()
       : 0.8) /
    57.3;
  const double auto_fire_hold_time =
    config["auto_fire_hold_time"] ? config["auto_fire_hold_time"].as<double>() : 0.12;

  // 容量1覆盖写入；没有有效帧时为空快照，而不是伪装成“当前帧无目标”
  tools::ThreadSafeQueue<ControlFrame, true> target_queue(1);
  target_queue.push(ControlFrame{});

  std::atomic<bool> quit = false;
  auto plan_thread = std::thread([&]() {
    // 原有Plotter时间轴和5s统计窗口仍从规划线程自身启动时计起，不受日志初始化早晚影响。
    const auto runtime_t0 = std::chrono::steady_clock::now();
    auto last_plan_stats = runtime_t0;
    StageStats plan_stats;
    uint16_t last_bullet_count = 0;
    bool fire_wait_active = false;
    std::chrono::steady_clock::time_point fire_wait_start;
    bool fire_target_valid = false;
    auto_aim::ArmorName fire_target_name = auto_aim::ArmorName::not_armor;
    auto_aim::ArmorType fire_target_type = auto_aim::ArmorType::small;
    bool gate_blocked = false;
    int last_gate_reason = 0;
    std::chrono::steady_clock::time_point last_gate_log{};

    while (!quit) {
      const auto plan_iteration_begin = std::chrono::steady_clock::now();
      // 读的是容量1的最新帧快照；没有新帧时采集时间不变，年龄会继续增长
      auto frame = target_queue.front();
      auto gs = gimbal.state();
      auto now = std::chrono::steady_clock::now();

      const bool has_frame =
        frame.valid && frame.capture_time.time_since_epoch().count() != 0;
      const auto frame_health =
        tools::input_freshness(has_frame, frame.capture_time, now, frame_timeout_s);
      const bool has_imu = gs.valid && gs.stamp.time_since_epoch().count() != 0;
      const auto imu_health =
        tools::input_freshness(has_imu, gs.stamp, now, imu_timeout_s);

      // 无首帧、无新帧、帧过期或无有效/实时IMU时禁止角度与开火控制，避免继续使用旧目标
      if (!frame_health.fresh || !imu_health.fresh) {
        overlay_state.store(DisplayState::no_frame);
        fire_wait_active = false;
        fire_target_valid = false;
        searcher.reset();
        if (!gate_blocked) {
          (void)planner.plan(std::optional<auto_aim::Target>{}, gs.bullet_speed);
        }
        gimbal.send(false, false, 0, 0, 0, 0, 0, 0, false);

        if (control_telemetry && control_telemetry->opened() && !control_telemetry->write_failed()) {
          try {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const auto sample_time = std::chrono::steady_clock::now();
            // 实时线程只写栈上定长数组，所有可能分配/抛异常的动作都在本try与record边界内。
            std::array<double, 47> row{};
            std::size_t pos = 0;
            const auto put = [&](double value) {
              if (pos >= row.size())
                throw std::out_of_range("control telemetry NO FRAME row overflow");
              row[pos++] = value;
            };
            // t_s, frame_t_s, frame_age_ms, imu_age_ms, inputs_fresh, gimbal_valid
            put(elapsed_s(telemetry_epoch, sample_time));
            put(has_frame ? elapsed_s(telemetry_epoch, frame.capture_time) : nan);
            put(frame_health.age_ms);
            put(imu_health.age_ms);
            put(0.0);
            put(gs.valid ? 1.0 : 0.0);
            // gimbal_yaw, gimbal_yaw_vel, gimbal_pitch, gimbal_pitch_vel, bullet_speed
            put(static_cast<double>(gs.yaw));
            put(static_cast<double>(gs.yaw_vel));
            put(static_cast<double>(gs.pitch));
            put(static_cast<double>(gs.pitch_vel));
            put(0.0);  // 本迭代没有调用真实目标规划，不能伪称采用了某个弹速
            // state(NO FRAME), plan_ms, loop_ms, planner_control, target_present
            put(0.0);
            put(0.0);
            put(elapsed_ms(plan_iteration_begin, sample_time));
            put(0.0);
            put(0.0);
            // plan_yaw, plan_yaw_vel, plan_yaw_acc, plan_pitch, plan_pitch_vel, plan_pitch_acc
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            // target_yaw, target_pitch, yaw_error, pitch_error
            put(0.0);
            put(0.0);
            put(nan);
            put(nan);
            // fire_candidate, physically_aligned, fire_wait_active, fire, fric_on, fired
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            put(0.0);
            // target_name, target_type, target_last_id, target_jumped
            put(-1.0);
            put(-1.0);
            put(-1.0);
            put(0.0);
            // target_x..target_h：门控关闭时没有可用于控制的当前目标快照
            for (int i = 0; i < 11; ++i) put(nan);
            if (pos != row.size()) throw std::logic_error("control telemetry NO FRAME column count");
            control_telemetry->record(row.data(), pos);
          } catch (...) {
            control_telemetry->disable();
            try {
              tools::logger()->warn("control telemetry disabled: NO FRAME row construction failed");
            } catch (...) {
            }
          }
        }

        int reason_code = 0;
        const char * reason = "";
        if (!has_frame) {
          reason_code = 1;
          reason = "no processed frame yet";
        } else if (!frame_health.fresh) {
          reason_code = 2;
          reason = "frame too old or timestamp unstable";
        } else if (!has_imu) {
          reason_code = 3;
          reason = "no valid IMU yet";
        } else {
          reason_code = 4;
          reason = "IMU telemetry too old or timestamp unstable";
        }
        if (
          reason_code != last_gate_reason ||
          std::chrono::duration<double>(now - last_gate_log).count() >= 1.0)
        {
          tools::logger()->debug(
            "auto aim gate closed: {} (frame_age={:.1f}ms, imu_age={:.1f}ms)", reason,
            frame_health.age_ms, imu_health.age_ms);
          last_gate_reason = reason_code;
          last_gate_log = now;
        }
        gate_blocked = true;
        std::this_thread::sleep_for(10ms);
        continue;
      }
      if (gate_blocked) {
        tools::logger()->debug(
          "auto aim gate open: frame_age={:.1f}ms imu_age={:.1f}ms", frame_health.age_ms,
          imu_health.age_ms);
        gate_blocked = false;
        last_gate_reason = 0;
      }

      auto target = frame.target;

      bool target_changed = false;
      if (target.has_value()) {
        target_changed =
          !fire_target_valid || target->name != fire_target_name ||
          target->armor_type != fire_target_type;
        fire_target_valid = true;
        fire_target_name = target->name;
        fire_target_type = target->armor_type;
      } else {
        fire_target_valid = false;
      }

      auto_aim::Plan plan{};
      double plan_ms = 0.0;
      double planning_bullet_speed = 0.0;
      if (target.has_value()) {
        planning_bullet_speed = auto_aim::normalize_bullet_speed(static_cast<double>(gs.bullet_speed));
        const auto plan_begin = std::chrono::steady_clock::now();
        plan = planner.plan(target, planning_bullet_speed);
        plan_ms = elapsed_ms(plan_begin, std::chrono::steady_clock::now());
        plan_stats.add(plan_ms);
      }

      const bool planner_control = plan.control;
      if (planner_control) {
        searcher.observe_target(plan, now);
        overlay_state.store(DisplayState::track);
      } else {
        // 帧和IMU均新鲜但暂无有效规划：先保持，超时后执行 fire=false 的整圈+正弦搜索
        plan = searcher.search(now, gs.yaw, gs.pitch);
        overlay_state.store(
          searcher.phase() == auto_aim::SearcherPhase::SEARCH ? DisplayState::search :
                                                               DisplayState::hold);
      }

      const bool fire_candidate = plan.control && plan.fire && target.has_value();
      const double yaw_error =
        std::abs(tools::limit_rad(gs.yaw - plan.target_yaw));
      const double pitch_error = std::abs(gs.pitch - plan.target_pitch);
      const bool physically_aligned =
        fire_candidate && yaw_error <= auto_fire_gimbal_tolerance &&
        pitch_error <= auto_fire_gimbal_tolerance;

      // 规划器对齐不代表云台已经到位，连续收敛一段时间后才真正请求拨弹
      if (target_changed) fire_wait_active = false;
      if (physically_aligned) {
        if (!fire_wait_active) {
          fire_wait_active = true;
          fire_wait_start = now;
        }
        plan.fire =
          tools::delta_time(now, fire_wait_start) >= auto_fire_hold_time;
      } else {
        fire_wait_active = false;
        plan.fire = false;
      }

      gimbal.send(
        plan.control, plan.fire, plan.yaw, plan.yaw_vel, plan.yaw_acc, plan.pitch, plan.pitch_vel,
        plan.pitch_acc, plan.fric_on);

      auto fired = gs.bullet_count > last_bullet_count;
      last_bullet_count = gs.bullet_count;

      if (control_telemetry && control_telemetry->opened() && !control_telemetry->write_failed()) {
        try {
          const double nan = std::numeric_limits<double>::quiet_NaN();
          const auto sample_time = std::chrono::steady_clock::now();
          const Eigen::VectorXd ekf_x = target.has_value() ? target->ekf_x() : Eigen::VectorXd{};
          std::array<double, 47> row{};
          std::size_t pos = 0;
          const auto put = [&](double value) {
            if (pos >= row.size()) throw std::out_of_range("control telemetry row overflow");
            row[pos++] = value;
          };
          // t_s, frame_t_s, frame_age_ms, imu_age_ms, inputs_fresh, gimbal_valid
          put(elapsed_s(telemetry_epoch, sample_time));
          put(elapsed_s(telemetry_epoch, frame.capture_time));
          put(frame_health.age_ms);
          put(imu_health.age_ms);
          put(1.0);
          put(gs.valid ? 1.0 : 0.0);
          // gimbal_yaw, gimbal_yaw_vel, gimbal_pitch, gimbal_pitch_vel, bullet_speed
          put(static_cast<double>(gs.yaw));
          put(static_cast<double>(gs.yaw_vel));
          put(static_cast<double>(gs.pitch));
          put(static_cast<double>(gs.pitch_vel));
          put(planning_bullet_speed);  // 实际传入Planner的规范化值；未调用时保持0
          // state, plan_ms, loop_ms, planner_control, target_present
          put(static_cast<double>(display_state_code(overlay_state.load())));
          put(plan_ms);
          put(elapsed_ms(plan_iteration_begin, sample_time));
          put(planner_control ? 1.0 : 0.0);
          put(target.has_value() ? 1.0 : 0.0);
          // plan_yaw, plan_yaw_vel, plan_yaw_acc, plan_pitch, plan_pitch_vel, plan_pitch_acc
          put(static_cast<double>(plan.yaw));
          put(static_cast<double>(plan.yaw_vel));
          put(static_cast<double>(plan.yaw_acc));
          put(static_cast<double>(plan.pitch));
          put(static_cast<double>(plan.pitch_vel));
          put(static_cast<double>(plan.pitch_acc));
          // target_yaw, target_pitch, yaw_error, pitch_error
          put(static_cast<double>(plan.target_yaw));
          put(static_cast<double>(plan.target_pitch));
          put(yaw_error);
          put(pitch_error);
          // fire_candidate, physically_aligned, fire_wait_active, fire, fric_on, fired
          put(fire_candidate ? 1.0 : 0.0);
          put(physically_aligned ? 1.0 : 0.0);
          put(fire_wait_active ? 1.0 : 0.0);
          put(plan.fire ? 1.0 : 0.0);
          put(plan.fric_on ? 1.0 : 0.0);
          put(fired ? 1.0 : 0.0);
          // target_name, target_type, target_last_id, target_jumped
          if (target.has_value()) {
            put(static_cast<double>(static_cast<int>(target->name)));
            put(static_cast<double>(static_cast<int>(target->armor_type)));
            put(static_cast<double>(target->last_id));
            put(target->jumped ? 1.0 : 0.0);
          } else {
            put(-1.0);
            put(-1.0);
            put(-1.0);
            put(0.0);
          }
          // x, vx, y, vy, z, vz, a, w, r, l, h；无目标时缺失值写nan
          for (int i = 0; i < 11; ++i) put(target.has_value() ? ekf_x[i] : nan);
          if (pos != row.size()) throw std::logic_error("control telemetry column count");
          control_telemetry->record(row.data(), pos);
        } catch (...) {
          control_telemetry->disable();
          try {
            tools::logger()->warn("control telemetry disabled: row construction failed");
          } catch (...) {
          }
        }
      }

      nlohmann::json data;
      data["t"] = tools::delta_time(std::chrono::steady_clock::now(), runtime_t0);

      data["gimbal_yaw"] = gs.yaw;
      data["gimbal_yaw_vel"] = gs.yaw_vel;
      data["gimbal_pitch"] = gs.pitch;
      data["gimbal_pitch_vel"] = gs.pitch_vel;

      data["target_yaw"] = plan.target_yaw;
      data["target_pitch"] = plan.target_pitch;

      data["plan_yaw"] = plan.yaw;
      data["plan_yaw_vel"] = plan.yaw_vel;
      data["plan_yaw_acc"] = plan.yaw_acc;

      data["plan_pitch"] = plan.pitch;
      data["plan_pitch_vel"] = plan.pitch_vel;
      data["plan_pitch_acc"] = plan.pitch_acc;

      data["fire"] = plan.fire ? 1 : 0;
      data["fire_candidate"] = fire_candidate ? 1 : 0;
      data["fric_on"] = plan.fric_on ? 1 : 0;
      data["fire_yaw_error"] = yaw_error;
      data["fire_pitch_error"] = pitch_error;
      data["fired"] = fired ? 1 : 0;

      if (target.has_value()) {
        data["target_z"] = target->ekf_x()[4];   //z
        data["target_vz"] = target->ekf_x()[5];  //vz
      }

      if (target.has_value()) {
        data["w"] = target->ekf_x()[7];
      } else {
        data["w"] = 0.0;
      }

      plotter.plot(data);

      const auto plan_loop_now = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(plan_loop_now - last_plan_stats).count() >= STATS_INTERVAL_S) {
        tools::logger()->debug(
          "planner stats: calls={} avg={:.2f}ms max={:.2f}ms", plan_stats.count,
          plan_stats.count > 0 ? plan_stats.sum_ms / plan_stats.count : 0.0, plan_stats.max_ms);
        plan_stats = StageStats{};
        last_plan_stats = plan_loop_now;
      }

      std::this_thread::sleep_for(10ms);
    }
  });

  if (debug_display) {
    // 可拖动缩放的重投影窗口；处理图仍是0.5倍显示图，不宣称提高算法分辨率
    cv::namedWindow("reprojection", cv::WINDOW_NORMAL);
  }

  cv::Mat img;
  std::chrono::steady_clock::time_point t;

  auto last_camera_stats = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point last_display{};
  StageStats camera_read_stats, gimbal_q_stats, detect_stats, track_stats, age_stats, draw_stats,
    display_stats, ui_stats;

  while (!exiter.exit()) {
    const auto stage_begin = std::chrono::steady_clock::now();
    camera.read(img, t);
    const auto after_read = std::chrono::steady_clock::now();
    const double camera_read_ms = elapsed_ms(stage_begin, after_read);
    camera_read_stats.add(camera_read_ms);
    auto q = gimbal.q(t);
    const double gimbal_q_ms = elapsed_ms(after_read, std::chrono::steady_clock::now());
    gimbal_q_stats.add(gimbal_q_ms);

    solver.set_R_gimbal2world(q);
    const auto before_detect = std::chrono::steady_clock::now();
    auto armors = yolo.detect(img);
    const auto after_detect = std::chrono::steady_clock::now();
    const double detect_ms = elapsed_ms(before_detect, after_detect);
    detect_stats.add(detect_ms);
    const int raw_count = static_cast<int>(armors.size());
    auto targets = tracker.track(armors, t);
    const auto after_track = std::chrono::steady_clock::now();
    const double track_ms = elapsed_ms(after_detect, after_track);
    track_stats.add(track_ms);
    // age从SDK交还图像的相机采集时间算起，包含排队、检测与跟踪处理
    const double age_ms = elapsed_ms(t, after_track);
    age_stats.add(age_ms);
    overlay_raw.store(raw_count);
    overlay_kept.store(static_cast<int>(armors.size()));
    if (targets.empty()) {
      overlay_id.store(-1);
      overlay_next.store(-1);
    }

    ControlFrame frame;
    frame.capture_time = t;
    frame.valid = true;
    if (!targets.empty()) frame.target = targets.front();
    target_queue.push(frame);

    const auto draw_begin = std::chrono::steady_clock::now();
    const bool display_due =
      debug_display &&
      (last_display.time_since_epoch().count() == 0 ||
       std::chrono::duration<double>(draw_begin - last_display).count() >= 1.0 / display_hz);

    if (display_due && !targets.empty()) {
      auto target = targets.front();

      // 当前帧target更新后，仅在实际绘制帧做重投影调试框
      std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
      const int armor_count = static_cast<int>(armor_xyza_list.size());
      int current_id = target.last_id;
      if (current_id < 0 || current_id >= armor_count) current_id = armor_count > 0 ? 0 : -1;
      overlay_id.store(current_id);
      overlay_next.store(
        current_id >= 0 ? (current_id + 1) % armor_count : -1);

      for (const Eigen::Vector4d & xyza : armor_xyza_list) {
        auto image_points =
          solver.reproject_armor(xyza.head(3), xyza[3], target.armor_type, target.name);
        tools::draw_points(img, image_points, {0, 255, 0});
      }

      Eigen::Vector4d aim_xyza = planner.debug_xyza();
      auto image_points =
        solver.reproject_armor(aim_xyza.head(3), aim_xyza[3], target.armor_type, target.name);
      tools::draw_points(img, image_points, {0, 0, 255});
    }
    const double draw_ms = elapsed_ms(draw_begin, std::chrono::steady_clock::now());
    draw_stats.add(draw_ms);
    double display_ms = 0.0;
    double ui_ms = 0.0;

    if (display_due) {
      if (targets.empty()) {
        overlay_id.store(-1);
        overlay_next.store(-1);
      }

      // 叠加状态来自规划线程的门控/搜索阶段，raw/kept/id/next来自本帧检测与目标
      const std::string lines[3] = {
        display_state_text(overlay_state.load()),
        fmt::format("raw={} kept={}", overlay_raw.load(), overlay_kept.load()),
        fmt::format("id={} next={}", overlay_id.load(), overlay_next.load())};
      for (int row = 0; row < 3; ++row) {
        const cv::Point org(12, 32 + 30 * row);
        cv::putText(
          img, lines[row], org, cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(0, 0, 0), 4,
          cv::LINE_AA);
        cv::putText(
          img, lines[row], org, cv::FONT_HERSHEY_SIMPLEX, 0.72, cv::Scalar(255, 255, 255), 2,
          cv::LINE_AA);
      }

      // 窗口按display_hz限频，waitKey也只在这时泵事件，避免每帧同步刷新阻塞采集主循环
      const auto display_begin = std::chrono::steady_clock::now();
      cv::resize(img, img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸，窗口可再缩放
      cv::imshow("reprojection", img);
      auto key = cv::waitKey(1);
      display_ms = elapsed_ms(display_begin, std::chrono::steady_clock::now());
      ui_ms = elapsed_ms(draw_begin, std::chrono::steady_clock::now());
      display_stats.add(display_ms);
      ui_stats.add(ui_ms);
      last_display = std::chrono::steady_clock::now();
      if (key == 'q') break;
    }

    const auto loop_end = std::chrono::steady_clock::now();
    if (camera_telemetry && camera_telemetry->opened() && !camera_telemetry->write_failed()) {
      try {
        std::array<double, 17> row{};
        std::size_t pos = 0;
        const auto put = [&](double value) {
          if (pos >= row.size()) throw std::out_of_range("camera telemetry row overflow");
          row[pos++] = value;
        };
        // t_s, frame_t_s, age_ms, camera_read_ms, gimbal_q_ms, detect_ms, track_ms, draw_ms
        put(elapsed_s(telemetry_epoch, loop_end));
        put(elapsed_s(telemetry_epoch, t));
        put(age_ms);
        put(camera_read_ms);
        put(gimbal_q_ms);
        put(detect_ms);
        put(track_ms);
        put(draw_ms);
        // display_ms, ui_ms, loop_ms, raw_detections, kept_detections, target_count,
        // target_last_id, tracker_state, displayed
        put(display_ms);
        put(ui_ms);
        put(elapsed_ms(stage_begin, loop_end));
        put(static_cast<double>(raw_count));
        put(static_cast<double>(armors.size()));
        put(static_cast<double>(targets.size()));
        put(targets.empty() ? -1.0 : static_cast<double>(targets.front().last_id));
        put(static_cast<double>(tracker_state_code(tracker.state())));
        put(display_due ? 1.0 : 0.0);
        if (pos != row.size()) throw std::logic_error("camera telemetry column count");
        camera_telemetry->record(row.data(), pos);
      } catch (...) {
        camera_telemetry->disable();
        try {
          tools::logger()->warn("camera telemetry disabled: frame row construction failed");
        } catch (...) {
        }
      }
    }

    const double stats_elapsed_s =
      std::chrono::duration<double>(loop_end - last_camera_stats).count();
    if (stats_elapsed_s >= STATS_INTERVAL_S) {
      tools::logger()->debug(
        "camera stats: frames={} camera.read avg={:.2f}/max={:.2f}ms gimbal.q avg={:.2f}/max={:.2f}ms "
        "yolo.detect avg={:.2f}/max={:.2f}ms tracker.track avg={:.2f}/max={:.2f}ms "
        "reproject avg={:.2f}/max={:.2f}ms display avg={:.2f}/max={:.2f}ms",
        camera_read_stats.count,
        camera_read_stats.count ? camera_read_stats.sum_ms / camera_read_stats.count : 0.0,
        camera_read_stats.max_ms,
        gimbal_q_stats.count ? gimbal_q_stats.sum_ms / gimbal_q_stats.count : 0.0,
        gimbal_q_stats.max_ms,
        detect_stats.count ? detect_stats.sum_ms / detect_stats.count : 0.0, detect_stats.max_ms,
        track_stats.count ? track_stats.sum_ms / track_stats.count : 0.0, track_stats.max_ms,
        draw_stats.count ? draw_stats.sum_ms / draw_stats.count : 0.0, draw_stats.max_ms,
        display_stats.count ? display_stats.sum_ms / display_stats.count : 0.0,
        display_stats.max_ms);
      tools::logger()->debug(
        "camera diagnostics: fps={:.1f} age avg={:.2f}/max={:.2f}ms ui avg={:.2f}/max={:.2f}ms",
        camera_read_stats.count / stats_elapsed_s,
        age_stats.count ? age_stats.sum_ms / age_stats.count : 0.0, age_stats.max_ms,
        ui_stats.count ? ui_stats.sum_ms / ui_stats.count : 0.0, ui_stats.max_ms);
      camera_read_stats = StageStats{};
      gimbal_q_stats = StageStats{};
      detect_stats = StageStats{};
      track_stats = StageStats{};
      age_stats = StageStats{};
      draw_stats = StageStats{};
      display_stats = StageStats{};
      ui_stats = StageStats{};
      last_camera_stats = loop_end;
    }
  }

  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  gimbal.send(false, false, 0, 0, 0, 0, 0, 0);

  // 先等后台写线程排空并关闭，再打印已成功flush提交/明确丢弃的数量；析构仍会兜底。
  auto finish_telemetry = [](const char * name, std::unique_ptr<tools::TelemetryCsv> & recorder) {
    if (!recorder) return;
    recorder->finish();
    if (recorder->write_failed()) {
      tools::logger()->warn(
        "{} telemetry write failed: path={} written={} dropped={}", name, recorder->path(),
        recorder->rows_written(), recorder->rows_dropped());
    } else {
      tools::logger()->info(
        "{} telemetry saved: path={} written={} dropped={}", name, recorder->path(),
        recorder->rows_written(), recorder->rows_dropped());
    }
  };
  finish_telemetry("camera", camera_telemetry);
  finish_telemetry("control", control_telemetry);

  return 0;
}

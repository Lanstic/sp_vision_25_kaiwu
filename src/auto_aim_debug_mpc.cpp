#include <fmt/core.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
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
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

const std::string keys =
  "{help h usage ? |                          | 输出命令行参数说明}"
  "{headless       |                          | 无界面模式（不调用cv::imshow，适合Jetson远程运行）}"
  "{no-control     |                          | 仅识别预测与PlotJuggler遥测，不下发云台控制指令}"
  "{allow-fire     |                          | 允许向电控下发开火位（默认强制禁止，安全互锁）}"
  "{plot-host      | 127.0.0.1                | PlotJuggler UDP目标IP（默认本机供ROS2桥转发）}"
  "{plot-port      | 9870                     | PlotJuggler UDP目标端口}"
  "{init-pitch     | 999                      | 若非999，启动无目标时先保持该pitch指令(rad)以便抬头寻靶}"
  "{save-snap      |                          | 每1秒保存一张带重投影调试框的图片路径}"
  "{burst-ms       | 0                        | 受控短点射校准时长(ms)，>0且allow-fire=true时：锁定1s->摩擦轮预转1.5s->点射burst-ms->停火}"
  "{@config-path   | configs/sentry_main.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  std::string config_path = "configs/sentry_main.yaml";
  const bool no_display = (std::getenv("DISPLAY") == nullptr || std::string(std::getenv("DISPLAY")).empty());
  bool headless = no_display;
  bool no_control = false;
  bool allow_fire = false;
  std::string plot_host = "127.0.0.1";
  uint16_t plot_port = 9870;
  double init_pitch = 999.0;
  std::string save_snap;
  std::string save_video;
  int burst_ms = 0;
  double spinup_s = 5.0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: auto_aim_debug_mpc [config.yaml] [--headless] [--no-control] [--allow-fire] [--spinup-s=5.0] [--burst-ms=700] [--init-pitch=-0.28] [--save-snap=/tmp/snap.jpg]\n";
      return 0;
    } else if (arg == "--headless" || arg == "--headless=true") {
      headless = true;
    } else if (arg == "--no-control" || arg == "--no-control=true") {
      no_control = true;
    } else if (arg == "--allow-fire" || arg == "--allow-fire=true") {
      allow_fire = true;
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
    "[auto_aim_debug_mpc] config={} headless={} no_control={} allow_fire={} spinup_s={:.1f} burst_ms={} init_pitch={:.2f} plot={}:{}",
    config_path, headless, no_control, allow_fire, spinup_s, burst_ms, init_pitch, plot_host, plot_port);

  tools::Exiter exiter;
  tools::Plotter plotter(plot_host, plot_port);

  io::Gimbal gimbal(config_path);
  io::Camera camera(config_path);

  auto_aim::YOLO yolo(config_path, !headless);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);

  const auto cfg_yaml = tools::load(config_path);
  const double decision_speed =
    cfg_yaml["decision_speed"] ? cfg_yaml["decision_speed"].as<double>() : 7.0;
  const double low_speed_delay_time =
    cfg_yaml["low_speed_delay_time"] ? cfg_yaml["low_speed_delay_time"].as<double>() : 0.0;
  const double high_speed_delay_time =
    cfg_yaml["high_speed_delay_time"] ? cfg_yaml["high_speed_delay_time"].as<double>() : 0.0;

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);

  std::atomic<double> latest_fps{0.0};
  std::atomic<double> latest_detect_ms{0.0};
  std::atomic<int> latest_armor_count{0};
  std::atomic<bool> latest_send_fric{false};
  std::atomic<bool> latest_send_fire{false};
  std::atomic<double> latest_dyn_err_deg{0.0};
  std::atomic<double> latest_w{0.0};

  std::atomic<bool> quit = false;
  auto plan_thread = std::thread([&]() {
    auto t0 = std::chrono::steady_clock::now();
    uint16_t last_bullet_count = 0;
    bool has_init_yaw = false;
    float hold_yaw = 0.0f;
    bool lock_timer_started = false;
    std::chrono::steady_clock::time_point lock_start_t;
    bool burst_done = false;
    bool logged_spinup = false;
    bool logged_firing = false;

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
      const double active_delay_s =
        (target.has_value() && std::abs(target->ekf_x()[7]) > decision_speed)
          ? high_speed_delay_time
          : low_speed_delay_time;
      const double expected_now_yaw =
        tools::limit_rad(plan.target_yaw - active_delay_s * plan.yaw_vel);
      const double cur_yaw_err =
        plan.control ? std::abs(tools::limit_rad(expected_now_yaw - gs.yaw)) : 99.0;

      if (!no_control && plan.control && allow_fire) {
        if (burst_ms > 0) {
          if (!burst_done) {
            if (!lock_timer_started && cur_yaw_err < 0.045) {
              lock_timer_started = true;
              lock_start_t = std::chrono::steady_clock::now();
              tools::logger()->info("[CAL_SHOT] Locked on target (dyn_yaw_err={:.2f} deg). Settling 0.8s...", cur_yaw_err * 57.3);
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
              if (lt >= fire_start && lt < fire_end && cur_yaw_err < 0.045) {
                send_fire = true;
                if (!logged_firing) { logged_firing = true; tools::logger()->info("[CAL_SHOT] Firing burst ({} ms)! imu_y={:.4f} plan_y={:.4f} imu_p={:.4f}({:.2f}deg) plan_p={:.4f} dyn_err={:.2f}deg", burst_ms, gs.yaw, plan.yaw, gs.pitch, gs.pitch*57.3, plan.pitch, cur_yaw_err*57.3); }
              }
              if (lt >= fric_end) {
                burst_done = true;
                tools::logger()->info("[CAL_SHOT] Calibration burst finished ({} ms). Fire & fric OFF.", burst_ms);
              }
            }
          }
        } else {
          send_fric = true;
          send_fire = plan.fire && (cur_yaw_err < 0.045);
        }
      }

      latest_send_fric = send_fric;
      latest_send_fire = send_fire;
      latest_dyn_err_deg = plan.control ? (cur_yaw_err * 57.3) : 99.0;
      latest_w = target.has_value() ? target->ekf_x()[7] : 0.0;

      if (!no_control) {
        gimbal.send(
          send_control, send_fire, cmd_yaw, plan.yaw_vel, plan.yaw_acc,
          cmd_pitch, plan.pitch_vel, plan.pitch_acc, send_fric);
      }

      auto fired = gs.bullet_count > last_bullet_count;
      last_bullet_count = gs.bullet_count;

      nlohmann::json data;
      data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);

      data["gimbal_yaw"] = gs.yaw;
      data["gimbal_yaw_vel"] = gs.yaw_vel;
      data["gimbal_pitch"] = gs.pitch;
      data["gimbal_pitch_vel"] = gs.pitch_vel;

      data["target_yaw"] = plan.control ? plan.target_yaw : gs.yaw;
      data["target_pitch"] = plan.control ? plan.target_pitch : gs.pitch;

      data["plan_yaw"] = plan.control ? plan.yaw : gs.yaw;
      data["plan_yaw_vel"] = plan.control ? plan.yaw_vel : 0.0f;
      data["plan_yaw_acc"] = plan.control ? plan.yaw_acc : 0.0f;

      data["plan_pitch"] = plan.control ? plan.pitch : gs.pitch;
      data["plan_pitch_vel"] = plan.control ? plan.pitch_vel : 0.0f;
      data["plan_pitch_acc"] = plan.control ? plan.pitch_acc : 0.0f;

      data["yaw_err"] = plan.control ? tools::limit_rad(plan.target_yaw - gs.yaw) : 0.0;
      data["pitch_err"] = plan.control ? (plan.target_pitch - gs.pitch) : 0.0;

      data["control"] = plan.control ? 1 : 0;
      data["fire"] = (burst_ms > 0 ? send_fire : plan.fire) ? 1 : 0;
      data["fired"] = fired ? 1 : 0;

      if (target.has_value()) {
        data["target_z"] = target->ekf_x()[4];
        data["target_vz"] = target->ekf_x()[5];
        data["w"] = target->ekf_x()[7];
      } else {
        data["target_z"] = 0.0;
        data["target_vz"] = 0.0;
        data["w"] = 0.0;
      }

      data["fps"] = latest_fps.load();
      data["detect_ms"] = latest_detect_ms.load();
      data["armor_count"] = latest_armor_count.load();

      plotter.plot(data);

      std::this_thread::sleep_for(10ms);
    }
  });

  cv::Mat img;
  std::chrono::steady_clock::time_point t;
  auto last_frame_time = std::chrono::steady_clock::now();
  cv::VideoWriter video_writer;
  int recorded_frames = 0;

  while (!exiter.exit()) {
    camera.read(img, t);
    auto t_proc0 = std::chrono::steady_clock::now();
    auto q = gimbal.q(t);

    solver.set_R_gimbal2world(q);
    auto armors = yolo.detect(img);
    auto targets = tracker.track(armors, t);
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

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
      }
      auto gs_vis = gimbal.state();
      tools::draw_text(vis, fmt::format("IMU y={:.3f} p={:.3f}({:.1f}deg) armors={} fps={:.1f}",
                       gs_vis.yaw, gs_vis.pitch, gs_vis.pitch * 57.3, armors.size(), latest_fps.load()),
                       {10, 25}, {255, 255, 0}, 0.55, 1);
      const bool is_fire = latest_send_fire.load();
      const bool is_fric = latest_send_fric.load();
      tools::draw_text(
        vis,
        fmt::format("w={:+.2f} rad/s | dyn_err={:.2f}deg | FRIC:{} | {}",
                    latest_w.load(), latest_dyn_err_deg.load(),
                    is_fric ? "ON" : "OFF", is_fire ? "FIRING" : "HOLD"),
        {10, 50}, is_fire ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0), 0.6, 2);
      if (do_video) {
        if (!video_writer.isOpened()) {
          video_writer.open(
            save_video, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), 30.0, vis.size());
          if (video_writer.isOpened()) {
            tools::logger()->info("[auto_aim_debug_mpc] Recording video to {} ({}x{})",
                                  save_video, vis.cols, vis.rows);
          } else {
            tools::logger()->warn("[auto_aim_debug_mpc] Failed to open video writer: {}", save_video);
          }
        }
        if (video_writer.isOpened()) {
          video_writer.write(vis);
          recorded_frames++;
        }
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

  if (video_writer.isOpened()) {
    video_writer.release();
    tools::logger()->info("[auto_aim_debug_mpc] Saved {} video frames to {}", recorded_frames, save_video);
  }
  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  if (!no_control) {
    gimbal.send(false, false, 0, 0, 0, 0, 0, 0);
  }
  return 0;
}

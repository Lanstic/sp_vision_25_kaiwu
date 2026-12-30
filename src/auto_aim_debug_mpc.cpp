#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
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
#include "tools/trajectory.hpp"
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
  const double yaw_offset_rad =
    (cfg_yaml["yaw_offset"] ? cfg_yaml["yaw_offset"].as<double>() : 0.0) / 57.3;
  const double pitch_offset_rad =
    (cfg_yaml["pitch_offset"] ? cfg_yaml["pitch_offset"].as<double>() : 0.0) / 57.3;
  const double cam_muzzle_z =
    cfg_yaml["camera_muzzle_vertical_offset_m"]
      ? cfg_yaml["camera_muzzle_vertical_offset_m"].as<double>()
      : 0.0;
  constexpr double TRIGGER_DELAY_S = 0.045; // 拨弹与指令传输延迟估计（约 45 ms）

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
  std::mutex hit_vis_mutex;
  bool latest_has_hit_xyza = false;
  Eigen::Vector4d latest_hit_xyza = Eigen::Vector4d::Zero();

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
        const double v_bullet = (gs.bullet_speed >= 10.0 && gs.bullet_speed <= 25.0) ? gs.bullet_speed : 20.5;
        const auto now_tp = std::chrono::steady_clock::now();
        auto_aim::Target hit_t = *target;
        hit_t.predict(now_tp + std::chrono::microseconds(static_cast<int>(TRIGGER_DELAY_S * 1e6)));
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
          if (face_err > 48.0 / 57.3) continue;  // 消除 90 deg 间隔四板之间的盲区，仅拒绝明显侧身板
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
          if (face_err > 48.0 / 57.3) continue;
          const double req_yaw = tools::limit_rad(std::atan2(xyza[1], xyza[0]) + yaw_offset_rad);
          const double ye = std::abs(tools::limit_rad(req_yaw - gs.yaw));
          if (ye < vis_best_ye) {
            vis_best_ye = ye;
            best_hit_xyza = xyza;
            has_vis_hit = true;
          }
        }
        has_best_hit = has_best_hit && has_vis_hit;
        const bool is_anti_spin = (std::abs(st_hit[7]) > 5.6);
        const double center_yaw_err = std::abs(tools::limit_rad(plan.target_yaw - gs.yaw));
        const double center_pitch_err = std::abs(plan.target_pitch - gs.pitch);
        if (is_anti_spin) {
          // 超高速小陀螺打中心模式 (>5.6 rad/s)：Yaw 稳锁旋转中心 + Pitch 同步高低错层 + ±12° 相位点射
          hit_yaw_err = center_yaw_err;
          hit_pitch_err = center_pitch_err;
          double min_front_rel = 99.0;
          for (const auto & xyza : hit_t.armor_xyza_list()) {
            const double ar = std::abs(tools::limit_rad(xyza[3] - center_yaw_hit));
            if (ar < min_front_rel) min_front_rel = ar;
          }
          aim_on_ok = (!latest_blind_locked.load()) &&
                      (min_front_rel < 12.0 / 57.3) &&
                      (center_yaw_err < 1.3 / 57.3) && (center_pitch_err < 1.2 / 57.3);
        } else {
          // 静止与中高速追板模式 (<=5.6 rad/s)：双轴 Preview-MPC + Hybrid AccFF 跟板 + 避全向轮开火窗口
          bool pre_switch_ok = true;
          const double w_now = st_hit[7];
          if (std::abs(w_now) > 1.2) {
            const double dir = (w_now > 0.0) ? 1.0 : -1.0;
            const double plan_center_yaw = std::atan2(st_hit[2], st_hit[0]);
            const double leave_deg = (std::abs(w_now) < 3.8) ? 2.0 : 7.0;
            // Real2Sim 真像素验证：内凹装甲板两侧全向轮探出 +5cm，将命中角收紧至 (-24°~+20°)
            // 既避开迎面侧早切空档与全向轮挡弹，又彻底杜绝打向即将背转的离场板。
            const double impact_signed =
              tools::limit_rad(planner.debug_xyza[3] - plan_center_yaw) * dir;
            const double switch_angle =
              tools::limit_rad(planner.debug_xyza[3] - w_now * fly_s - plan_center_yaw) * dir;
            pre_switch_ok = (switch_angle > -58.0 / 57.3) &&
                            (switch_angle < (leave_deg - 2.5) / 57.3) &&
                            (impact_signed > -24.0 / 57.3) &&
                            (impact_signed < 20.0 / 57.3);
          }
          const bool slew_settled =
            (std::abs(static_cast<double>(gs.yaw_vel) - plan.yaw_vel) < 24.0 / 57.3) &&
            (center_yaw_err < 1.25 / 57.3);
          const bool raw_aim_ok = (!latest_blind_locked.load()) && has_best_hit && pre_switch_ok &&
                                  slew_settled && (hit_yaw_err < 2.0 / 57.3) &&
                                  (hit_pitch_err < 2.0 / 57.3);
          // 20ms (2 tick) 稳态消抖：滤除换板瞬间 0~10ms 瞬态毛刺点射
          static int aim_ok_streak = 0;
          aim_ok_streak = raw_aim_ok ? std::min(aim_ok_streak + 1, 10) : 0;
          aim_on_ok = (aim_ok_streak >= 2);
        }
      }
      {
        std::lock_guard<std::mutex> lk(hit_vis_mutex);
        latest_has_hit_xyza = has_best_hit;
        latest_hit_xyza = best_hit_xyza;
      }
      const double cur_yaw_err = hit_yaw_err;

      if (!no_control && allow_fire) {
        if (burst_ms > 0) {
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
          send_fric = true;
          send_fire = plan.control && plan.fire && aim_on_ok;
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
      data["blind_locked"] = latest_blind_locked.load() ? 1 : 0;

      plotter.plot(data);

      std::this_thread::sleep_for(10ms);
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
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    // 丢板盲扫迟滞保护：允许 1~3 帧弹丸飞过瞬时遮挡不停火；连续 >=4 帧无有效装甲板观测则锁火，
    // 等重新看到有效观测连续 2 帧（让 EKF 拉正中心）后再恢复开火。
    static int lost_streak = 0;
    static int seen_streak = 0;
    const bool valid_obs = (!targets.empty()) && (tracker.state() == "tracking");
    if (valid_obs) {
      lost_streak = 0;
      seen_streak++;
      if (seen_streak >= 2) latest_blind_locked = false;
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
      tools::draw_text(vis, fmt::format("IMU y={:.3f} p={:.3f}({:.1f}deg) armors={} fps={:.1f}",
                       gs_vis.yaw, gs_vis.pitch, gs_vis.pitch * 57.3, armors.size(), latest_fps.load()),
                       {10, 25}, {255, 255, 0}, 0.55, 1);
      const bool is_fire = latest_send_fire.load();
      const bool is_fric = latest_send_fric.load();
      tools::draw_text(
        vis,
        fmt::format("w={:+.2f} rad/s | hit_err={:.2f}deg | FRIC:{} | {}",
                    latest_w.load(), latest_dyn_err_deg.load(),
                    is_fric ? "ON" : "OFF", is_fire ? "FIRING" : "HOLD"),
        {10, 50}, is_fire ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0), 0.6, 2);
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

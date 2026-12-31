#include <fmt/core.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/searcher.hpp"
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

// 当前哨兵自瞄调试主入口：相机主线程负责“检测/解算/跟踪”，独立规划线程负责
// “预测/MPC/搜索/开火门控/0x5A下发”，两级容量为1的队列始终保留最新状态。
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

  auto_aim::YOLO yolo(config_path, true);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Planner planner(config_path);
  auto_aim::Searcher searcher(config_path);

  auto config = tools::load(config_path);
  const double auto_fire_gimbal_tolerance =
    (config["auto_fire_gimbal_tolerance"]
       ? config["auto_fire_gimbal_tolerance"].as<double>()
       : 0.8) /
    57.3;
  const double auto_fire_hold_time =
    config["auto_fire_hold_time"] ? config["auto_fire_hold_time"].as<double>() : 0.12;

  tools::ThreadSafeQueue<std::optional<auto_aim::Target>, true> target_queue(1);
  target_queue.push(std::nullopt);

  std::atomic<bool> quit = false;
  auto plan_thread = std::thread([&]() {
    auto t0 = std::chrono::steady_clock::now();
    uint16_t last_bullet_count = 0;
    bool fire_wait_active = false;
    std::chrono::steady_clock::time_point fire_wait_start;
    bool fire_target_valid = false;
    auto_aim::ArmorName fire_target_name = auto_aim::ArmorName::not_armor;
    auto_aim::ArmorType fire_target_type = auto_aim::ArmorType::small;

    while (!quit) {
      auto target = target_queue.front();
      auto gs = gimbal.state();
      auto now = std::chrono::steady_clock::now();

      // 首帧姿态到达前禁止任何角度控制，避免把默认的0rad当成当前位置导致开机低头
      if (!gs.valid) {
        gimbal.send(false, false, 0, 0, 0, 0, 0, 0, false);
        std::this_thread::sleep_for(10ms);
        continue;
      }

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
      if (target.has_value()) plan = planner.plan(target, gs.bullet_speed);

      if (plan.control) {
        searcher.observe_target(plan, now);
      } else {
        // 目标短暂丢失时保持最后姿态，超时后执行 fire=false 的先抬头再整圈 W 型搜索
        plan = searcher.search(now, gs.yaw, gs.pitch);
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

      nlohmann::json data;
      data["t"] = tools::delta_time(std::chrono::steady_clock::now(), t0);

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

      std::this_thread::sleep_for(10ms);
    }
  });

  cv::Mat img;
  std::chrono::steady_clock::time_point t;

  while (!exiter.exit()) {
    camera.read(img, t);
    auto q = gimbal.q(t);

    solver.set_R_gimbal2world(q);
    auto armors = yolo.detect(img);
    auto targets = tracker.track(armors, t);
    if (!targets.empty())
      target_queue.push(targets.front());
    else
      target_queue.push(std::nullopt);

    if (!targets.empty()) {
      auto target = targets.front();

      // 当前帧target更新后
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

    cv::resize(img, img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
    cv::imshow("reprojection", img);
    auto key = cv::waitKey(1);
    if (key == 'q') break;
  }

  quit = true;
  if (plan_thread.joinable()) plan_thread.join();
  gimbal.send(false, false, 0, 0, 0, 0, 0, 0);

  return 0;
}

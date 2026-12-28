#include <fmt/core.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>

#include "io/camera.hpp"
#include "io/gimbal/gimbal.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/img_tools.hpp"
#include "tools/math_tools.hpp"

using namespace std::chrono_literals;

int main(int argc, char * argv[])
{
  std::string cfg = (argc > 1) ? argv[1] : "configs/sentry_main.yaml";
  io::Gimbal gimbal(cfg);
  io::Camera camera(cfg);
  auto_aim::YOLO yolo(cfg, false);
  auto_aim::Solver solver(cfg);
  auto_aim::Tracker tracker(cfg, solver);

  // Wait for first valid IMU
  for (int i = 0; i < 200; ++i) {
    auto gs = gimbal.state();
    if (gs.yaw != 0.0f || gs.pitch != 0.0f) break;
    std::this_thread::sleep_for(10ms);
  }
  const float yaw0 = gimbal.state().yaw;
  const float cmd_pitch = -0.28f;  // lifts heavy pitch barrel near horizontal (~0 deg)

  std::ofstream csv("/tmp/diag_world.csv");
  csv << "t,phase,imu_yaw,imu_pitch,q_yaw,q_pitch,armor_n,u,v,gx,gy,gz,g_yaw,wx,wy,wz,w_yaw,ekf_w,detect_ms\n";

  auto t0 = std::chrono::steady_clock::now();
  bool snapped = false;
  cv::Mat img;
  std::chrono::steady_clock::time_point t_cam;

  while (true) {
    double elapsed = tools::delta_time(std::chrono::steady_clock::now(), t0);
    if (elapsed > 9.2) break;

    std::string phase;
    float cmd_yaw = yaw0;
    if (elapsed < 2.2) {
      phase = "center";
      cmd_yaw = yaw0;
    } else if (elapsed < 4.0) {
      phase = "left";
      cmd_yaw = static_cast<float>(tools::limit_rad(yaw0 + 0.15));
    } else if (elapsed < 5.8) {
      phase = "right";
      cmd_yaw = static_cast<float>(tools::limit_rad(yaw0 - 0.15));
    } else if (elapsed < 8.8) {
      phase = "sine";
      cmd_yaw = static_cast<float>(tools::limit_rad(yaw0 + 0.15 * std::sin(2.0 * M_PI * 0.8 * (elapsed - 5.8))));
    } else {
      phase = "return";
      cmd_yaw = yaw0;
    }

    // SAFETY: fire=false ALWAYS!
    gimbal.send(true, false, cmd_yaw, 0, 0, cmd_pitch, 0, 0);

    camera.read(img, t_cam);
    auto tp0 = std::chrono::steady_clock::now();
    auto q = gimbal.q(t_cam);
    auto gs = gimbal.state();
    auto q_ypr = tools::eulers(q, 2, 1, 0);

    solver.set_R_gimbal2world(q);
    auto armors = yolo.detect(img);
    auto targets = tracker.track(armors, t_cam);
    double detect_ms = tools::delta_time(std::chrono::steady_clock::now(), tp0) * 1000.0;

    if (!snapped && elapsed > 1.5 && !img.empty()) {
      cv::Mat vis = img.clone();
      for (const auto & a : armors) {
        tools::draw_points(vis, a.points, {0, 255, 255}, 2);
        tools::draw_text(vis, fmt::format("{} {:.2f} {:.2f}m", auto_aim::ARMOR_NAMES[a.name], a.confidence, a.xyz_in_gimbal.norm()),
                         a.center, {0, 255, 255}, 0.5, 1);
      }
      tools::draw_text(vis, fmt::format("IMU y={:.3f} p={:.3f}({:.1f}deg) n={}", gs.yaw, gs.pitch, gs.pitch*57.3, armors.size()),
                       {10, 25}, {255, 255, 0}, 0.55, 1);
      cv::imwrite("/tmp/diag_center.jpg", vis);
      snapped = true;
    }

    double u = 0, v = 0, gx = 0, gy = 0, gz = 0, gyaw = 0, wx = 0, wy = 0, wz = 0, wyaw = 0, ekf_w = 0;
    if (!armors.empty()) {
      const auto & a = armors.front();
      u = a.center.x; v = a.center.y;
      gx = a.xyz_in_gimbal.x(); gy = a.xyz_in_gimbal.y(); gz = a.xyz_in_gimbal.z();
      gyaw = std::atan2(gy, gx);
      wx = a.xyz_in_world.x(); wy = a.xyz_in_world.y(); wz = a.xyz_in_world.z();
      wyaw = std::atan2(wy, wx);
    }
    if (!targets.empty()) {
      ekf_w = targets.front().ekf_x()[7];
    }

    csv << fmt::format("{:.4f},{},{:.5f},{:.5f},{:.5f},{:.5f},{},{:.1f},{:.1f},{:.4f},{:.4f},{:.4f},{:.5f},{:.4f},{:.4f},{:.4f},{:.5f},{:.4f},{:.2f}\n",
                       elapsed, phase, gs.yaw, gs.pitch, q_ypr[0], q_ypr[1], armors.size(),
                       u, v, gx, gy, gz, gyaw, wx, wy, wz, wyaw, ekf_w, detect_ms);
  }

  for (int i = 0; i < 5; ++i) {
    gimbal.send(false, false, 0, 0, 0, 0, 0, 0);
    std::this_thread::sleep_for(10ms);
  }
  return 0;
}

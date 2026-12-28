#include "planner.hpp"

#include <algorithm>
#include <vector>

#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace auto_aim
{
Planner::Planner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  if (yaml["camera_muzzle_vertical_offset_m"]) camera_muzzle_vertical_offset_ = yaml["camera_muzzle_vertical_offset_m"].as<double>();
  if (yaml["auto_fire"]) auto_fire_ = yaml["auto_fire"].as<bool>();
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  decision_speed_ = tools::read<double>(yaml, "decision_speed");
  high_speed_delay_time_ = tools::read<double>(yaml, "high_speed_delay_time");
  low_speed_delay_time_ = tools::read<double>(yaml, "low_speed_delay_time");

  prediction_linear_deadband_ = 0.05;
  prediction_linear_full_speed_ = 0.25;
  prediction_angular_deadband_ = 0.08;
  prediction_angular_full_speed_ = 0.30;
  if (yaml["prediction_linear_deadband"]) {
    prediction_linear_deadband_ = yaml["prediction_linear_deadband"].as<double>();
  }
  if (yaml["prediction_linear_full_speed"]) {
    prediction_linear_full_speed_ = yaml["prediction_linear_full_speed"].as<double>();
  }
  if (yaml["prediction_angular_deadband"]) {
    prediction_angular_deadband_ = yaml["prediction_angular_deadband"].as<double>();
  }
  if (yaml["prediction_angular_full_speed"]) {
    prediction_angular_full_speed_ = yaml["prediction_angular_full_speed"].as<double>();
  }

  setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);
}

Planner::~Planner() = default;

Plan Planner::plan(Target target, double bullet_speed)
{
  // 0. Check bullet speed
  if (bullet_speed < 10 || bullet_speed > 25) {
    bullet_speed = 22;
  }

  // 规划副本先收缩不可信的微小速度，静止目标不会被 EKF 噪声持续外推
  target.damp_planning_velocity(
    prediction_linear_deadband_, prediction_linear_full_speed_, prediction_angular_deadband_,
    prediction_angular_full_speed_);

  // 整个预测时域锁定当前跟踪的装甲板，避免旋转时在四块板之间来回切换
  const int id = armor_id(target);
  double fly_time = 0.0;
  Target predicted = target;
  for (int iter = 0; iter < 3; ++iter) {
    predicted = target;
    predicted.predict(fly_time);
    const auto xyza = armor_xyza(predicted, id);
    const double distance = xyza.head<2>().norm();
    const auto bullet_traj = tools::Trajectory(bullet_speed, distance, xyza.z());
    if (bullet_traj.unsolvable) return {false};
    fly_time = bullet_traj.fly_time;
  }

  predicted = target;
  predicted.predict(fly_time);
  const Eigen::Vector4d predicted_aim_xyza = armor_xyza(predicted, id);

  // 2. Get trajectory
  double yaw0;
  Trajectory traj;
  try {
    yaw0 = aim(predicted, id, bullet_speed)(0);
    traj = get_trajectory(predicted, id, yaw0, bullet_speed);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }

  // 超高速小陀螺打中心（|w| > 5.0 rad/s）：
  // 中低速 (<=5 rad/s) 用 0.17s 滞后全补偿追板可获得 300ms+ 单板连续跟打窗；
  // 仅当超高速旋转云台物理追不上时，才切到稳锁旋转中心模式。
  const auto pred_state = predicted.ekf_x();
  const double pred_w = pred_state[7];
  if (std::abs(pred_w) > 5.0) {
    const double xc = pred_state[0];
    const double yc = pred_state[2];
    const double dist_c = std::hypot(xc, yc);
    const double r_front = std::clamp(pred_state[8], 0.12, 0.40);
    const double dist_front = std::max(0.3, dist_c - r_front);
    const double z_armor = predicted_aim_xyza[2];
    const auto center_traj = tools::Trajectory(bullet_speed, dist_front, z_armor + camera_muzzle_vertical_offset_);
    if (!center_traj.unsolvable) {
      const double center_yaw = tools::limit_rad(std::atan2(yc, xc) + yaw_offset_);
      const double center_pitch = -center_traj.pitch - pitch_offset_;
      const double pred_center_yaw = std::atan2(yc, xc);
      const double pred_armor_rel =
        std::abs(tools::limit_rad(predicted_aim_xyza[3] - pred_center_yaw));

      debug_xyza = predicted_aim_xyza;
      Plan plan;
      plan.control = true;
      plan.target_yaw = center_yaw;
      plan.target_pitch = center_pitch;
      plan.yaw = center_yaw;
      plan.yaw_vel = 0.0;
      plan.yaw_acc = 0.0;
      plan.pitch = center_pitch;
      plan.pitch_vel = 0.0;
      plan.pitch_acc = 0.0;
      plan.fire = auto_fire_ && (pred_armor_rel < 45.0 / 57.3);
      return plan;
    }
  }

  // 红色调试框表示子弹到达时刻锁定的预测装甲板，而不是预测末端位置
  debug_xyza = predicted_aim_xyza;

  // 3. Solve yaw
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);

  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  tiny_solve(yaw_solver_);

  // 4. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  tiny_solve(pitch_solver_);

  Plan plan;
  plan.control = true;

  plan.target_yaw = tools::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = tools::limit_rad(yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
  plan.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
  plan.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);

  plan.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  plan.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  plan.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);

  const double pred_center_yaw = std::atan2(pred_state[2], pred_state[0]);
  const double pred_armor_rel =
    std::abs(tools::limit_rad(predicted_aim_xyza[3] - pred_center_yaw));
  constexpr double MAX_FIRE_ARMOR_ANGLE = 45.0 / 57.3;

  auto shoot_offset_ = 2;
  plan.fire =
    auto_fire_ &&
    pred_armor_rel < MAX_FIRE_ARMOR_ANGLE &&
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  return plan;
}

Plan Planner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) {
    locked_armor_id_ = -1;
    return {false};
  }

  target->damp_planning_velocity(
    prediction_linear_deadband_, prediction_linear_full_speed_, prediction_angular_deadband_,
    prediction_angular_full_speed_);

  double delay_time =
    std::abs(target->ekf_x()[7]) > decision_speed_ ? high_speed_delay_time_ : low_speed_delay_time_;

  auto future = std::chrono::steady_clock::now() + std::chrono::microseconds(int(delay_time * 1e6));

  target->predict(future);

  return plan(*target, bullet_speed);
}

void Planner::setup_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_yaw_acc = tools::read<double>(yaml, "max_yaw_acc");
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = 10;
}

void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  pitch_solver_->settings->max_iter = 10;
}

int Planner::armor_id(const Target & target)
{
  const auto armors = target.armor_xyza_list();
  if (armors.empty()) return 0;

  // 使用装甲板法线与车体中心方向的夹角选择正面可见板，而不是跟随每帧检测 ID
  const auto state = target.ekf_x();
  const double center_yaw = std::atan2(state[2], state[0]);
  const double w = state[7];
  auto armor_rel = [&](int id) {
    return tools::limit_rad(armors[static_cast<std::size_t>(id)][3] - center_yaw);
  };
  auto armor_score = [&](int id) { return std::abs(armor_rel(id)); };

  int best_id = 0;
  double best_score = armor_score(0);
  for (int i = 1; i < static_cast<int>(armors.size()); ++i) {
    const double score = armor_score(i);
    if (score < best_score) {
      best_id = i;
      best_score = score;
    }
  }

  // 旋转追板时（target 已按 delay_time=0.17s 超前 ~29 deg），
  // 预测板转过中心 +42 deg（对应真实板约 +13 deg）时切到下一块迎面板，
  // 云台回扫 ~180 ms 后恰好在真实板 -46 deg 处迎面接住，实现 300ms+ 完整正面跟打！
  if (std::abs(w) > 1.0 && armors.size() >= 2) {
    const double dir = (w > 0.0) ? 1.0 : -1.0;
    constexpr double SPIN_LEAVE_ANGLE = 42.0 / 57.3;
    if (locked_armor_id_ < 0 || locked_armor_id_ >= static_cast<int>(armors.size())) {
      locked_armor_id_ = best_id;
    }
    const double locked_signed = armor_rel(locked_armor_id_) * dir;
    if (locked_signed > SPIN_LEAVE_ANGLE || std::abs(locked_signed) > 75.0 / 57.3) {
      int next_id = best_id;
      double best_in_score = 1e9;
      for (int i = 0; i < static_cast<int>(armors.size()); ++i) {
        const double s_ang = armor_rel(i) * dir;
        if (s_ang <= SPIN_LEAVE_ANGLE && s_ang > -85.0 / 57.3) {
          // 优先选离正面中心最近且尚未离场的迎面板
          const double cost = std::abs(s_ang);
          if (cost < best_in_score) {
            best_in_score = cost;
            next_id = i;
          }
        }
      }
      locked_armor_id_ = next_id;
    }
    return locked_armor_id_;
  }

  if (locked_armor_id_ < 0 || locked_armor_id_ >= static_cast<int>(armors.size())) {
    locked_armor_id_ = best_id;
    return locked_armor_id_;
  }

  const double locked_score = armor_score(locked_armor_id_);
  constexpr double MAX_VISIBLE_ANGLE = 75.0 / 57.3;
  constexpr double SWITCH_MARGIN = 12.0 / 57.3;
  if (locked_score > MAX_VISIBLE_ANGLE || best_score + SWITCH_MARGIN < locked_score) {
    locked_armor_id_ = best_id;
  }
  return locked_armor_id_;
}

Eigen::Vector4d Planner::armor_xyza(const Target & target, int id) const
{
  const auto armors = target.armor_xyza_list();
  return armors.at(static_cast<std::size_t>(id));
}

Eigen::Matrix<double, 2, 1> Planner::aim(const Target & target, int id, double bullet_speed)
{
  const auto xyza = armor_xyza(target, id);
  const auto xyz = xyza.head<3>();
  const double distance = xyz.head<2>().norm();
  const double azim = std::atan2(xyz.y(), xyz.x());
  const auto bullet_traj = tools::Trajectory(bullet_speed, distance, xyz.z() + camera_muzzle_vertical_offset_);
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  return {tools::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}

Trajectory Planner::get_trajectory(
  Target & target, int id, double yaw0, double bullet_speed)
{
  Trajectory traj;

  target.predict(-DT * (HALF_HORIZON + 1));
  auto yaw_pitch_last = aim(target, id, bullet_speed);

  target.predict(DT);  // [0] = -HALF_HORIZON * DT -> [HHALF_HORIZON] = 0
  auto yaw_pitch = aim(target, id, bullet_speed);

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT);
    auto yaw_pitch_next = aim(target, id, bullet_speed);

    auto yaw_vel = tools::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    traj.col(i) << tools::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

}  // namespace auto_aim

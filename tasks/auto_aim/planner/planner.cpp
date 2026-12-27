#include "planner.hpp"

#include <algorithm>
#include <stdexcept>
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
  // 相机在发射器上方，必须按距离抬高相机光轴；兼容旧配置键muzzle_drop_residual_m
  camera_muzzle_vertical_offset_ =
    yaml["camera_muzzle_vertical_offset_m"]
      ? yaml["camera_muzzle_vertical_offset_m"].as<double>()
      : (yaml["muzzle_drop_residual_m"] ? yaml["muzzle_drop_residual_m"].as<double>() : 0.0);
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  auto_fire_ = yaml["auto_fire"] ? yaml["auto_fire"].as<bool>() : false;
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

  // 构造中任一步抛异常时，已分配的另一个求解器也必须回收（析构函数不会为本对象执行）
  try {
    setup_yaw_solver(config_path);
    setup_pitch_solver(config_path);
  } catch (...) {
    tiny_free(yaw_solver_);
    tiny_free(pitch_solver_);
    yaw_solver_ = nullptr;
    pitch_solver_ = nullptr;
    throw;
  }
}

Planner::~Planner()
{
  // TinyMPC 以裸指针分配；释放不完整会在退出时留下泄漏
  tiny_free(yaw_solver_);
  tiny_free(pitch_solver_);
  yaw_solver_ = nullptr;
  pitch_solver_ = nullptr;
}

Eigen::Vector4d Planner::debug_xyza() const
{
  std::lock_guard<std::mutex> lock(debug_mutex_);
  return debug_xyza_;
}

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

  // 红色调试框表示子弹到达时刻锁定的预测装甲板，而不是预测末端位置
  {
    std::lock_guard<std::mutex> lock(debug_mutex_);
    debug_xyza_ = predicted_aim_xyza;
  }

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

  auto shoot_offset_ = 2;
  plan.fire =
    auto_fire_ &&
    std::hypot(
      traj(0, HALF_HORIZON + shoot_offset_) - yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset_),
      traj(2, HALF_HORIZON + shoot_offset_) -
        pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset_)) < fire_thresh_;
  // 仅在持续跟踪目标时预转摩擦轮；实际拨弹还需姿态收敛与下位机安全条件同时满足
  plan.fric_on = auto_fire_;

  // MPC 速度未通过 0x5A 下发，限制位置修正量，避免求解器尖峰造成目标预判过度
  constexpr float MAX_MPC_CORRECTION = 0.2F / 57.3F;
  const float yaw_correction = tools::limit_rad(plan.yaw - plan.target_yaw);
  const float pitch_correction = plan.pitch - plan.target_pitch;
  plan.yaw = tools::limit_rad(
    plan.target_yaw + std::clamp(yaw_correction, -MAX_MPC_CORRECTION, MAX_MPC_CORRECTION));
  plan.pitch =
    plan.target_pitch + std::clamp(pitch_correction, -MAX_MPC_CORRECTION, MAX_MPC_CORRECTION);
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
  // 其他车型配置没有速度约束字段时沿用高速上限，避免破坏旧配置加载
  auto max_yaw_vel =
    yaml["max_yaw_vel"] ? yaml["max_yaw_vel"].as<double>() : 999.0;
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  if (tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0) != 0) {
    throw std::runtime_error("TinyMPC yaw solver setup failed");
  }

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);

  // 把规划速度限制在配置范围内，防止尖峰速度让云台输出超前
  x_min.row(1).setConstant(-max_yaw_vel);
  x_max.row(1).setConstant(max_yaw_vel);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_yaw_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_yaw_acc);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  yaw_solver_->settings->max_iter = 10;
}

void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  // 其他车型配置没有速度约束字段时沿用高速上限，避免破坏旧配置加载
  auto max_pitch_vel =
    yaml["max_pitch_vel"] ? yaml["max_pitch_vel"].as<double>() : 999.0;
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  if (tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0) != 0) {
    throw std::runtime_error("TinyMPC pitch solver setup failed");
  }

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  // 俯仰轴同样约束速度状态，避免求解器在目标切换时产生阶跃输出
  x_min.row(1).setConstant(-max_pitch_vel);
  x_max.row(1).setConstant(max_pitch_vel);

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
  auto armor_score = [&](int id) {
    return std::abs(tools::limit_rad(armors[static_cast<std::size_t>(id)][3] - center_yaw));
  };

  int best_id = 0;
  double best_score = armor_score(0);
  for (int i = 1; i < static_cast<int>(armors.size()); ++i) {
    const double score = armor_score(i);
    if (score < best_score) {
      best_id = i;
      best_score = score;
    }
  }

  if (locked_armor_id_ < 0 || locked_armor_id_ >= static_cast<int>(armors.size())) {
    locked_armor_id_ = best_id;
    return locked_armor_id_;
  }

  const double locked_score = armor_score(locked_armor_id_);
  // 提前从旧装甲板切到更正对相机的下一块板，减少目标转到边缘后才换板
  constexpr double MAX_VISIBLE_ANGLE = 55.0 / 57.3;
  constexpr double SWITCH_MARGIN = 6.0 / 57.3;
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
  const auto bullet_traj = tools::Trajectory(bullet_speed, distance, xyz.z());
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  // 相机在枪口上方时，近距离必须额外抬高光轴，目标会落在画面中心偏下
  constexpr double MIN_PARALLAX_DISTANCE = 0.5;
  const double parallax =
    std::atan2(camera_muzzle_vertical_offset_, std::max(distance, MIN_PARALLAX_DISTANCE));
  return {
    tools::limit_rad(azim + yaw_offset_),
    -bullet_traj.pitch - pitch_offset_ - parallax};
}

Trajectory Planner::get_trajectory(
  Target & target, int id, double yaw0, double bullet_speed)
{
  Trajectory traj;

  target.predict(-DT * (HALF_HORIZON + 1));
  auto yaw_pitch_last = aim(target, id, bullet_speed);

  target.predict(DT);  // [0] = -HALF_HORIZON * DT -> [HHALF_HORIZON] = 0
  auto yaw_pitch = aim(target, id, bullet_speed);

  // 参考轨迹连续展开 yaw，避免目标顺时针跨越 ±π 时产生 2π 跳变
  double reference_yaw = tools::limit_rad(yaw_pitch(0) - yaw0);
  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT);
    auto yaw_pitch_next = aim(target, id, bullet_speed);

    auto yaw_vel = tools::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    traj.col(i) << reference_yaw, yaw_vel, yaw_pitch(1), pitch_vel;
    reference_yaw += tools::limit_rad(yaw_pitch_next(0) - yaw_pitch(0));

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

}  // namespace auto_aim

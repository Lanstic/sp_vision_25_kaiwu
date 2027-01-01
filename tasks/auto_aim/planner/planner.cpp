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

  // 先按近似飞行时间推算命中时刻，在“真实命中面角”上选板（与 get_trajectory 完全同步），
  // 杜绝因飞行时间长 (16m/s≈210ms) 导致切板过晚、落点打到离场靶的问题。
  const auto st_init = target.ekf_x();
  const double r_est = std::clamp(st_init[8] + 0.5 * st_init[9], 0.14, 0.38);
  const double d_est = std::max(0.3, std::hypot(st_init[0], st_init[2]) - r_est);
  const double fly_est = std::clamp(d_est / bullet_speed, 0.02, 0.50);
  Target hit_sel_target = target;
  hit_sel_target.predict(fly_est);
  const int id = armor_id(hit_sel_target);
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

  // 2. Get multi-plate preview trajectory (Yaw + Pitch dual-axis TinyMPC!)
  double yaw0;
  Trajectory traj;
  try {
    yaw0 = aim(predicted, id, bullet_speed)(0);
    traj = get_trajectory(target, fly_time, yaw0, bullet_speed);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }

  // 超高速小陀螺打中心（6.2 rad/s 进入 / 5.4 rad/s 退出迟滞）：
  // 中低速用双轴多板 Preview-MPC + Hybrid AccFF 连续追板；
  // 仅当超高速旋转云台物理追不上时，切到 Yaw 锁旋转中心（带平移角速度前馈）+ Pitch 同步双层错落高度的相位点射。
  const auto pred_state = predicted.ekf_x();
  const double pred_w = pred_state[7];
  if (!in_anti_spin_ && std::abs(pred_w) > 6.2) {
    in_anti_spin_ = true;
  } else if (in_anti_spin_ && std::abs(pred_w) < 5.4) {
    in_anti_spin_ = false;
  }
  if (in_anti_spin_) {
    const double xc = pred_state[0];
    const double yc = pred_state[2];
    const double vx = pred_state[1];
    const double vy = pred_state[3];
    const double dist_sq = std::max(0.09, xc * xc + yc * yc);
    const double dist_c = std::sqrt(dist_sq);
    const double r_avg = std::clamp(pred_state[8] + 0.5 * pred_state[9], 0.14, 0.38);
    const double dist_front = std::max(0.3, dist_c - r_avg);
    const double center_yaw = tools::limit_rad(std::atan2(yc, xc) + yaw_offset_);
    const double center_yaw_vel = std::clamp((xc * vy - yc * vx) / dist_sq, -6.0, 6.0);

    // 构造 Pitch 锁中心多高同步参考轨迹（兼容如 27sentry_v2 的高低错层双高度装甲板）
    Eigen::Matrix<double, 2, HORIZON> pitch_ref = Eigen::Matrix<double, 2, HORIZON>::Zero();
    bool pitch_ok = true;
    Target t_p = target;
    t_p.predict(-DT * HALF_HORIZON + fly_time);
    for (int i = 0; i < HORIZON; ++i) {
      const auto st_k = t_p.ekf_x();
      const double cy_k = std::atan2(st_k[2], st_k[0]);
      const auto arms_k = t_p.armor_xyza_list();
      int fi = 0;
      double best_abs = 1e9;
      for (int j = 0; j < static_cast<int>(arms_k.size()); ++j) {
        const double ae = std::abs(tools::limit_rad(arms_k[static_cast<std::size_t>(j)][3] - cy_k));
        if (ae < best_abs) {
          best_abs = ae;
          fi = j;
        }
      }
      const auto & af = arms_k[static_cast<std::size_t>(fi)];
      const double df = std::max(0.3, af.head<2>().norm());
      const auto tr_k = tools::Trajectory(bullet_speed, df, af[2] + camera_muzzle_vertical_offset_);
      if (tr_k.unsolvable) {
        pitch_ok = false;
        break;
      }
      pitch_ref(0, i) = -tr_k.pitch - pitch_offset_;
      t_p.predict(DT);
    }

    if (pitch_ok) {
      std::vector<double> dp0;
      dp0.reserve(5);
      for (int k = 0; k < 5; ++k) dp0.push_back((pitch_ref(0, k + 1) - pitch_ref(0, k)) / DT);
      std::sort(dp0.begin(), dp0.end());
      Eigen::VectorXd xp0(2);
      xp0 << pitch_ref(0, 0), dp0[dp0.size() / 2];
      tiny_set_x0(pitch_solver_, xp0);
      pitch_solver_->work->Xref = pitch_ref;
      tiny_solve(pitch_solver_);

      // 相位点射门控：仅在正面板过中心 ±12° 窗口内放行（避开探出全向轮挡弹）
      const double pred_center_yaw = std::atan2(yc, xc);
      double min_front_rel = 1e9;
      for (const auto & a_imp : predicted.armor_xyza_list()) {
        const double ar = std::abs(tools::limit_rad(a_imp[3] - pred_center_yaw));
        if (ar < min_front_rel) min_front_rel = ar;
      }

      debug_xyza = predicted_aim_xyza;
      Plan plan;
      plan.control = true;
      plan.target_yaw = static_cast<float>(center_yaw);
      plan.target_pitch = static_cast<float>(pitch_ref(0, HALF_HORIZON));
      plan.yaw = static_cast<float>(center_yaw);
      plan.yaw_vel = static_cast<float>(center_yaw_vel);
      plan.yaw_acc = 0.0F;
      plan.pitch = static_cast<float>(pitch_solver_->work->x(0, HALF_HORIZON));
      plan.pitch_vel = static_cast<float>(pitch_solver_->work->x(1, HALF_HORIZON));
      plan.pitch_acc = static_cast<float>(pitch_solver_->work->u(0, HALF_HORIZON));
      plan.fire = auto_fire_ && (min_front_rel < 10.0 / 57.3);
      plan.mpc_ref_err = 0.0F;
      plan.in_anti_spin = true;
      return plan;
    }

    const auto center_traj = tools::Trajectory(
      bullet_speed, dist_front, predicted_aim_xyza[2] + camera_muzzle_vertical_offset_);
    if (!center_traj.unsolvable) {
      const double center_pitch = -center_traj.pitch - pitch_offset_;
      const double pred_center_yaw = std::atan2(yc, xc);
      const double pred_armor_rel =
        std::abs(tools::limit_rad(predicted_aim_xyza[3] - pred_center_yaw));
      debug_xyza = predicted_aim_xyza;
      Plan plan;
      plan.control = true;
      plan.target_yaw = static_cast<float>(center_yaw);
      plan.target_pitch = static_cast<float>(center_pitch);
      plan.yaw = static_cast<float>(center_yaw);
      plan.yaw_vel = static_cast<float>(center_yaw_vel);
      plan.yaw_acc = 0.0F;
      plan.pitch = static_cast<float>(center_pitch);
      plan.pitch_vel = 0.0F;
      plan.pitch_acc = 0.0F;
      plan.fire = auto_fire_ && (pred_armor_rel < 10.0 / 57.3);
      plan.mpc_ref_err = 0.0F;
      plan.in_anti_spin = true;
      return plan;
    }
  }

  // 红色调试框表示子弹到达时刻锁定的预测装甲板，而不是预测末端位置
  debug_xyza = predicted_aim_xyza;

  // 3. Solve yaw (use jump-free median initial velocity so plate switches near k=0 don't spike x0!)
  std::vector<double> dy0, dp0;
  dy0.reserve(5);
  dp0.reserve(5);
  for (int k = 0; k < 5; ++k) {
    dy0.push_back(tools::limit_rad(traj(0, k + 1) - traj(0, k)) / DT);
    dp0.push_back((traj(2, k + 1) - traj(2, k)) / DT);
  }
  std::sort(dy0.begin(), dy0.end());
  std::sort(dp0.begin(), dp0.end());

  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), dy0[dy0.size() / 2];
  tiny_set_x0(yaw_solver_, x0);

  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  tiny_solve(yaw_solver_);

  // 4. Solve pitch
  x0 << traj(2, 0), dp0[dp0.size() / 2];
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

  // README Sec 4.4 前瞻开火门控：同时校验当前点 (HALF_HORIZON) 与 +80ms 前瞻点 (HALF_HORIZON + 8)
  // 处规划轨迹与目标参考的偏差，给供弹管余弹留出 ~80ms 清膛窗口，杜绝切板回扫甩弹。
  constexpr int SHOOT_LOOKAHEAD = 8;
  const double err_now = std::hypot(
    traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON),
    traj(2, HALF_HORIZON) - pitch_solver_->work->x(0, HALF_HORIZON));
  const double err_la = std::hypot(
    traj(0, HALF_HORIZON + SHOOT_LOOKAHEAD) -
      yaw_solver_->work->x(0, HALF_HORIZON + SHOOT_LOOKAHEAD),
    traj(2, HALF_HORIZON + SHOOT_LOOKAHEAD) -
      pitch_solver_->work->x(0, HALF_HORIZON + SHOOT_LOOKAHEAD));
  const double yaw_mpc_err = std::max(
    std::abs(tools::limit_rad(traj(0, HALF_HORIZON) - yaw_solver_->work->x(0, HALF_HORIZON))),
    std::abs(tools::limit_rad(
      traj(0, HALF_HORIZON + SHOOT_LOOKAHEAD) -
      yaw_solver_->work->x(0, HALF_HORIZON + SHOOT_LOOKAHEAD))));
  plan.mpc_ref_err = static_cast<float>(yaw_mpc_err);
  plan.in_anti_spin = false;
  plan.fire =
    auto_fire_ &&
    pred_armor_rel < MAX_FIRE_ARMOR_ANGLE &&
    std::max(err_now, err_la) < fire_thresh_;
  return plan;
}

Plan Planner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) {
    locked_armor_id_ = -1;
    in_anti_spin_ = false;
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

int Planner::select_horizon_armor_id(const Target & target, int prev_id) const
{
  const auto armors = target.armor_xyza_list();
  if (armors.empty()) return 0;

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

  if (std::abs(w) > 1.0 && armors.size() >= 2) {
    const double dir = (w > 0.0) ? 1.0 : -1.0;
    // 直接按“真实命中时刻 (t_hit)”的板面离场角切板（20°/26°）：
    // 1) 上位机开火窗在命中角 ~-20° 即停拨（余弹全部落在 -28°~+4° 进场与正心面，0% 离场落点）；
    // 2) 云台继续稳锁至命中角 +20°/26° 再回扫切入下一块进场板（-70°），给足 ~170ms 余弹清膛裕量且回扫幅值更小。
    const double leave_angle = (std::abs(w) < 3.8 ? 20.0 : 26.0) / 57.3;
    int cur_id = (prev_id >= 0 && prev_id < static_cast<int>(armors.size())) ? prev_id : best_id;
    const double locked_signed = armor_rel(cur_id) * dir;
    if (locked_signed > leave_angle || std::abs(locked_signed) > 80.0 / 57.3) {
      int next_id = best_id;
      double best_in_score = 1e9;
      for (int i = 0; i < static_cast<int>(armors.size()); ++i) {
        const double s_ang = armor_rel(i) * dir;
        if (s_ang <= leave_angle && s_ang > -115.0 / 57.3) {
          const double cost = std::abs(s_ang);
          if (cost < best_in_score) {
            best_in_score = cost;
            next_id = i;
          }
        }
      }
      cur_id = next_id;
    }
    return cur_id;
  }

  if (prev_id < 0 || prev_id >= static_cast<int>(armors.size())) return best_id;
  const double locked_score = armor_score(prev_id);
  if (locked_score > 75.0 / 57.3 || best_score + 12.0 / 57.3 < locked_score) return best_id;
  return prev_id;
}

int Planner::armor_id(const Target & target)
{
  locked_armor_id_ = select_horizon_armor_id(target, locked_armor_id_);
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
  const Target & base_target, double fly_time, double yaw0, double bullet_speed)
{
  Trajectory traj;

  // 在完整预测时域 [-0.5s, +0.5s] 内直接按“真实命中时刻 (t_hit)”步进切板，
  // 跨距离/跨弹速严格对齐命中面角（不给离场靶落点），同时保留双轴 Preview-MPC 前瞻减速回扫。
  Target t_hit = base_target;
  t_hit.predict(-DT * (HALF_HORIZON + 1) + fly_time);
  int sid = select_horizon_armor_id(t_hit, -1);
  auto yaw_pitch_last = aim(t_hit, sid, bullet_speed);

  t_hit.predict(DT);
  sid = select_horizon_armor_id(t_hit, sid);
  auto yaw_pitch = aim(t_hit, sid, bullet_speed);

  for (int i = 0; i < HORIZON; i++) {
    t_hit.predict(DT);
    sid = select_horizon_armor_id(t_hit, sid);
    auto yaw_pitch_next = aim(t_hit, sid, bullet_speed);

    auto yaw_vel = tools::limit_rad(yaw_pitch_next(0) - yaw_pitch_last(0)) / (2 * DT);
    auto pitch_vel = (yaw_pitch_next(1) - yaw_pitch_last(1)) / (2 * DT);

    traj.col(i) << tools::limit_rad(yaw_pitch(0) - yaw0), yaw_vel, yaw_pitch(1), pitch_vel;

    yaw_pitch_last = yaw_pitch;
    yaw_pitch = yaw_pitch_next;
  }

  return traj;
}

}  // namespace auto_aim

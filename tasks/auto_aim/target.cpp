#include "target.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  auto r = radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  // 旋转中心的坐标
  auto center_x = xyz[0] + r * std::cos(ypr[0]);
  auto center_y = xyz[1] + r * std::sin(ypr[0]);
  auto center_z = xyz[2];

  // x vx y vy z vz a w r l h
  // a: angle
  // w: angular velocity
  // l: r2 - r1
  // h: z2 - z1
  Eigen::VectorXd x0{{center_x, 0, center_y, 0, center_z, 0, ypr[0], 0, r, 0, 0}};  //初始化预测量
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

Target::Target(double x, double vyaw, double radius, double h)
: name(one),
  armor_type(small),
  priority(fifth),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(4),
  t_(std::chrono::steady_clock::now()),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  Eigen::VectorXd x0{{x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h}};
  Eigen::VectorXd P0_dig{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
  Eigen::MatrixXd P0 = P0_dig.asDiagonal();

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a + b;
    c[6] = tools::limit_rad(c[6]);
    return c;
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict(double dt)
{
  // 状态转移矩阵
  // clang-format off
  Eigen::MatrixXd F{
    {1, dt,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  1, dt,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  1, dt,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  1, dt,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  1,  0,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0},
    {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1}
  };
  // clang-format on

  // Piecewise White Noise Model
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  double v1, v_z, v2;
  if (name == ArmorName::outpost) {
    v1 = 0.1;   // 前哨站中心静止，压低水平漂移噪声
    v_z = 0.05;
    v2 = (update_count_ < 30) ? 4.0 : 0.2;   // 前30帧放宽角加速度便于稳锁正负号，收敛后压紧
  } else {
    // 适配 Jetson CPU ~28 FPS (dt≈0.036s)：
    // 稳态定点旋转期间收紧过程噪声 (v1=0.65, v_z=0.20, v2=4.8)，显著压低中心/高度/角速度抖动、提升靶心率；
    // 突变反转由 2D 前板方位角速度符号破锁 0.15s 极速接管；纯 2D 静止圆锥检测到真实横移时立即将 v1 抬至 68.0。
    v1 = (std::abs(ekf_.x[7]) > 0.8) ? 0.65 : 8.0;
    v_z = 0.20;
    v2 = (update_count_ > 20 && std::abs(ekf_.x[7]) > 1.5) ? 4.8 : 35.0;
    if (update_count_ > 6) {
      if (has_move_hold_ && (t_ < move_hold_until_)) {
        v1 = 68.0;
        if (ema_az_abs_ > 0.012) v2 = std::min(45.0, v2 * 2.5);
      } else if (ema_az_abs_ > 0.015) {
        v2 = std::min(95.0, v2 * (1.0 + 12.0 * (ema_az_abs_ - 0.015) / 0.006));
      }
    }
    if (occlusion_boost_) {
      v1 = std::max(v1, 28.0);
      v2 = std::max(v2, 40.0);
    }
  }
  auto a = dt * dt * dt * dt / 4;
  auto b = dt * dt * dt / 2;
  auto c = dt * dt;
  // 预测过程噪声偏差的方差
  // clang-format off
  Eigen::MatrixXd Q{
    {a * v1,  b * v1,       0,       0,       0,       0,      0,      0, 0, 0, 0},
    {b * v1,  c * v1,       0,       0,       0,       0,      0,      0, 0, 0, 0},
    {     0,       0,  a * v1,  b * v1,       0,       0,      0,      0, 0, 0, 0},
    {     0,       0,  b * v1,  c * v1,       0,       0,      0,      0, 0, 0, 0},
    {     0,       0,       0,       0, a * v_z, b * v_z,      0,      0, 0, 0, 0},
    {     0,       0,       0,       0, b * v_z, c * v_z,      0,      0, 0, 0, 0},
    {     0,       0,       0,       0,       0,       0, a * v2, b * v2, 0, 0, 0},
    {     0,       0,       0,       0,       0,       0, b * v2, c * v2, 0, 0, 0},
    {     0,       0,       0,       0,       0,       0,      0,      0, 0, 0, 0},
    {     0,       0,       0,       0,       0,       0,      0,      0, 0, 0, 0},
    {     0,       0,       0,       0,       0,       0,      0,      0, 0, 0, 0}
  };
  // clang-format on

  // 防止夹角求和出现异常值
  auto f = [&](const Eigen::VectorXd & x) -> Eigen::VectorXd {
    Eigen::VectorXd x_prior = F * x;
    x_prior[6] = tools::limit_rad(x_prior[6]);
    return x_prior;
  };

  // 前哨站转速特判（延迟至 update_count_>=28 后再硬吸附 ±2.51，防止早期镜像翻转锁死错符号）
  if (this->name == ArmorName::outpost && update_count_ >= 28 && std::abs(this->ekf_.x[7]) > 1.8)
    this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;

  ekf_.predict(F, Q, f);
}

void Target::damp_planning_velocity(
  double linear_deadband, double linear_full_speed, double angular_deadband,
  double angular_full_speed)
{
  auto smooth_scale = [](double speed, double deadband, double full_speed) {
    if (speed <= deadband) return 0.0;
    if (speed >= full_speed) return 1.0;
    const double ratio = (speed - deadband) / (full_speed - deadband);
    return ratio * ratio * (3.0 - 2.0 * ratio);
  };

  const double linear_speed =
    std::sqrt(ekf_.x[1] * ekf_.x[1] + ekf_.x[3] * ekf_.x[3] + ekf_.x[5] * ekf_.x[5]);
  const double linear_scale = smooth_scale(linear_speed, linear_deadband, linear_full_speed);
  ekf_.x[1] *= linear_scale;
  ekf_.x[3] *= linear_scale;
  ekf_.x[5] *= linear_scale;

  const double angular_speed = std::abs(ekf_.x[7]);
  const double angular_scale =
    smooth_scale(angular_speed, angular_deadband, angular_full_speed);
  ekf_.x[7] *= angular_scale;
}

void Target::update(const Armor & armor)
{
  // 装甲板匹配
  int id;
  auto min_angle_error = 1e10;
  const std::vector<Eigen::Vector4d> & xyza_list = armor_xyza_list();

  std::vector<std::pair<Eigen::Vector4d, int>> xyza_i_list;
  for (int i = 0; i < armor_num_; i++) {
    xyza_i_list.push_back({xyza_list[i], i});
  }

  std::sort(
    xyza_i_list.begin(), xyza_i_list.end(),
    [](const std::pair<Eigen::Vector4d, int> & a, const std::pair<Eigen::Vector4d, int> & b) {
      Eigen::Vector3d ypd1 = tools::xyz2ypd(a.first.head(3));
      Eigen::Vector3d ypd2 = tools::xyz2ypd(b.first.head(3));
      return ypd1[2] < ypd2[2];
    });

  // 装甲板匹配：收敛后使用距离自适应 2D 方位角 + Huber 截断板面角，避免 optimize_yaw 镜像翻转导致跨板错配
  id = xyza_i_list[0].second;
  min_angle_error = 1e10;
  const double center_yaw_pred = std::atan2(ekf_.x[2], ekf_.x[0]);
  const double pred_d_c = std::max(0.5, std::hypot(ekf_.x[0], ekf_.x[2]));
  const int init_blend_cnt = (name == ArmorName::outpost) ? 12 : 4;
  const double ang_cap = (name == ArmorName::outpost) ? 1.15 : 0.65;
  const bool use_2d_huber = (update_count_ >= init_blend_cnt);

  // 2D 前板方位角速度符号反转破锁（不依赖易翻转的 obs_yaw）：
  // 定点旋转凸转子的正面唯一可见板 (|lat_m| < 0.16m) 必满足 dy_front/dt = -r*cos(face)*w，
  // 即 sign(d(daz_front)/dt) == -sign(w)。连续 4 帧出现相反方向稳定横移即刻破除四重对称异号频闪锁死。
  if (
    convergened() && name != ArmorName::outpost && name != ArmorName::base && armor_num_ >= 3 &&
    update_count_ >= 12 && (!has_rev_cooldown_ || t_ >= rev_cooldown_until_)) {
    const double daz_f = tools::limit_rad(armor.ypd_in_world[0] - center_yaw_pred);
    const double lat_f_m = std::abs(daz_f) * pred_d_c;
    const double vlin_e = std::hypot(ekf_.x[1], ekf_.x[3]);
    const bool stat_spin =
      (std::abs(ekf_.x[7]) > 1.0) && (vlin_e < 0.45) &&
      !(has_move_hold_ && (t_ < move_hold_until_));
    if (!stat_spin) {
      rev_opp_streak_ = 0;
      rev_ema_lat_vel_ = 0.0;
      has_rev_prev_ = false;
    } else if (lat_f_m < 0.160) {
      const double dt_r = has_rev_prev_ ? tools::delta_time(t_, rev_prev_t_) : -1.0;
      if (has_rev_prev_ && dt_r >= 0.018 && dt_r <= 0.11) {
        const double step_lat = tools::limit_rad(daz_f - rev_prev_daz_) * pred_d_c;
        if (std::abs(step_lat) < 0.11) {
          const double lat_vel = step_lat / dt_r;
          if (lat_vel * (-ekf_.x[7]) < 0.0 && std::abs(lat_vel) > 0.14) {
            rev_opp_streak_++;
            rev_ema_lat_vel_ =
              (rev_opp_streak_ == 1) ? lat_vel : (0.55 * rev_ema_lat_vel_ + 0.45 * lat_vel);
          } else if (lat_vel * (-ekf_.x[7]) > 0.0 && std::abs(lat_vel) > 0.08) {
            rev_opp_streak_ = 0;
            rev_ema_lat_vel_ = 0.0;
          }
          if (
            rev_opp_streak_ >= 4 && std::abs(rev_ema_lat_vel_) > 0.24 &&
            rev_ema_lat_vel_ * (-ekf_.x[7]) < 0.0) {
            const double r_est_rev = std::clamp(ekf_.x[8] + 0.5 * ekf_.x[9], 0.17, 0.34);
            const double w_est_2d = std::clamp(-rev_ema_lat_vel_ / r_est_rev, -10.0, 10.0);
            const double sgn_new = (ekf_.x[7] > 0.0) ? -1.0 : 1.0;
            ekf_.x[7] = sgn_new * std::clamp(std::abs(w_est_2d), 1.2, 10.0);
            ekf_.P(6, 6) = std::max(ekf_.P(6, 6), 0.60);
            ekf_.P(7, 7) = std::max(ekf_.P(7, 7), 30.0);
            rev_opp_streak_ = 0;
            rev_ema_lat_vel_ = 0.0;
            rev_cooldown_until_ = t_ + std::chrono::milliseconds(450);
            has_rev_cooldown_ = true;
            rev_angle_unlock_rem_ = 5;
          }
        } else {
          rev_opp_streak_ = 0;
          rev_ema_lat_vel_ = 0.0;
        }
        rev_prev_t_ = t_;
        rev_prev_daz_ = daz_f;
      } else if (!has_rev_prev_ || dt_r > 0.11 || dt_r < -0.5) {
        rev_prev_t_ = t_;
        rev_prev_daz_ = daz_f;
        has_rev_prev_ = true;
        if (dt_r > 0.25 || dt_r < -0.5) {
          rev_opp_streak_ = 0;
          rev_ema_lat_vel_ = 0.0;
        }
      }
    }
  }

  // 3D 凸包刚体抗镜像翻转保护（不依赖 ekf_a/ekf_w，防止 round37/v45 盲区前连续镜像翻转导致跨板误匹配与 v31 频闪）：
  // 任意凸转子装甲板位于旋转中心左侧 (daz > 0) 时法向必偏左 (face < 0)，位于右侧 (daz < 0) 时法向必偏右 (face > 0)。
  double obs_yaw_use = armor.ypr_in_world[0];
  double convex_ang_var_mult = 1.0;
  bool convex_double_flip = false;
  const bool seen_multi =
    (seen_armor_ids_ != 0U) && ((seen_armor_ids_ & (seen_armor_ids_ - 1U)) != 0U);
  if (
    convergened() && armor_num_ >= 3 && name != ArmorName::outpost && name != ArmorName::base &&
    seen_multi && update_count_ >= 12) {
    const double daz_c = tools::limit_rad(armor.ypd_in_world[0] - center_yaw_pred);
    const double lat_m = std::abs(daz_c) * pred_d_c;
    const double r_hi = std::clamp(std::max(ekf_.x[8], ekf_.x[8] + ekf_.x[9]), 0.24, 0.38);
    const double vlin_ekf = std::hypot(ekf_.x[1], ekf_.x[3]);
    const bool vel_ok = (vlin_ekf < 0.50) && !(has_move_hold_ && (t_ < move_hold_until_));
    if (vel_ok && lat_m > 0.068 && std::abs(daz_c) > 0.015 && lat_m < r_hi * 1.30) {
      const double face_opt = tools::limit_rad(obs_yaw_use - center_yaw_pred);
      if (daz_c * face_opt > 0.0 && std::abs(face_opt) > 18.0 / 57.3) {
        const double face_raw = tools::limit_rad(armor.yaw_raw - center_yaw_pred);
        const bool raw_valid = std::isfinite(armor.yaw_raw) && (daz_c * face_raw < 0.0) &&
                               (std::abs(face_raw) > 8.0 / 57.3) &&
                               (std::abs(face_raw) < 78.0 / 57.3) &&
                               (std::abs(tools::limit_rad(obs_yaw_use - armor.yaw_raw)) > 25.0 / 57.3);
        if (raw_valid) {
          obs_yaw_use = armor.yaw_raw;
          convex_ang_var_mult = 1.5;
        } else if (ema_az_abs_ < 0.012) {
          convex_double_flip = true;
          convex_ang_var_mult = 20.0;
        }
      }
    }
  }

  // 取前3个distance最小的装甲板
  int search_count = std::min(3, static_cast<int>(xyza_i_list.size()));
  for (int i = 0; i < search_count; i++) {
    const auto & xyza = xyza_i_list[i].first;
    Eigen::Vector3d ypd = tools::xyz2ypd(xyza.head(3));
    double angle_error;
    if (use_2d_huber) {
      const double az_sig = 0.042 / pred_d_c + 0.004;
      const double az_e = std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0])) / az_sig;
      const double el_e = std::abs(tools::limit_rad(armor.ypd_in_world[1] - ypd[1])) / 0.025;
      const double ang_e =
        convex_double_flip
          ? 0.0
          : (std::min(std::abs(tools::limit_rad(obs_yaw_use - xyza[3])), ang_cap) / 0.45);
      const double face_pen =
        (std::abs(tools::limit_rad(xyza[3] - center_yaw_pred)) > 1.35) ? 5.0 : 0.0;
      angle_error = az_e + 0.5 * el_e + ang_e + face_pen;
    } else {
      angle_error = std::abs(tools::limit_rad(obs_yaw_use - xyza[3])) +
                    std::abs(tools::limit_rad(armor.ypd_in_world[0] - ypd[0]));
    }

    if (std::abs(angle_error) < std::abs(min_angle_error)) {
      id = xyza_i_list[i].second;
      min_angle_error = angle_error;
    }
  }

  if (id != 0) jumped = true;

  if (id != last_id) {
    is_switch_ = true;
  } else {
    is_switch_ = false;
  }

  if (is_switch_) switch_count_++;

  last_id = id;
  seen_armor_ids_ |= (1U << static_cast<unsigned>(id));
  update_count_++;

  update_ypda(armor, id, obs_yaw_use, convex_ang_var_mult);
}

void Target::update_ypda(
  const Armor & armor, int id, double obs_yaw_use, double angle_var_mult)
{
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
  // Eigen::VectorXd R_dig{{4e-3, 4e-3, 1, 9e-2}};
  auto center_yaw = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  auto delta_angle = tools::limit_rad(obs_yaw_use - center_yaw);
  const double abs_face = std::abs(delta_angle);
  // 保留宽视场方位角 (yaw_var=4e-3) 给 EKF 提供完整弧度约束 w/r；
  // 仅在大斜角 (>28°) 时温和降权俯仰与深度，既抑制轮罩遮挡跳变又不削弱斜板对 w/r 的回拉约束。
  const double ob_excess = std::max(0.0, abs_face - 28.0 / 57.3);
  const double ob_sq = ob_excess * ob_excess;
  // 高度信任无深度误差的 2D 方位角 yaw_var=1.5e-3；放宽深度方差 2x 降低 PnP 深度噪声对真矩形半径收敛的拉扯
  double yaw_var = 1.5e-3;
  double pitch_var = 4e-3 * (1.0 + 4.0 * ob_sq);
  double dist_var = (std::log(abs_face + 1.0) + 0.30) * (1.0 + 10.0 * ob_sq) * 2.0;
  double angle_var =
    (std::log(std::abs(armor.ypd_in_world[2]) + 1.0) / 200.0 + 0.20) * angle_var_mult;
  // 稳定旋转期间：
  // 1) 若 PnP optimize_yaw 发生平面镜像翻转（观测板面角残差 >25°），将角观测方差降权 25x；
  // 2) 对称防护：斜视/缩小框导致的偏远 PnP（obs_d > pred_front_d + 0.30m）强制降权 40x，
  //    彻底消除此前仅降权近缩帧引起的 ekf_d 单向拉远棘轮；正面近距板(|face|<=22°)永不误降权。
  const double pred_angle = tools::limit_rad(ekf_.x[6] + id * 2 * CV_PI / armor_num_);
  const double angle_res = std::abs(tools::limit_rad(obs_yaw_use - pred_angle));
  const double r_avg = std::clamp(ekf_.x[8] + 0.5 * ekf_.x[9], 0.175, 0.38);
  const double pred_front_d =
    std::max(0.4, std::hypot(ekf_.x[0], ekf_.x[2], ekf_.x[4]) - r_avg);
  if (convergened() && std::abs(ekf_.x[7]) > 0.8) {
    if (rev_angle_unlock_rem_ > 0) {
      rev_angle_unlock_rem_--;
    } else if (angle_res > 25.0 / 57.3) {
      angle_var *= 25.0;
    }
    if (armor.ypd_in_world[2] > pred_front_d + 0.30) {
      dist_var *= 40.0;
      if (abs_face > 22.0 / 57.3) angle_var *= 6.0;
    } else if (armor.ypd_in_world[2] < pred_front_d - 0.45 && abs_face > 22.0 / 57.3) {
      dist_var *= 8.0;
      angle_var *= 10.0;
    }
  }
  const double dz_az =
    tools::limit_rad(armor.ypd_in_world[0] - tools::xyz2ypd(h_armor_xyz(ekf_.x, id))[0]);
  if (name != ArmorName::outpost && name != ArmorName::base) {
    // 纯 2D obs_az 静止圆锥机动检测器：不依赖易翻转的 obs_yaw，也不改动 yaw_var=1.5e-3
    if (!obs_hist_.empty() && tools::delta_time(t_, obs_hist_.back().stamp) < -0.5) {
      obs_hist_.clear();
    }
    const bool d_ok =
      (abs_face < 38.0 / 57.3) && (std::abs(armor.ypd_in_world[2] - pred_front_d) < 0.40);
    obs_hist_.push_back(
      {t_, armor.ypd_in_world[0], armor.ypd_in_world[2] + r_avg * std::cos(abs_face), d_ok});
    while (!obs_hist_.empty() && tools::delta_time(t_, obs_hist_.front().stamp) > 0.50) {
      obs_hist_.erase(obs_hist_.begin());
    }
    if (obs_hist_.size() >= 8) {
      double min_r = 1e9;
      double max_r = -1e9;
      for (const auto & oh : obs_hist_) {
        const double rel = tools::limit_rad(oh.az - armor.ypd_in_world[0]);
        min_r = std::min(min_r, rel);
        max_r = std::max(max_r, rel);
      }
      const double az_span = max_r - min_r;
      double az_mid_rec = 0.0;
      std::vector<double> d_rec;
      std::vector<double> d_old;
      d_rec.reserve(3);
      d_old.reserve(3);
      for (std::size_t k = obs_hist_.size() - 3; k < obs_hist_.size(); ++k) {
        az_mid_rec += tools::limit_rad(obs_hist_[k].az - armor.ypd_in_world[0]);
      }
      az_mid_rec /= 3.0;
      for (std::size_t k = obs_hist_.size(); k > 0 && d_rec.size() < 3; --k) {
        if (obs_hist_[k - 1].d_ok && tools::delta_time(t_, obs_hist_[k - 1].stamp) < 0.20) {
          d_rec.push_back(obs_hist_[k - 1].d);
        }
      }
      double az_mid_old = 0.0;
      int n_old = 0;
      for (std::size_t k = 0; k < obs_hist_.size() && n_old < 3; ++k) {
        if (tools::delta_time(t_, obs_hist_[k].stamp) >= 0.24) {
          az_mid_old += tools::limit_rad(obs_hist_[k].az - armor.ypd_in_world[0]);
          n_old++;
        }
      }
      for (std::size_t k = 0; k < obs_hist_.size() && d_old.size() < 3; ++k) {
        if (obs_hist_[k].d_ok && tools::delta_time(t_, obs_hist_[k].stamp) >= 0.24) {
          d_old.push_back(obs_hist_[k].d);
        }
      }
      if (n_old == 3) {
        az_mid_old /= 3.0;
        const double pred_dc = std::max(0.6, std::hypot(ekf_.x[0], ekf_.x[2]));
        const double rmax_c = std::clamp(std::max(ekf_.x[8], ekf_.x[8] + ekf_.x[9]), 0.24, 0.35);
        const double cone_span = 2.05 * (rmax_c / pred_dc) + 0.018;
        bool d_jump = false;
        if (d_rec.size() == 3 && d_old.size() == 3) {
          std::sort(d_rec.begin(), d_rec.end());
          std::sort(d_old.begin(), d_old.end());
          d_jump = (std::abs(d_rec[1] - d_old[1]) > 0.60);
        }
        const bool outside_cone =
          (az_span > cone_span && std::abs(az_mid_rec - az_mid_old) > 0.024) || d_jump;
        if (outside_cone) {
          move_hold_until_ = t_ + std::chrono::milliseconds(1100);
          has_move_hold_ = true;
        }
      }
    }
    ema_az_abs_ = 0.60 * ema_az_abs_ + 0.40 * std::min(std::abs(dz_az), 0.05);
  }
  Eigen::VectorXd R_dig{{yaw_var, pitch_var, dist_var, angle_var}};

  //测量过程噪声偏差的方差
  Eigen::MatrixXd R = R_dig.asDiagonal();

  // 定义非线性转换函数h: x -> z
  auto h = [&](const Eigen::VectorXd & x) -> Eigen::Vector4d {
    Eigen::VectorXd xyz = h_armor_xyz(x, id);
    Eigen::VectorXd ypd = tools::xyz2ypd(xyz);
    auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
    return {ypd[0], ypd[1], ypd[2], angle};
  };

  // 防止夹角求差出现异常值
  auto z_subtract = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) -> Eigen::VectorXd {
    Eigen::VectorXd c = a - b;
    c[0] = tools::limit_rad(c[0]);
    c[1] = tools::limit_rad(c[1]);
    c[3] = tools::limit_rad(c[3]);
    return c;
  };

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  Eigen::VectorXd z{{ypd[0], ypd[1], ypd[2], obs_yaw_use}};  //获得观测量

  ekf_.update(z, H, R, h, z_subtract);

  // 前哨站转速错符号自动恢复
  if (name == ArmorName::outpost && update_count_ >= 28) {
    if (std::abs(dz_az) > 1.6 / 57.3) {
      outpost_bad_streak_++;
    } else if (std::abs(dz_az) < 0.7 / 57.3) {
      outpost_bad_streak_ = std::max(0, outpost_bad_streak_ - 1);
    }
    if (outpost_bad_streak_ >= 4) {
      ekf_.x[7] = -ekf_.x[7];
      ekf_.P(6, 6) = 0.5;
      ekf_.P(7, 7) = 16.0;
      outpost_bad_streak_ = 0;
    }
  }

  // 物理尺寸限幅：兼顾实车真矩形靶 [0.232, 0.325] (差值 9.3cm) 与内嵌错层底盘（27sentry_v2 短轴 0.196m），
  // 放宽 r_min=0.175 避免短轴 0.196m 贴边单向偏高，解锁 r_max=0.38、l_clamp=±0.12。
  if (name != ArmorName::outpost && name != ArmorName::base) {
    ekf_.x[8] = std::clamp(ekf_.x[8], 0.175, 0.38);
    ekf_.x[9] = std::clamp(ekf_.x[9], -0.12, 0.12);
    ekf_.x[10] = std::clamp(ekf_.x[10], -0.10, 0.10);
    if (ekf_.x[8] + ekf_.x[9] < 0.175) ekf_.x[9] = 0.175 - ekf_.x[8];
    if (ekf_.x[8] + ekf_.x[9] > 0.38) ekf_.x[9] = 0.38 - ekf_.x[8];
  }
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;

  for (int i = 0; i < armor_num_; i++) {
    auto angle = tools::limit_rad(ekf_.x[6] + i * 2 * CV_PI / armor_num_);
    Eigen::Vector3d xyz = h_armor_xyz(ekf_.x, i);
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], angle});
  }
  return _armor_xyza_list;
}

bool Target::diverged() const
{
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;
  bool seen_multiple = seen_armor_ids_ != 0U && (seen_armor_ids_ & (seen_armor_ids_ - 1U)) != 0U;
  bool check_opposite = armor_num_ != 4 || seen_multiple;
  auto l_ok = !check_opposite || (ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5);

  if (r_ok && l_ok) return false;

  tools::logger()->debug("[Target] r={:.3f}, l={:.3f}", ekf_.x[8], ekf_.x[9]);
  return true;
}

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  //前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 10 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}

// 计算出装甲板中心的坐标（考虑长短轴）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto armor_x = x[0] - r * std::cos(angle);
  auto armor_y = x[2] - r * std::sin(angle);
  auto armor_z = (use_l_h) ? x[4] + x[10] : x[4];

  return {armor_x, armor_y, armor_z};
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  auto angle = tools::limit_rad(x[6] + id * 2 * CV_PI / armor_num_);
  auto use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);

  auto r = (use_l_h) ? x[8] + x[9] : x[8];
  auto dx_da = r * std::sin(angle);
  auto dy_da = -r * std::cos(angle);

  auto dx_dr = -std::cos(angle);
  auto dy_dr = -std::sin(angle);
  auto dx_dl = (use_l_h) ? -std::cos(angle) : 0.0;
  auto dy_dl = (use_l_h) ? -std::sin(angle) : 0.0;

  auto dz_dh = (use_l_h) ? 1.0 : 0.0;

  // clang-format off
  Eigen::MatrixXd H_armor_xyza{
    {1, 0, 0, 0, 0, 0, dx_da, 0, dx_dr, dx_dl,     0},
    {0, 0, 1, 0, 0, 0, dy_da, 0, dy_dr, dy_dl,     0},
    {0, 0, 0, 0, 1, 0,     0, 0,     0,     0, dz_dh},
    {0, 0, 0, 0, 0, 0,     1, 0,     0,     0,     0}
  };
  // clang-format on

  Eigen::VectorXd armor_xyz = h_armor_xyz(x, id);
  Eigen::MatrixXd H_armor_ypd = tools::xyz2ypd_jacobian(armor_xyz);
  // clang-format off
  Eigen::MatrixXd H_armor_ypda{
    {H_armor_ypd(0, 0), H_armor_ypd(0, 1), H_armor_ypd(0, 2), 0},
    {H_armor_ypd(1, 0), H_armor_ypd(1, 1), H_armor_ypd(1, 2), 0},
    {H_armor_ypd(2, 0), H_armor_ypd(2, 1), H_armor_ypd(2, 2), 0},
    {                0,                 0,                 0, 1}
  };
  // clang-format on

  return H_armor_ypda * H_armor_xyza;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim

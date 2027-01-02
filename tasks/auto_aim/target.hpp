#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#include "armor.hpp"
#include "tools/extended_kalman_filter.hpp"

namespace auto_aim
{

class Target
{
public:
  ArmorName name;
  ArmorType armor_type;
  ArmorPriority priority;
  bool jumped;
  int last_id;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  void update(const Armor & armor);
  // 仅用于规划副本：平滑收缩不可信的微小速度，避免静止目标外推漂移
  void damp_planning_velocity(
    double linear_deadband, double linear_full_speed, double angular_deadband,
    double angular_full_speed);

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

  void set_occlusion_boost(bool enable) { occlusion_boost_ = enable; }
  int update_count() const { return update_count_; }

private:
  int armor_num_;
  int switch_count_;
  int update_count_;
  unsigned int seen_armor_ids_ = 0U;

  bool is_switch_, is_converged_;

  tools::ExtendedKalmanFilter ekf_;
  std::chrono::steady_clock::time_point t_;

  struct ObsHistEntry
  {
    std::chrono::steady_clock::time_point stamp;
    double az;
    double d;
    bool d_ok = false;
  };
  std::vector<ObsHistEntry> obs_hist_;
  std::chrono::steady_clock::time_point move_hold_until_{};
  bool has_move_hold_ = false;
  double ema_az_abs_ = 0.0;
  int outpost_bad_streak_ = 0;
  bool occlusion_boost_ = false;
  // 2D 前板方位角速度符号反转破锁（打破四重对称转子突变反转/启转异号频闪锁死）
  std::chrono::steady_clock::time_point rev_prev_t_{};
  bool has_rev_prev_ = false;
  double rev_prev_daz_ = 0.0;
  double rev_ema_lat_vel_ = 0.0;
  int rev_opp_streak_ = 0;
  std::chrono::steady_clock::time_point rev_cooldown_until_{};
  bool has_rev_cooldown_ = false;
  int rev_angle_unlock_rem_ = 0;

  void update_ypda(
    const Armor & armor, int id, double obs_yaw_use, double angle_var_mult);  // yaw pitch distance angle

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP

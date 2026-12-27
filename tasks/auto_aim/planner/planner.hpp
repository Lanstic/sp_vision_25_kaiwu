#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <list>
#include <mutex>
#include <optional>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
// MPC离散周期为10ms；模型预测2s，发送半时域（未来0.5s）的规划状态
constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

// Planner对遥测弹速的唯一规范化规则：范围外改为22m/s，NaN不满足比较条件而保持原样。
// 调试遥测也调用本函数，确保日志记录的是实际传入Planner的有效弹速而不是原始遥测值。
inline double normalize_bullet_speed(double bullet_speed)
{
  return (bullet_speed < 10 || bullet_speed > 25) ? 22.0 : bullet_speed;
}

struct Plan
{
  // false表示释放云台；true表示本帧允许上位机接管云台
  bool control;
  // Planner内部开火候选；主入口还会叠加真实云台误差和稳定时间门控
  bool fire;
  // 弹道与飞行时间预测得到的理想命中角，单位rad
  float target_yaw;
  float target_pitch;
  // 经MPC求解并限幅后实际下发的云台角，单位rad
  float yaw;
  // 规划角速度/角加速度：当前0x5A只发角度，这些字段主要用于调试和后续前馈扩展
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  // 自瞄跟踪目标时请求下位机开启摩擦轮，搜索或丢失目标时保持关闭
  bool fric_on;
};

class Planner
{
public:
  Planner(const std::string & config_path);
  ~Planner();
  Planner(const Planner &) = delete;
  Planner & operator=(const Planner &) = delete;

  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);

  // 当前预测装甲板的云台系位置与朝向，供调试重投影使用：[x,y,z,yaw]。
  // 规划线程写、相机线程读，必须经互斥保护按值取快照
  Eigen::Vector4d debug_xyza() const;

private:
  // 固定Yaw/Pitch安装或经验偏置，内部换算为rad
  double yaw_offset_;
  double pitch_offset_;
  // 相机在枪口上方的垂直距离，单位m；按atan(m/距离)抬高相机，使目标落在画面偏下
  double camera_muzzle_vertical_offset_;
  // MPC内部参考误差阈值，单位rad；不是实测云台误差
  double fire_thresh_;
  // 自主开火总开关，同时控制是否请求预转摩擦轮
  bool auto_fire_;
  // 按目标角速度切换延迟时间的阈值和两档延迟，单位rad/s、s
  double low_speed_delay_time_, high_speed_delay_time_, decision_speed_;
  // EKF线性速度与角速度的规划副本阻尼区间，分别对应m/s和rad/s
  double prediction_linear_deadband_;
  double prediction_linear_full_speed_;
  double prediction_angular_deadband_;
  double prediction_angular_full_speed_;
  // -1表示尚未锁板；非负值表示当前持续使用的装甲板序号
  int locked_armor_id_ = -1;

  TinySolver * yaw_solver_ = nullptr;
  TinySolver * pitch_solver_ = nullptr;
  mutable std::mutex debug_mutex_;
  Eigen::Vector4d debug_xyza_{Eigen::Vector4d::Zero()};

  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);

  int armor_id(const Target & target);
  Eigen::Vector4d armor_xyza(const Target & target, int id) const;
  Eigen::Matrix<double, 2, 1> aim(const Target & target, int id, double bullet_speed);
  Trajectory get_trajectory(Target & target, int id, double yaw0, double bullet_speed);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP

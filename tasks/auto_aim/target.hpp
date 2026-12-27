#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <cstdint>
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
  // 目标类别来自装甲板分类结果，同时决定优先级、装甲板数量和半径模型
  ArmorName name;
  ArmorType armor_type;
  ArmorPriority priority;
  // 调试标记：本轮是否发生过装甲板跳变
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
  // 最近一次以相机时间构造或 predict(t) 的时间；tracker.track(..., t) 返回的目标携带该帧采集时间
  std::chrono::steady_clock::time_point frame_time() const { return t_; }
  // 按固定装甲板相位枚举当前旋转车的全部候选装甲板，每项为[x,y,z,angle]
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  // 半径/对面半径超出物理范围时认为滤波器发散
  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

private:
  // 装甲板数量：普通步兵/英雄4块，平衡步兵2块，前哨站/基地3块
  int armor_num_;
  // 观测切换次数和观测累计次数，用于收敛与初始化判断
  int switch_count_;
  int update_count_;

  bool is_switch_, is_converged_;
  // 记录当前目标实际匹配过的装甲板编号，用于判断对面半径是否已经可观测
  std::uint32_t seen_armor_ids_ = 0;

  tools::ExtendedKalmanFilter ekf_;
  // 最近一次预测/观测对应的相机时间
  std::chrono::steady_clock::time_point t_;

  // 将装甲板观测转换为[yaw,pitch,distance,armor_angle]，单位为rad/rad/m/rad
  void update_ypda(const Armor & armor, int id);  // yaw pitch distance angle

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP

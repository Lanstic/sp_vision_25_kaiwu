#ifndef AUTO_AIM__SEARCHER_HPP
#define AUTO_AIM__SEARCHER_HPP

#include <chrono>

#include "planner/planner.hpp"

namespace auto_aim
{
class Searcher
{
public:
  // 目标有效时记录最后瞄准姿态，并重置搜索过程
  void observe_target(const Plan & plan, std::chrono::steady_clock::time_point now);
  // 目标丢失后先保持，进入实测可达俯仰带，再匀速连续完成上下起伏的 W 型搜索
  Plan search(std::chrono::steady_clock::time_point now, double current_yaw, double current_pitch);

private:
  bool searching_ = false;
  bool has_missing_since_ = false;

  double base_yaw_ = 0.0;
  double search_pitch_start_ = 0.0;
  double search_pitch_high_ = 0.0;

  std::chrono::steady_clock::time_point missing_since_{};
  std::chrono::steady_clock::time_point search_start_{};
};
}  // namespace auto_aim

#endif  // AUTO_AIM__SEARCHER_HPP

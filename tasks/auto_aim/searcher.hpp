#ifndef AUTO_AIM__SEARCHER_HPP
#define AUTO_AIM__SEARCHER_HPP

#include <chrono>
#include <string>

#include "planner/planner.hpp"

namespace auto_aim
{
class Searcher
{
public:
  // 从YAML读取search_delay_s；默认等待2s，给旋转目标换到下一块装甲板留时间
  explicit Searcher(const std::string & config_path);
  Searcher() = default;

  // 目标有效时记录最后瞄准姿态，并重置搜索过程
  void observe_target(const Plan & plan, std::chrono::steady_clock::time_point now);
  // 目标丢失后先保持，再以实测姿态为中心做正弦上下摆动并匀速转满一圈
  Plan search(std::chrono::steady_clock::time_point now, double current_yaw, double current_pitch);

private:
  bool searching_ = false;
  bool has_missing_since_ = false;

  double base_yaw_ = 0.0;
  double base_pitch_ = 0.0;
  double search_delay_s_ = 2.0;

  std::chrono::steady_clock::time_point missing_since_{};
  std::chrono::steady_clock::time_point search_start_{};
};
}  // namespace auto_aim

#endif  // AUTO_AIM__SEARCHER_HPP

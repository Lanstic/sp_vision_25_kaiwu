#ifndef AUTO_AIM__SEARCHER_HPP
#define AUTO_AIM__SEARCHER_HPP

#include <chrono>
#include <string>

#include "planner/planner.hpp"

namespace auto_aim
{
// IDLE: 尚未进入丢失流程；HOLD: 已丢失但在search_delay_s内保持；SEARCH: 正在整圈+正弦搜索
enum class SearcherPhase
{
  IDLE,
  HOLD,
  SEARCH
};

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
  // 清空丢失/保持/搜索进度但保留配置的等待时间；供断流、无有效IMU或未使能时复位
  void reset();
  SearcherPhase phase() const;

private:
  bool searching_ = false;
  bool has_missing_since_ = false;
  // 本次目标丢失是否已经进入search流程（observe_target成功跟踪或reset后为false）
  bool in_missing_flow_ = false;

  double base_yaw_ = 0.0;
  double base_pitch_ = 0.0;
  double search_delay_s_ = 2.0;

  std::chrono::steady_clock::time_point missing_since_{};
  std::chrono::steady_clock::time_point search_start_{};
};
}  // namespace auto_aim

#endif  // AUTO_AIM__SEARCHER_HPP

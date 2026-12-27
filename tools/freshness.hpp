#ifndef TOOLS__FRESHNESS_HPP
#define TOOLS__FRESHNESS_HPP

#include <chrono>
#include <cmath>

namespace tools
{
struct SensorFreshness
{
  // 仅当存在时间戳、单调钟没有倒退、年龄不超过正值超时阈值时为 true
  bool fresh = false;
  // 缺失时间戳为 -1；时钟倒退时为负值，便于日志发现异常
  double age_ms = -1.0;
};

inline double valid_timeout_or(double configured, double fallback)
{
  return (std::isfinite(configured) && configured > 0.0) ? configured : fallback;
}

inline SensorFreshness input_freshness(
  bool has_stamp, std::chrono::steady_clock::time_point stamp,
  std::chrono::steady_clock::time_point now, double timeout_s)
{
  if (!has_stamp) return {false, -1.0};

  const double age_ms =
    std::chrono::duration<double, std::milli>(now - stamp).count();
  const bool fresh = std::isfinite(timeout_s) && timeout_s > 0.0 && age_ms >= 0.0 &&
                     age_ms <= timeout_s * 1000.0;
  return {fresh, age_ms};
}

}  // namespace tools

#endif  // TOOLS__FRESHNESS_HPP
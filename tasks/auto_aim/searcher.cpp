#include "searcher.hpp"

#include <algorithm>
#include <cmath>

#include "tools/math_tools.hpp"

namespace auto_aim
{
namespace
{
constexpr double SEARCH_DELAY_S = 0.4;
constexpr double ENTRY_DURATION_S = 0.6;
constexpr double REVOLUTION_DURATION_S = 8.0;
// 世界坐标 pitch 向上为负：先把镜头带入固定可见的上仰带，再在整圈内上下摆动
constexpr double SEARCH_PITCH_HIGH_MIN_RAD = -0.45;
constexpr double SEARCH_PITCH_HIGH_MAX_RAD = -0.25;
// 高点到低点的俯仰差约17°，避免沿用丢失目标前的低头姿态导致一直贴低处
constexpr double PITCH_SWEEP_RAD = 17.0 / 57.3;

Plan hold_plan(double yaw, double pitch)
{
  Plan plan{};
  plan.control = true;
  plan.fire = false;
  plan.fric_on = false;
  plan.target_yaw = plan.yaw = static_cast<float>(tools::limit_rad(yaw));
  plan.target_pitch = plan.pitch = static_cast<float>(pitch);
  return plan;
}

double smoothstep(double value)
{
  const double clamped = std::clamp(value, 0.0, 1.0);
  return clamped * clamped * (3.0 - 2.0 * clamped);
}
}  // namespace

void Searcher::observe_target(const Plan & plan, std::chrono::steady_clock::time_point now)
{
  if (!plan.control) return;

  searching_ = false;
  has_missing_since_ = true;
  missing_since_ = now;
  base_yaw_ = plan.yaw;
}

Plan Searcher::search(
  std::chrono::steady_clock::time_point now, double current_yaw, double current_pitch)
{
  if (!has_missing_since_) {
    has_missing_since_ = true;
    missing_since_ = now;
  }

  const double missing_time = tools::delta_time(now, missing_since_);
  if (!searching_ && missing_time < SEARCH_DELAY_S) {
    return hold_plan(current_yaw, current_pitch);
  }

  if (!searching_) {
    searching_ = true;
    search_start_ = now;
    // 每次搜索都从实测姿态起步，避免目标丢失前规划值与实际云台存在差值时出现跳变
    base_yaw_ = current_yaw;
    search_pitch_start_ = current_pitch;
    // 若当前已处正常上仰区则保持该高度；若正低头则强制进入上仰带，保证搜索时看得到上下变化
    search_pitch_high_ = std::clamp(
      current_pitch, SEARCH_PITCH_HIGH_MIN_RAD, SEARCH_PITCH_HIGH_MAX_RAD);
  }

  const double elapsed = tools::delta_time(now, search_start_);
  double search_yaw = base_yaw_;
  double search_pitch = search_pitch_start_;

  if (elapsed < ENTRY_DURATION_S) {
    // 先保持 yaw 不动，平滑抬头到 W 的起始高位
    const double entry_ratio = smoothstep(elapsed / ENTRY_DURATION_S);
    search_pitch =
      search_pitch_start_ + entry_ratio * (search_pitch_high_ - search_pitch_start_);
  } else {
    const double rotate_elapsed = elapsed - ENTRY_DURATION_S;
    const double revolutions = std::floor(rotate_elapsed / REVOLUTION_DURATION_S);
    const double phase = std::fmod(rotate_elapsed, REVOLUTION_DURATION_S) /
                         REVOLUTION_DURATION_S;

    // 余弦整周轨迹让每圈首尾角速度连续；最大角速度约1.23 rad/s，低于下位机3 rad/s限速
    const double yaw_progress = 0.5 * (1.0 - std::cos(CV_PI * phase));
    search_yaw = base_yaw_ + 2.0 * CV_PI * (revolutions + yaw_progress);

    // 一圈内完成“高-低-高-低-高”两次上下摆动，形成完整 W 型扫描
    const double pitch_progress = 0.5 * (1.0 - std::cos(4.0 * CV_PI * phase));
    search_pitch = search_pitch_high_ + PITCH_SWEEP_RAD * pitch_progress;
  }

  Plan plan{};
  plan.control = true;
  plan.fire = false;
  plan.fric_on = false;
  plan.target_yaw = plan.yaw = static_cast<float>(tools::limit_rad(search_yaw));
  plan.target_pitch = plan.pitch =
    static_cast<float>(std::clamp(search_pitch, -1.2, 1.2));
  return plan;
}
}  // namespace auto_aim

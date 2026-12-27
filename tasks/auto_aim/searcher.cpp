#include "searcher.hpp"

#include <algorithm>
#include <cmath>

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace auto_aim
{
namespace
{
constexpr double REVOLUTION_DURATION_S = 4.0;
// 以搜索起点实测pitch为中心做标准正弦摆动，避免绝对方向/限位假设导致整段贴边
constexpr double PITCH_SINE_PERIOD_S = 2.0;
constexpr double PITCH_SINE_AMPLITUDE_RAD = 25.0 / 57.3;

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

}  // namespace

Searcher::Searcher(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  if (yaml["search_delay_s"]) {
    search_delay_s_ = std::max(0.0, yaml["search_delay_s"].as<double>());
  }
}

void Searcher::reset()
{
  searching_ = false;
  has_missing_since_ = false;
  in_missing_flow_ = false;
  base_yaw_ = 0.0;
  base_pitch_ = 0.0;
  missing_since_ = {};
  search_start_ = {};
}

SearcherPhase Searcher::phase() const
{
  if (searching_) return SearcherPhase::SEARCH;
  if (!in_missing_flow_) return SearcherPhase::IDLE;
  return SearcherPhase::HOLD;
}

void Searcher::observe_target(const Plan & plan, std::chrono::steady_clock::time_point now)
{
  if (!plan.control) return;

  searching_ = false;
  in_missing_flow_ = false;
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
  in_missing_flow_ = true;
  if (!searching_ && missing_time < search_delay_s_) {
    return hold_plan(current_yaw, current_pitch);
  }

  if (!searching_) {
    searching_ = true;
    search_start_ = now;
    // yaw以当前方位为整圈起点，pitch以当前实测高度为对称正弦中心
    base_yaw_ = current_yaw;
    base_pitch_ = current_pitch;
  }

  const double elapsed = tools::delta_time(now, search_start_);
  const double revolutions = std::floor(elapsed / REVOLUTION_DURATION_S);
  const double phase = std::fmod(elapsed, REVOLUTION_DURATION_S) / REVOLUTION_DURATION_S;

  // yaw匀速连续整圈，方向与底盘小陀螺正方向相反；pitch使用标准正弦，
  // 4s恰好完成两个2s周期且圈间导数连续
  const double search_yaw = base_yaw_ - 2.0 * CV_PI * (revolutions + phase);
  const double search_pitch =
    base_pitch_ + PITCH_SINE_AMPLITUDE_RAD *
                    std::sin(2.0 * CV_PI * elapsed / PITCH_SINE_PERIOD_S);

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

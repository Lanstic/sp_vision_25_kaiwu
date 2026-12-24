#include <algorithm>
#include <chrono>
#include <cmath>

#include "tasks/auto_aim/searcher.hpp"
#include "tools/math_tools.hpp"

namespace
{
#define CHECK(condition)      \
  do {                        \
    if (!(condition)) {       \
      return 1;               \
    }                         \
  } while (false)

double unwrap_delta(double from, double to)
{
  return tools::limit_rad(to - from);
}
}  // namespace

int main()
{
  using namespace std::chrono_literals;

  auto_aim::Searcher searcher;
  const auto start = std::chrono::steady_clock::time_point{} + 10s;
  auto_aim::Plan target_plan{};
  target_plan.control = true;
  target_plan.fire = true;
  target_plan.yaw = target_plan.target_yaw = 0.35F;
  target_plan.pitch = target_plan.target_pitch = 0.22F;
  searcher.observe_target(target_plan, start);

  // 丢失后前0.4s保持当前实测姿态，不沿用过期规划值或请求开火
  auto hold = searcher.search(start + 200ms, -0.10, 0.14);
  CHECK(hold.control);
  CHECK(!hold.fire);
  CHECK(std::abs(hold.yaw + 0.10F) < 1e-5F);
  CHECK(std::abs(hold.pitch - 0.14F) < 1e-5F);

  // 0.4s后先只抬到可达高位，yaw保持搜索起点不动
  const auto entry_start = start + 400ms;
  auto entry_start_plan = searcher.search(entry_start, -0.10, 0.30);
  CHECK(entry_start_plan.control);
  CHECK(std::abs(entry_start_plan.yaw + 0.10F) < 1e-5F);
  auto entry_mid = searcher.search(entry_start + 300ms, 42.0, 42.0);
  const auto entry_end_time = entry_start + 600ms;
  auto entry_end = searcher.search(entry_end_time, 42.0, 42.0);
  CHECK(!entry_mid.fire);
  CHECK(!entry_mid.fric_on);
  CHECK(std::abs(entry_mid.yaw + 0.10F) < 1e-5F);
  CHECK(entry_mid.pitch < 0.30F);
  CHECK(entry_end.pitch < entry_mid.pitch);

  // 整整5s应展开一周，极值为高-低-高-低-高，且全程无开火请求
  auto previous = entry_end;
  double unwrapped_yaw = entry_end.yaw;
  double min_pitch = entry_end.pitch;
  double max_pitch = entry_end.pitch;
  double max_yaw_step = 0.0;
  double pitch_at_quarter = 0.0;
  for (int i = 1; i <= 500; ++i) {
    const auto now = entry_end_time + std::chrono::milliseconds(10 * i);
    auto plan = searcher.search(now, 0.0, 0.0);
    const double yaw_step = unwrap_delta(previous.yaw, plan.yaw);
    CHECK(yaw_step >= -1e-4);
    max_yaw_step = std::max(max_yaw_step, std::abs(yaw_step));
    unwrapped_yaw += yaw_step;
    min_pitch = std::min(min_pitch, static_cast<double>(plan.pitch));
    max_pitch = std::max(max_pitch, static_cast<double>(plan.pitch));
    if (i == 125) pitch_at_quarter = plan.pitch;
    CHECK(!plan.fire);
    CHECK(!plan.fric_on);
    previous = plan;
  }

  CHECK(std::abs(unwrapped_yaw - entry_end.yaw - 2.0 * CV_PI) < 0.03);
  CHECK(max_yaw_step < 0.02);
  CHECK(pitch_at_quarter > entry_end.pitch + 0.16);
  CHECK(max_pitch - min_pitch > 0.17);

  // 连续下一圈保持同一朝向继续转，不发生2pi回跳
  auto next_cycle = searcher.search(entry_end_time + 5010ms, 0.0, 0.0);
  const double boundary_step = unwrap_delta(previous.yaw, next_cycle.yaw);
  CHECK(boundary_step >= -1e-4 && boundary_step < 0.02);
  CHECK(next_cycle.control && !next_cycle.fire && !next_cycle.fric_on);

  return 0;
}

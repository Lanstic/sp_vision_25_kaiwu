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

  // 丢失后前2s保持当前实测姿态，不沿用过期规划值或请求开火
  auto hold = searcher.search(start + 200ms, -0.10, 0.14);
  CHECK(hold.control);
  CHECK(!hold.fire);
  CHECK(std::abs(hold.yaw + 0.10F) < 1e-5F);
  CHECK(std::abs(hold.pitch - 0.14F) < 1e-5F);
  auto late_hold = searcher.search(start + 1500ms, -0.10, 0.14);
  CHECK(late_hold.control);
  CHECK(std::abs(late_hold.yaw + 0.10F) < 1e-5F);
  CHECK(std::abs(late_hold.pitch - 0.14F) < 1e-5F);

  // 2s后从当前实测姿态开始正弦摆动与匀速整圈，不再依赖绝对俯仰方向假设
  const auto scan_start = start + 2000ms;
  auto scan_start_plan = searcher.search(scan_start, -0.10, 0.30);
  CHECK(scan_start_plan.control);
  CHECK(!scan_start_plan.fire);
  CHECK(!scan_start_plan.fric_on);
  CHECK(std::abs(scan_start_plan.yaw + 0.10F) < 1e-5F);
  CHECK(std::abs(scan_start_plan.pitch - 0.30F) < 1e-5F);

  // 整整4s反向展开一周并完成两个2s正弦周期，全程无开火请求
  auto previous = scan_start_plan;
  double unwrapped_yaw = scan_start_plan.yaw;
  double min_pitch = scan_start_plan.pitch;
  double max_pitch = scan_start_plan.pitch;
  double max_yaw_step = 0.0;
  double pitch_at_quarter = 0.0;
  for (int i = 1; i <= 400; ++i) {
    const auto now = scan_start + std::chrono::milliseconds(10 * i);
    auto plan = searcher.search(now, 0.0, 0.0);
    const double yaw_step = unwrap_delta(previous.yaw, plan.yaw);
    CHECK(yaw_step <= 1e-4);
    max_yaw_step = std::max(max_yaw_step, std::abs(yaw_step));
    unwrapped_yaw += yaw_step;
    min_pitch = std::min(min_pitch, static_cast<double>(plan.pitch));
    max_pitch = std::max(max_pitch, static_cast<double>(plan.pitch));
    if (i == 50) pitch_at_quarter = plan.pitch;
    CHECK(!plan.fire);
    CHECK(!plan.fric_on);
    previous = plan;
  }

  CHECK(std::abs(unwrapped_yaw - scan_start_plan.yaw + 2.0 * CV_PI) < 0.03);
  CHECK(max_yaw_step < 0.02);
  CHECK(pitch_at_quarter > scan_start_plan.pitch + 0.40);
  CHECK(max_pitch - min_pitch > 0.82);

  // 连续下一圈位置与速度连续，不出现2pi跳变或正弦相位跳变
  auto next_cycle = searcher.search(scan_start + 4010ms, 0.0, 0.0);
  const double boundary_step = unwrap_delta(previous.yaw, next_cycle.yaw);
  CHECK(boundary_step <= 1e-4 && boundary_step > -0.02);
  CHECK(next_cycle.control && !next_cycle.fire && !next_cycle.fric_on);

  return 0;
}

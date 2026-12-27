#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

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
  CHECK(searcher.phase() == auto_aim::SearcherPhase::IDLE);
  const auto start = std::chrono::steady_clock::time_point{} + 10s;
  auto_aim::Plan target_plan{};
  target_plan.control = true;
  target_plan.fire = true;
  target_plan.yaw = target_plan.target_yaw = 0.35F;
  target_plan.pitch = target_plan.target_pitch = 0.22F;
  searcher.observe_target(target_plan, start);
  CHECK(searcher.phase() == auto_aim::SearcherPhase::IDLE);

  // 丢失后前2s保持当前实测姿态，不沿用过期规划值或请求开火
  auto hold = searcher.search(start + 200ms, -0.10, 0.14);
  CHECK(searcher.phase() == auto_aim::SearcherPhase::HOLD);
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
  CHECK(searcher.phase() == auto_aim::SearcherPhase::SEARCH);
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

  // reset清掉搜索进度但保留等待配置；下一次无目标从新的时刻重新HOLD 2s
  searcher.reset();
  CHECK(searcher.phase() == auto_aim::SearcherPhase::IDLE);
  const auto reset_at = scan_start + 4010ms + 10s;
  auto reset_hold = searcher.search(reset_at, 0.33, 0.21);
  CHECK(searcher.phase() == auto_aim::SearcherPhase::HOLD);
  CHECK(reset_hold.control && !reset_hold.fire && !reset_hold.fric_on);
  CHECK(std::abs(reset_hold.yaw - 0.33F) < 1e-5F);
  CHECK(std::abs(reset_hold.pitch - 0.21F) < 1e-5F);
  auto still_hold = searcher.search(reset_at + 1999ms, 0.33, 0.21);
  CHECK(searcher.phase() == auto_aim::SearcherPhase::HOLD);
  CHECK(still_hold.control);
  auto restart_scan = searcher.search(reset_at + 2000ms, 0.33, 0.21);
  CHECK(searcher.phase() == auto_aim::SearcherPhase::SEARCH);
  CHECK(restart_scan.control && !restart_scan.fire && !restart_scan.fric_on);

  // 配置可改等待时间；缺省配置仍是2.0s
  const std::string fast_cfg = "/tmp/searcher_fast_test_config.yaml";
  {
    std::ofstream f(fast_cfg);
    f << "search_delay_s: 0.4\n";
  }
  auto_aim::Searcher fast(fast_cfg);
  std::remove(fast_cfg.c_str());
  const auto fast_t0 = start + 100s;
  fast.observe_target(target_plan, fast_t0);
  auto fast_hold = fast.search(fast_t0 + 399ms, 0.0, 0.0);
  CHECK(fast.phase() == auto_aim::SearcherPhase::HOLD);
  CHECK(fast_hold.control && !fast_hold.fire);
  auto fast_scan = fast.search(fast_t0 + 400ms, 0.0, 0.0);
  CHECK(fast.phase() == auto_aim::SearcherPhase::SEARCH);
  CHECK(fast_scan.control && !fast_scan.fire && !fast_scan.fric_on);

  const std::string default_cfg = "/tmp/searcher_default_test_config.yaml";
  {
    std::ofstream f(default_cfg);
    f << "{}\n";
  }
  auto_aim::Searcher configured_default(default_cfg);
  std::remove(default_cfg.c_str());
  configured_default.observe_target(target_plan, fast_t0);
  auto default_hold = configured_default.search(fast_t0 + 1999ms, 0.0, 0.0);
  CHECK(configured_default.phase() == auto_aim::SearcherPhase::HOLD);
  CHECK(default_hold.control && !default_hold.fire);
  auto default_scan = configured_default.search(fast_t0 + 2000ms, 0.0, 0.0);
  CHECK(configured_default.phase() == auto_aim::SearcherPhase::SEARCH);
  CHECK(default_scan.control && !default_scan.fire);

  return 0;
}

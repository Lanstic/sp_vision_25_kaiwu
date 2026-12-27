#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>

#include "tools/freshness.hpp"

namespace
{
#define CHECK(condition)       \
  do {                         \
    if (!(condition)) {        \
      std::printf("FAIL at line %d: %s\n", __LINE__, #condition); \
      return 1;                \
    }                          \
  } while (false)
}  // namespace

int main()
{
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::time_point{} + 10s;

  auto health = tools::input_freshness(false, t0, t0 + 10ms, 0.30);
  CHECK(!health.fresh);
  CHECK(health.age_ms == -1.0);

  health = tools::input_freshness(true, t0, t0, 0.30);
  CHECK(health.fresh);
  CHECK(health.age_ms == 0.0);

  // 恰好300ms仍有效，超过300ms失效（报告规定的边界）
  health = tools::input_freshness(true, t0, t0 + 300ms, 0.30);
  CHECK(health.fresh);
  CHECK(std::abs(health.age_ms - 300.0) < 1e-9);
  health = tools::input_freshness(true, t0, t0 + 300ms + 1us, 0.30);
  CHECK(!health.fresh);
  CHECK(health.age_ms > 300.0);

  // 时钟倒退不能因为绝对年龄小就被当成新鲜
  health = tools::input_freshness(true, t0, t0 - 1ms, 0.30);
  CHECK(!health.fresh);
  CHECK(health.age_ms < 0.0);

  // 非正/非有限阈值不会被当成永远新鲜；非正值配置回退到默认值
  CHECK(!tools::input_freshness(true, t0, t0, 0.0).fresh);
  CHECK(!tools::input_freshness(true, t0, t0, -0.3).fresh);
  CHECK(!tools::input_freshness(true, t0, t0, std::numeric_limits<double>::quiet_NaN()).fresh);
  CHECK(!tools::input_freshness(true, t0, t0, std::numeric_limits<double>::infinity()).fresh);

  CHECK(tools::valid_timeout_or(0.30, 0.30) == 0.30);
  CHECK(tools::valid_timeout_or(0.0, 0.30) == 0.30);
  CHECK(tools::valid_timeout_or(-1.0, 0.30) == 0.30);
  CHECK(tools::valid_timeout_or(std::numeric_limits<double>::quiet_NaN(), 0.30) == 0.30);
  CHECK(tools::valid_timeout_or(std::numeric_limits<double>::infinity(), 0.30) == 0.30);
  CHECK(tools::valid_timeout_or(0.12, 0.30) == 0.12);

  std::printf("freshness_test passed: 0/300ms fresh, >300ms and stale/missing/backward timestamps rejected\n");
  return 0;
}
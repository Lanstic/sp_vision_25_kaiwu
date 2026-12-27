#include <chrono>
#include <cstdio>
#include <initializer_list>
#include <thread>

#include "tools/thread_safe_queue.hpp"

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

  // 海康实际使用的实例：容量1、满时覆盖旧帧
  tools::ThreadSafeQueue<int, true> overwrite(1);
  CHECK(overwrite.empty());
  for (const int rounds : {30, 150, 15000}) {
    for (int i = 1; i <= rounds; ++i) overwrite.push(i);
    int value = -1;
    overwrite.pop(value);
    CHECK(value == rounds);
    CHECK(overwrite.empty());
  }

  // 连续覆盖后只保留最后一帧
  overwrite.push(101);
  overwrite.push(102);
  overwrite.push(103);
  int value = 0;
  overwrite.pop(value);
  CHECK(value == 103);
  CHECK(overwrite.empty());

  // 断流清理后读不到旧帧；超时pop不返回假数据，新帧仍可读出
  overwrite.push(7);
  overwrite.clear();
  CHECK(overwrite.empty());
  value = 999;
  CHECK(!overwrite.pop(value, 20ms));
  CHECK(value == 999);
  overwrite.push(8);
  CHECK(overwrite.pop(value, 20ms));
  CHECK(value == 8);

  // 默认第二个模板参数的行为不变：满时拒绝新值而不是悄悄覆盖
  tools::ThreadSafeQueue<int> drop_new(1);
  drop_new.push(1);
  drop_new.push(2);
  value = 0;
  drop_new.pop(value);
  CHECK(value == 1);
  CHECK(drop_new.empty());

  // 消费线程阻塞等待时，clear不返回任何旧值；下一次push唤醒并拿到新帧
  tools::ThreadSafeQueue<int, true> wake(1);
  wake.push(42);
  wake.clear();
  int received = -1;
  bool pop_ok = true;
  std::thread reader([&] { pop_ok = wake.pop(received, 2s); });
  std::this_thread::sleep_for(30ms);
  CHECK(received == -1);
  wake.push(43);
  reader.join();
  CHECK(pop_ok);
  CHECK(received == 43);
  CHECK(wake.empty());

  std::printf("camera_queue_test passed: overwrite 30/150/15000 -> last frame; clear drops stale frame\n");
  return 0;
}
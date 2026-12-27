// 纯标准库测试：异步CSV记录器的格式、排空、丢弃统计与失败隔离，不访问任何硬件。
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "tools/telemetry_csv.hpp"

namespace
{
#define CHECK(condition)                                                         \
  do {                                                                           \
    if (!(condition)) {                                                          \
      std::fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #condition);        \
      return false;                                                              \
    }                                                                            \
  } while (false)

std::vector<std::string> read_lines(const std::filesystem::path & path)
{
  std::ifstream input(path, std::ios::binary);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    lines.push_back(line);
  }
  return lines;
}

// 第一次before_poll把写线程停在取队列之前，保证生产者能确定性地填满/排队。
struct PollGate
{
  std::mutex mutex;
  std::condition_variable cv;
  bool entered = false;
  bool released = false;

  bool block_if_first_poll(const char * event)
  {
    if (std::strcmp(event, "before_poll") != 0) return false;
    std::unique_lock<std::mutex> lock(mutex);
    if (!entered) {
      entered = true;
      cv.notify_all();
      cv.wait(lock, [this] { return released; });
    }
    return true;
  }
  bool wait_entered()
  {
    std::unique_lock<std::mutex> lock(mutex);
    return cv.wait_for(lock, std::chrono::seconds(5), [this] { return entered; });
  }
  void release()
  {
    {
      std::lock_guard<std::mutex> lock(mutex);
      released = true;
    }
    cv.notify_all();
  }
};

struct TempDir
{
  std::filesystem::path path;
  explicit TempDir(const std::string & name)
  {
    const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    path = std::filesystem::temp_directory_path() /
           ("vision_telemetry_csv_test_" + name + "_" + std::to_string(stamp));
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path);
  }
  ~TempDir()
  {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

bool test_header_rows_and_finish(const std::filesystem::path & tmp)
{
  const auto dir = tmp / "normal";
  const auto path = dir / "camera.csv";
  {
    tools::TelemetryCsv csv(path.string(), {"t_s", "value", "missing"}, 16);
    CHECK(csv.opened());
    CHECK(!csv.write_failed());
    CHECK(csv.path() == path.string());
    csv.record({0.125, -1.5, std::nan("")});
    csv.record({1.0, 2.0, std::numeric_limits<double>::infinity()});
    csv.finish();
    csv.finish();  // 幂等
    CHECK(csv.rows_written() == 2);
    CHECK(csv.rows_dropped() == 0);
    CHECK(!csv.write_failed());
  }

  const auto lines = read_lines(path);
  CHECK(lines.size() == 3);
  CHECK(lines[0] == "t_s,value,missing");
  CHECK(lines[1] == "0.125,-1.5,nan");
  CHECK(lines[2] == "1,2,inf");
  return true;
}

bool test_precision_roundtrip(const std::filesystem::path & tmp)
{
  const auto path = tmp / "precision.csv";
  const double third = 1.0 / 3.0;
  const double large = 123456789.123456789;
  {
    tools::TelemetryCsv csv(path.string(), {"third", "large"}, 8);
    CHECK(csv.opened());
    csv.record({third, large});
  }  // 析构也排空
  const auto lines = read_lines(path);
  CHECK(lines.size() == 2);
  const auto comma = lines[1].find(',');
  CHECK(comma != std::string::npos);
  const double read_third = std::strtod(lines[1].substr(0, comma).c_str(), nullptr);
  const double read_large = std::strtod(lines[1].substr(comma + 1).c_str(), nullptr);
  CHECK(read_third == third);
  CHECK(read_large == large);
  return true;
}

bool test_rejected_rows_and_disabled(const std::filesystem::path & tmp)
{
  {
    tools::TelemetryCsv csv((tmp / "reject.csv").string(), {"a", "b"}, 8);
    CHECK(csv.opened());
    csv.record({1.0});                // 列数不符
    csv.record({1.0, 2.0, 3.0});      // 列数不符
    csv.record({4.0, 5.0});
    csv.finish();
    csv.record({7.0, 8.0});           // finish后的新行不再接收
    CHECK(csv.rows_written() == 1);
    CHECK(csv.rows_dropped() == 3);
    CHECK(!csv.write_failed());
    CHECK(read_lines(tmp / "reject.csv").size() == 2);
  }
  {
    tools::TelemetryCsv zero_capacity((tmp / "zero_capacity.csv").string(), {"a"}, 0);
    CHECK(!zero_capacity.opened());
    CHECK(zero_capacity.write_failed());
    zero_capacity.finish();
    CHECK(zero_capacity.rows_written() == 0);
  }
  {
    tools::TelemetryCsv disabled((tmp / "disabled.csv").string(), {"a"}, 4);
    CHECK(disabled.opened());
    disabled.disable();
    const double value = 9.0;
    disabled.record(&value, 1);
    disabled.record({1.0});
    disabled.finish();
    CHECK(disabled.write_failed());
    CHECK(disabled.rows_written() == 0);
    CHECK(disabled.rows_dropped() == 2);
  }
  {
    tools::TelemetryCsv empty_columns((tmp / "empty.csv").string(), {}, 8);
    CHECK(!empty_columns.opened());
    CHECK(empty_columns.write_failed());
    empty_columns.record({1.0});
    empty_columns.finish();
  }
  const auto blocker = tmp / "blocker";
  {
    std::ofstream create_blocker(blocker, std::ios::binary);
    create_blocker << "not a directory";
  }
  {
    tools::TelemetryCsv bad((blocker / "camera.csv").string(), {"a"}, 8);
    CHECK(!bad.opened());
    CHECK(bad.write_failed());
    bad.record({1.0});
    bad.finish();
    bad.finish();
    CHECK(bad.rows_written() == 0);
  }
  return true;
}

bool test_stack_array_api(const std::filesystem::path & tmp)
{
  const auto path = tmp / "stack_array.csv";
  const std::array<double, 3> row{0.5, std::nan(""), std::numeric_limits<double>::infinity()};
  tools::TelemetryCsv csv(path.string(), {"a", "b", "c"}, 8);
  CHECK(csv.opened());
  csv.record(row.data(), row.size());
  csv.record(nullptr, 3);
  csv.record(row.data(), 2);
  csv.finish();
  CHECK(!csv.write_failed());
  CHECK(csv.rows_written() == 1);
  CHECK(csv.rows_dropped() == 2);
  const auto lines = read_lines(path);
  CHECK(lines.size() == 2);
  CHECK(lines[1] == "0.5,nan,inf");
  return true;
}

bool test_bounded_queue_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "overflow.csv";
  constexpr std::uint64_t total = 5;
  PollGate gate;
  tools::TelemetryCsvTestHooks hooks;
  hooks.on_event = [&gate](const char * event, std::ostream &, std::uint64_t) {
    (void)gate.block_if_first_poll(event);
  };
  tools::TelemetryCsv csv(path.string(), {"index", "value"}, 1, &hooks);
  CHECK(csv.opened());
  CHECK(gate.wait_entered());
  for (std::uint64_t i = 0; i < total; ++i) {
    csv.record({static_cast<double>(i), static_cast<double>(i) * 0.5});
  }
  gate.release();
  csv.finish();
  CHECK(!csv.write_failed());
  CHECK(csv.rows_written() == 1);
  CHECK(csv.rows_dropped() == total - 1);
  CHECK(csv.rows_written() + csv.rows_dropped() == total);
  const auto lines = read_lines(path);
  CHECK(lines.size() == 2);
  CHECK(lines[0] == "index,value");
  CHECK(lines[1] == "0,0");
  return true;
}

bool test_write_failure_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "write_failure.csv";
  PollGate gate;
  tools::TelemetryCsvTestHooks hooks;
  std::uint64_t write_calls = 0;
  hooks.on_event = [&](const char * event, std::ostream & stream, std::uint64_t) {
    if (gate.block_if_first_poll(event)) return;
    if (std::strcmp(event, "before_write") == 0) {
      ++write_calls;
      if (write_calls == 2) stream.setstate(std::ios::badbit);
    }
  };
  {
    tools::TelemetryCsv csv(path.string(), {"a", "b"}, 8, &hooks);
    CHECK(csv.opened());
    CHECK(gate.wait_entered());
    csv.record({0.0, 0.5});
    csv.record({1.0, 1.5});
    csv.record({2.0, 2.5});
    gate.release();
    csv.finish();
    std::printf("write failure: written=%llu dropped=%llu calls=%llu\n",
      static_cast<unsigned long long>(csv.rows_written()),
      static_cast<unsigned long long>(csv.rows_dropped()),
      static_cast<unsigned long long>(write_calls));
    CHECK(csv.write_failed());
    CHECK(write_calls == 2);
    CHECK(csv.rows_written() == 0);  // 第1行还在流缓冲，未flush不能算保存成功
    CHECK(csv.rows_dropped() == 3);   // pending 1 + 失败行1 + 批内剩余1
  }
  return true;
}

bool test_flush_failure_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "flush_failure.csv";
  PollGate gate;
  tools::TelemetryCsvTestHooks hooks;
  bool injected = false;
  hooks.on_event = [&](const char * event, std::ostream & stream, std::uint64_t) {
    if (gate.block_if_first_poll(event)) return;
    if (std::strcmp(event, "before_flush") == 0 && !injected) {
      injected = true;
      stream.setstate(std::ios::badbit);
    }
  };
  {
    tools::TelemetryCsv csv(path.string(), {"a", "b"}, 8, &hooks);
    CHECK(csv.opened());
    CHECK(gate.wait_entered());
    for (int i = 0; i < 4; ++i) csv.record({static_cast<double>(i), 0.25});
    gate.release();
    csv.finish();
    std::printf("flush failure: written=%llu dropped=%llu\n",
      static_cast<unsigned long long>(csv.rows_written()),
      static_cast<unsigned long long>(csv.rows_dropped()));
    CHECK(injected);
    CHECK(csv.write_failed());
    CHECK(csv.rows_written() == 0);  // 首次flush失败，之前的4行从未提交
    CHECK(csv.rows_dropped() == 4);
  }
  return true;
}

bool test_close_failure_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "close_failure.csv";
  constexpr std::uint64_t total = 4;
  PollGate gate;
  tools::TelemetryCsvTestHooks hooks;
  std::uint64_t close_calls = 0;
  hooks.on_event = [&](const char * event, std::ostream & stream, std::uint64_t) {
    if (gate.block_if_first_poll(event)) return;
    if (std::strcmp(event, "before_close") == 0) {
      ++close_calls;
      stream.setstate(std::ios::badbit);
    }
  };
  {
    tools::TelemetryCsv csv(path.string(), {"a", "b"}, 8, &hooks);
    CHECK(csv.opened());
    CHECK(gate.wait_entered());
    for (std::uint64_t i = 0; i < total; ++i) {
      csv.record({static_cast<double>(i), 0.125});
    }
    gate.release();
    csv.finish();
    std::printf("close failure: written=%llu dropped=%llu calls=%llu\n",
      static_cast<unsigned long long>(csv.rows_written()),
      static_cast<unsigned long long>(csv.rows_dropped()),
      static_cast<unsigned long long>(close_calls));
    CHECK(close_calls >= 1);
    CHECK(csv.write_failed());
    // 若此前周期flush已提交，written=4；若仍为尾批，close失败使written=0、dropped=4。
    CHECK(csv.rows_written() + csv.rows_dropped() == total);
    CHECK(csv.rows_written() == 0 || csv.rows_written() == total);
  }
  return true;
}

bool test_writer_exception_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "writer_exception.csv";
  PollGate gate;
  tools::TelemetryCsvTestHooks hooks;
  std::uint64_t write_calls = 0;
  hooks.on_event = [&](const char * event, std::ostream &, std::uint64_t) {
    if (gate.block_if_first_poll(event)) return;
    if (std::strcmp(event, "before_write") == 0) {
      ++write_calls;
      if (write_calls == 2) throw std::runtime_error("injected writer exception");
    }
  };
  {
    tools::TelemetryCsv csv(path.string(), {"a"}, 8, &hooks);
    CHECK(csv.opened());
    CHECK(gate.wait_entered());
    for (int i = 0; i < 4; ++i) csv.record({static_cast<double>(i)});
    gate.release();
    csv.finish();
    std::printf("writer exception: written=%llu dropped=%llu calls=%llu\n",
      static_cast<unsigned long long>(csv.rows_written()),
      static_cast<unsigned long long>(csv.rows_dropped()),
      static_cast<unsigned long long>(write_calls));
    CHECK(csv.write_failed());
    CHECK(csv.rows_written() == 0);
    CHECK(csv.rows_dropped() == 4);
    CHECK(csv.rows_written() + csv.rows_dropped() == 4);
  }
  return true;
}

bool test_run_directory_uniqueness(const std::filesystem::path & tmp)
{
  const auto base = (tmp / "runs").string();
  const auto first = tools::TelemetryCsv::make_run_directory(base);
  const auto second = tools::TelemetryCsv::make_run_directory(base);
  CHECK(!first.empty());
  CHECK(!second.empty());
  CHECK(first != second);
  CHECK(std::filesystem::is_directory(first));
  CHECK(std::filesystem::is_directory(second));
  CHECK(tools::TelemetryCsv::make_run_directory("").empty());
  return true;
}

}  // namespace

int main()
{
  TempDir tmp("main");
  if (!test_header_rows_and_finish(tmp.path)) return 1;
  if (!test_precision_roundtrip(tmp.path)) return 1;
  if (!test_rejected_rows_and_disabled(tmp.path)) return 1;
  if (!test_stack_array_api(tmp.path)) return 1;
  if (!test_bounded_queue_accounting(tmp.path)) return 1;
  if (!test_write_failure_accounting(tmp.path)) return 1;
  if (!test_flush_failure_accounting(tmp.path)) return 1;
  if (!test_close_failure_accounting(tmp.path)) return 1;
  if (!test_writer_exception_accounting(tmp.path)) return 1;
  if (!test_run_directory_uniqueness(tmp.path)) return 1;
  std::puts("telemetry_csv_test passed");
  return 0;
}

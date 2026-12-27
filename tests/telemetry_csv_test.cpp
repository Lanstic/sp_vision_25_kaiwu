// 纯标准库测试：异步CSV记录器的格式、排空、丢弃统计与失败隔离，不访问任何硬件。
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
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

bool test_bounded_queue_accounting(const std::filesystem::path & tmp)
{
  const auto path = tmp / "overflow.csv";
  constexpr std::uint64_t total = 20000;
  tools::TelemetryCsv csv(path.string(), {"index", "value"}, 1);
  CHECK(csv.opened());
  for (std::uint64_t i = 0; i < total; ++i) {
    csv.record({static_cast<double>(i), static_cast<double>(i) * 0.5});
  }
  csv.finish();
  CHECK(!csv.write_failed());
  std::printf("overflow burst: written=%llu dropped=%llu\n",
    static_cast<unsigned long long>(csv.rows_written()),
    static_cast<unsigned long long>(csv.rows_dropped()));
  CHECK(csv.rows_written() > 0);
  CHECK(csv.rows_dropped() > 0);  // 容量1且持续高速写入，写线程不可能从不落后
  CHECK(csv.rows_written() + csv.rows_dropped() == total);

  const auto lines = read_lines(path);
  CHECK(lines.size() == static_cast<std::size_t>(csv.rows_written()) + 1);
  CHECK(lines[0] == "index,value");
  double previous = -1.0;
  for (std::size_t i = 1; i < lines.size(); ++i) {
    const double value = std::strtod(lines[i].c_str(), nullptr);
    CHECK(value > previous);
    previous = value;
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
  if (!test_bounded_queue_accounting(tmp.path)) return 1;
  if (!test_run_directory_uniqueness(tmp.path)) return 1;
  std::puts("telemetry_csv_test passed");
  return 0;
}

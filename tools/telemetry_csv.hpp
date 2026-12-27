#ifndef TOOLS__TELEMETRY_CSV_HPP
#define TOOLS__TELEMETRY_CSV_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iosfwd>
#ifdef TELEMETRY_CSV_TEST_HOOKS
#include <functional>
#endif
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace tools
{
struct TelemetryCsvTestHooks;

#ifdef TELEMETRY_CSV_TEST_HOOKS
// 仅测试目标定义该宏并注册回调，用于阻塞写线程或在真实write/flush/close前注入故障。
struct TelemetryCsvTestHooks
{
  std::function<void(const char * event, std::ostream & stream, std::uint64_t pending_flush)>
    on_event;
};
#endif

// 异步固定列表CSV记录器：控制线程只入队，独立写线程负责格式化与磁盘写入。
// 队列满或写入失败时不阻塞、不抛异常到实时线程；由调用方在退出前finish()排空。
// rows_written只统计已成功flush并提交的行；未提交尾批在失败路径转入rows_dropped。
class TelemetryCsv
{
public:
  TelemetryCsv(
    std::string path, std::vector<std::string> columns, std::size_t max_rows = 8192,
    const TelemetryCsvTestHooks * test_hooks = nullptr);
  ~TelemetryCsv();

  TelemetryCsv(const TelemetryCsv &) = delete;
  TelemetryCsv & operator=(const TelemetryCsv &) = delete;

  // count必须等于columns数量，否则丢弃并计入rows_dropped。单实例仅允许一个生产者线程调用。
  // 入队及必要的堆分配均在函数内捕获；实时线程可用栈数组的data()/size()调用。
  void record(const double * values, std::size_t count) noexcept;
  void record(std::vector<double> row) noexcept;
  // 旁路构造失败时调用：永久停止接收并标记write_failed；已入队数据仍由写线程处理至finish。
  void disable() noexcept;
  // 幂等：停止接收、排空已入队数据、flush/close并等待写线程退出。
  void finish() noexcept;

  bool opened() const { return opened_; }
  const std::string & path() const { return path_; }
  std::uint64_t rows_written() const { return rows_written_.load(std::memory_order_relaxed); }
  std::uint64_t rows_dropped() const { return rows_dropped_.load(std::memory_order_relaxed); }
  bool write_failed() const { return write_failed_.load(std::memory_order_relaxed); }

  // 在base_dir下创建本次运行唯一目录 <YYYY-MM-DD_HH-MM-SS>/-2...；失败返回空串。
  static std::string make_run_directory(const std::string & base_dir);

private:
  void write_loop();
  bool write_row(const std::vector<double> & row);
  bool flush_and_commit();
  void abandon_and_fail(std::uint64_t extra_dropped);
  void notify_test_hook(const char * event);

  std::string path_;
  std::vector<std::string> columns_;
  std::size_t max_rows_;
  bool opened_ = false;
  const TelemetryCsvTestHooks * test_hooks_ = nullptr;

  std::ofstream file_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_;
  std::deque<std::vector<double>> queue_;
  bool accepting_ = true;
  bool stopping_ = false;
  std::thread writer_thread_;
  // 仅写线程访问：已送入ofstream缓冲但尚未成功flush的行数。
  std::uint64_t pending_flush_ = 0;

  std::atomic<std::uint64_t> rows_written_{0};
  std::atomic<std::uint64_t> rows_dropped_{0};
  std::atomic<bool> write_failed_{false};
};

}  // namespace tools

#endif

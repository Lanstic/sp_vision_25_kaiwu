#include "telemetry_csv.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <system_error>
#include <utility>

namespace tools
{
namespace
{
constexpr auto FLUSH_INTERVAL = std::chrono::milliseconds(100);
constexpr std::uint64_t FLUSH_ROWS = 256;
}  // namespace

TelemetryCsv::TelemetryCsv(
  std::string path, std::vector<std::string> columns, std::size_t max_rows,
  const TelemetryCsvTestHooks * test_hooks)
: path_(std::move(path)),
  columns_(std::move(columns)),
  max_rows_(max_rows),
  test_hooks_(test_hooks)
{
  if (path_.empty() || columns_.empty() || max_rows_ == 0) {
    write_failed_.store(true, std::memory_order_relaxed);
    return;
  }

  std::error_code ec;
  const auto parent = std::filesystem::path(path_).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent, ec);

  file_.open(path_, std::ios::out | std::ios::trunc | std::ios::binary);
  if (!file_.is_open()) {
    write_failed_.store(true, std::memory_order_relaxed);
    return;
  }

  file_.imbue(std::locale::classic());
  file_ << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (std::size_t i = 0; i < columns_.size(); ++i) {
    if (i != 0) file_ << ',';
    file_ << columns_[i];
  }
  file_ << '\n';
  if (!file_) {
    write_failed_.store(true, std::memory_order_relaxed);
    file_.close();
    return;
  }

  opened_ = true;
  try {
    writer_thread_ = std::thread([this] {
      try {
        write_loop();
      } catch (...) {
        abandon_and_fail(0);
      }
    });
  } catch (...) {
    opened_ = false;
    write_failed_.store(true, std::memory_order_relaxed);
    file_.close();
  }
}

TelemetryCsv::~TelemetryCsv() { finish(); }

void TelemetryCsv::notify_test_hook(const char * event)
{
#ifdef TELEMETRY_CSV_TEST_HOOKS
  if (test_hooks_ && test_hooks_->on_event)
    test_hooks_->on_event(event, file_, pending_flush_);
#else
  (void)event;
#endif
}

void TelemetryCsv::record(const double * values, std::size_t count) noexcept
{
  if (!opened_) return;
  if (values == nullptr || count != columns_.size()) {
    rows_dropped_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accepting_ || queue_.size() >= max_rows_) {
      rows_dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    // vector的分配/复制可能失败，整个入队动作都在实时线程的noexcept边界内捕获。
    queue_.emplace_back(values, values + count);
  } catch (...) {
    rows_dropped_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  not_empty_.notify_one();
}

void TelemetryCsv::record(std::vector<double> row) noexcept
{
  if (!opened_) return;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!accepting_ || row.size() != columns_.size() || queue_.size() >= max_rows_) {
      rows_dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    queue_.emplace_back(std::move(row));
  } catch (...) {
    rows_dropped_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  not_empty_.notify_one();
}

void TelemetryCsv::disable() noexcept
{
  if (!opened_) return;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) return;
    accepting_ = false;
    write_failed_.store(true, std::memory_order_relaxed);
  } catch (...) {
    write_failed_.store(true, std::memory_order_relaxed);
  }
}

void TelemetryCsv::finish() noexcept
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    accepting_ = false;
    stopping_ = true;
  }
  not_empty_.notify_all();
  if (writer_thread_.joinable()) {
    try {
      writer_thread_.join();
    } catch (...) {
      write_failed_.store(true, std::memory_order_relaxed);
    }
  }
}

bool TelemetryCsv::write_row(const std::vector<double> & row)
{
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (i != 0) file_ << ',';
    const double value = row[i];
    if (std::isnan(value)) {
      file_ << "nan";
    } else if (std::isinf(value)) {
      file_ << (value < 0 ? "-inf" : "inf");
    } else {
      file_ << value;
    }
  }
  file_ << '\n';
  return static_cast<bool>(file_);
}

bool TelemetryCsv::flush_and_commit()
{
  notify_test_hook("before_flush");
  file_.flush();
  if (!file_) return false;
  rows_written_.fetch_add(pending_flush_, std::memory_order_relaxed);
  pending_flush_ = 0;
  return true;
}

// 失败或异常时把尚未提交的缓冲/批/队列全部归入dropped。
void TelemetryCsv::abandon_and_fail(std::uint64_t extra_dropped)
{
  std::uint64_t abandoned = pending_flush_ + extra_dropped;
  pending_flush_ = 0;
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    abandoned += queue_.size();
    queue_.clear();
    accepting_ = false;
  } catch (...) {
    // 锁失败极不可能；仍标记失败，不能把未知状态声称为保存成功。
  }
  rows_dropped_.fetch_add(abandoned, std::memory_order_relaxed);
  write_failed_.store(true, std::memory_order_relaxed);
  file_.close();
}

void TelemetryCsv::write_loop()
{
  auto last_flush = std::chrono::steady_clock::now();

  while (true) {
    notify_test_hook("before_poll");
    std::deque<std::vector<double>> batch;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      not_empty_.wait_for(lock, FLUSH_INTERVAL, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) {
        if (stopping_) break;
        lock.unlock();
        const auto now = std::chrono::steady_clock::now();
        if (pending_flush_ > 0 && now - last_flush >= FLUSH_INTERVAL) {
          if (!flush_and_commit()) {
            abandon_and_fail(0);
            return;
          }
          last_flush = now;
        }
        continue;
      }
      batch.swap(queue_);
    }

    for (std::size_t i = 0; i < batch.size();) {
      try {
        notify_test_hook("before_write");
        if (!write_row(batch[i])) {
          // pending_flush_含此前已进缓冲的批内行；当前失败行及之后的行尚未提交。
          abandon_and_fail(batch.size() - i);
          return;
        }
        ++pending_flush_;
        ++i;
      } catch (...) {
        // batch在该作用域外已无法访问；异常时必须把当前及剩余行一并计入dropped。
        abandon_and_fail(batch.size() - i);
        return;
      }
    }

    const auto now = std::chrono::steady_clock::now();
    if (pending_flush_ >= FLUSH_ROWS || now - last_flush >= FLUSH_INTERVAL) {
      if (!flush_and_commit()) {
        abandon_and_fail(0);
        return;
      }
      last_flush = now;
    }
  }

  // 尾批必须等flush和close都成功后才提交；close失败时不能对外声称已保存。
  notify_test_hook("before_flush");
  file_.flush();
  if (!file_) {
    abandon_and_fail(0);
    return;
  }
  notify_test_hook("before_close");
  file_.close();
  if (file_.fail()) {
    abandon_and_fail(0);
    return;
  }
  rows_written_.fetch_add(pending_flush_, std::memory_order_relaxed);
  pending_flush_ = 0;
}

std::string TelemetryCsv::make_run_directory(const std::string & base_dir)
{
  if (base_dir.empty()) return {};

  std::error_code ec;
  std::filesystem::create_directories(base_dir, ec);
  if (ec) return {};

  const auto now = std::chrono::system_clock::now();
  const std::time_t time = std::chrono::system_clock::to_time_t(now);
  std::tm local_time{};
#ifdef _WIN32
  localtime_s(&local_time, &time);
#else
  localtime_r(&time, &local_time);
#endif
  char stamp[32]{};
  if (std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", &local_time) == 0) return {};

  const std::filesystem::path base(base_dir);
  for (int attempt = 1; attempt <= 100; ++attempt) {
    const std::string name =
      attempt == 1 ? std::string(stamp) : std::string(stamp) + "-" + std::to_string(attempt);
    const auto candidate = base / name;
    ec.clear();
    if (std::filesystem::create_directory(candidate, ec)) return candidate.generic_string();
    if (ec) return {};
  }
  return {};
}

}  // namespace tools

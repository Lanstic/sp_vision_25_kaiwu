// Linux CTest：用假的 MVS SDK 与 libusb 边界驱动真实 HikRobot 实现，不访问相机或USB硬件。
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/spdlog.h>

#include "MvCameraControl.h"
#include <libusb-1.0/libusb.h>

#include "io/hikrobot/hikrobot.hpp"

namespace tools
{
std::shared_ptr<spdlog::logger> logger()
{
  static auto instance = [] {
    auto logger = std::make_shared<spdlog::logger>(
      "hikrobot_recovery_test", std::make_shared<spdlog::sinks::null_sink_mt>());
    logger->set_level(spdlog::level::off);
    return logger;
  }();
  return instance;
}
}  // namespace tools

namespace
{
#define CHECK(condition)                                                         \
  do {                                                                           \
    if (!(condition)) {                                                          \
      std::printf("FAIL at line %d: %s\n", __LINE__, #condition);                \
      return 1;                                                                  \
    }                                                                            \
  } while (false)

constexpr unsigned int FAKE_OTHER_ERROR = 0x80000001u;

struct FakeCamera
{
  std::mutex mutex;
  std::vector<unsigned int> script;
  unsigned int fallback_result = MV_OK;
  unsigned int frame_width = 4;
  unsigned int frame_height = 4;
  int create_result = MV_OK;
  int open_result = MV_OK;
  int start_result = MV_OK;
  int stop_result = MV_OK;
  int close_result = MV_OK;
  int destroy_result = MV_OK;
  int frame_rate_result = MV_OK;
  int feature_result = MV_OK;
  unsigned int device_count = 1;
  int enum_result = MV_OK;
  MV_CC_DEVICE_INFO device_info{};
  int handle_token = 1;
  std::vector<unsigned char> raw_buffer = std::vector<unsigned char>(16, 128);
  size_t script_index = 0;
  std::vector<int> stop_get_counts;

  std::atomic<int> enum_calls{0};
  std::atomic<int> create_calls{0};
  std::atomic<int> open_calls{0};
  std::atomic<int> start_calls{0};
  std::atomic<int> stop_calls{0};
  std::atomic<int> close_calls{0};
  std::atomic<int> destroy_calls{0};
  std::atomic<int> get_calls{0};
  std::atomic<int> free_calls{0};
  std::atomic<int> reset_calls{0};

  void reset()
  {
    std::lock_guard<std::mutex> lock(mutex);
    script.clear();
    fallback_result = MV_OK;
    frame_width = 4;
    frame_height = 4;
    create_result = MV_OK;
    open_result = MV_OK;
    start_result = MV_OK;
    stop_result = MV_OK;
    close_result = MV_OK;
    destroy_result = MV_OK;
    frame_rate_result = MV_OK;
    feature_result = MV_OK;
    device_count = 1;
    enum_result = MV_OK;
    handle_token = 1;
    script_index = 0;
    stop_get_counts.clear();
    enum_calls = 0;
    create_calls = 0;
    open_calls = 0;
    start_calls = 0;
    stop_calls = 0;
    close_calls = 0;
    destroy_calls = 0;
    get_calls = 0;
    free_calls = 0;
    reset_calls = 0;
  }

  std::vector<int> stopCounts()
  {
    std::lock_guard<std::mutex> lock(mutex);
    return stop_get_counts;
  }
};

FakeCamera & fake()
{
  static FakeCamera instance;
  return instance;
}

template <typename Predicate>
bool wait_for(Predicate predicate, int timeout_ms = 3000)
{
  const auto deadline =
    std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return predicate();
}

io::HikRobot * make_camera()
{
  // 构造后会立即在后台线程开始取流；每个场景用独立作用域对象并在结束后析构。
  return new io::HikRobot(0.8, 16.9, "2bdf:0001");
}

}  // namespace

extern "C" {

int MV_CC_EnumDevices(unsigned int, MV_CC_DEVICE_INFO_LIST * device_list)
{
  auto & f = fake();
  std::lock_guard<std::mutex> lock(f.mutex);
  f.enum_calls++;
  if (f.enum_result != MV_OK) return f.enum_result;
  device_list->nDeviceNum = f.device_count;
  for (unsigned int i = 0; i < f.device_count && i < MV_MAX_DEVICE_NUM; ++i) {
    device_list->pDeviceInfo[i] = &f.device_info;
  }
  return MV_OK;
}

int MV_CC_CreateHandle(void ** handle, const MV_CC_DEVICE_INFO *)
{
  auto & f = fake();
  std::lock_guard<std::mutex> lock(f.mutex);
  f.create_calls++;
  if (f.create_result != MV_OK) {
    *handle = nullptr;
    return f.create_result;
  }
  *handle = &f.handle_token;
  return MV_OK;
}

int MV_CC_OpenDevice(void *, unsigned int, unsigned short)
{
  auto & f = fake();
  f.open_calls++;
  return f.open_result;
}

int MV_CC_SetEnumValue(void *, const char *, unsigned int)
{
  return fake().feature_result;
}

int MV_CC_SetFloatValue(void *, const char *, float)
{
  return fake().feature_result;
}

int MV_CC_SetFrameRate(void *, const float)
{
  return fake().frame_rate_result;
}

int MV_CC_StartGrabbing(void *)
{
  auto & f = fake();
  f.start_calls++;
  return f.start_result;
}

int MV_CC_GetImageBuffer(void *, MV_FRAME_OUT * frame, unsigned int)
{
  auto & f = fake();
  std::lock_guard<std::mutex> lock(f.mutex);
  f.get_calls++;
  unsigned int result = f.fallback_result;
  if (f.script_index < f.script.size()) result = f.script[f.script_index++];
  if (result != MV_OK) return static_cast<int>(result);

  frame->pBufAddr = f.raw_buffer.data();
  frame->stFrameInfo.nWidth = static_cast<unsigned short>(f.frame_width);
  frame->stFrameInfo.nHeight = static_cast<unsigned short>(f.frame_height);
  frame->stFrameInfo.nFrameLen = static_cast<unsigned int>(f.raw_buffer.size());
  frame->stFrameInfo.enPixelType = PixelType_Gvsp_BayerRG8;
  return MV_OK;
}

int MV_CC_FreeImageBuffer(void *, MV_FRAME_OUT *)
{
  fake().free_calls++;
  return MV_OK;
}

int MV_CC_StopGrabbing(void *)
{
  auto & f = fake();
  f.stop_calls++;
  {
    std::lock_guard<std::mutex> lock(f.mutex);
    f.stop_get_counts.push_back(f.get_calls.load());
  }
  return f.stop_result;
}

int MV_CC_CloseDevice(void *)
{
  auto & f = fake();
  f.close_calls++;
  return f.close_result;
}

int MV_CC_DestroyHandle(void *)
{
  auto & f = fake();
  f.destroy_calls++;
  return f.destroy_result;
}

int libusb_init(libusb_context **) { return 0; }

libusb_device_handle * libusb_open_device_with_vid_pid(libusb_context *, uint16_t, uint16_t)
{
  return reinterpret_cast<libusb_device_handle *>(static_cast<uintptr_t>(1));
}

int libusb_reset_device(libusb_device_handle *)
{
  fake().reset_calls++;
  return 0;
}

void libusb_close(libusb_device_handle *) {}

}  // extern "C"

int main()
{
  using namespace std::chrono_literals;

  // 1) 间歇无数据且成功后计数清零：NODATA,NODATA,OK 重复三轮仍保持同一路采流，不退出、不复位USB。
  {
    auto & f = fake();
    f.reset();
    f.script = {
      MV_E_NODATA, MV_E_NODATA, MV_OK, MV_E_NODATA, MV_E_NODATA, MV_OK,
      MV_E_NODATA, MV_E_NODATA, MV_OK};
    std::unique_ptr<io::HikRobot> camera(make_camera());
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
    camera->read(img, timestamp);
    CHECK(wait_for([&] { return f.free_calls.load() >= 3; }));
    CHECK(!img.empty());
    CHECK(img.cols == 4 && img.rows == 4);
    CHECK(f.open_calls.load() == 1);
    CHECK(f.stop_calls.load() == 0);
    CHECK(f.reset_calls.load() == 0);
    CHECK(f.get_calls.load() >= 9);
  }
  CHECK(fake().stop_calls.load() >= 1);
  CHECK(fake().free_calls.load() >= 3);

  // 2) 连续3次无数据才结束本次采流；仅已进入采流后守护线程才复位USB。
  {
    auto & f = fake();
    f.reset();
    f.fallback_result = static_cast<unsigned int>(MV_E_NODATA);
    std::unique_ptr<io::HikRobot> camera(make_camera());
    CHECK(wait_for([&] { return f.reset_calls.load() >= 1; }));
    const auto counts = f.stopCounts();
    CHECK(!counts.empty() && counts.front() == 3);
    CHECK(f.free_calls.load() == 0);
    CHECK(f.destroy_calls.load() >= 1);
  }

  // 3) 其他读取错误立即结束本次采流并恢复，不多等两个100ms超时。
  {
    auto & f = fake();
    f.reset();
    f.fallback_result = FAKE_OTHER_ERROR;
    std::unique_ptr<io::HikRobot> camera(make_camera());
    CHECK(wait_for([&] { return f.reset_calls.load() >= 1; }));
    const auto counts = f.stopCounts();
    CHECK(!counts.empty() && counts.front() == 1);
    CHECK(f.free_calls.load() == 0);
  }

  // 4) OpenDevice失败：只释放已创建的句柄，不调用Stop/Close，不盲目复位USB。
  {
    auto & f = fake();
    f.reset();
    f.open_result = FAKE_OTHER_ERROR;
    std::unique_ptr<io::HikRobot> camera(make_camera());
    CHECK(wait_for([&] { return f.destroy_calls.load() >= 1; }));
    CHECK(f.open_calls.load() >= 1);
    CHECK(f.start_calls.load() == 0);
    CHECK(f.stop_calls.load() == 0);
    CHECK(f.close_calls.load() == 0);
    CHECK(f.reset_calls.load() == 0);
  }
  CHECK(fake().reset_calls.load() == 0);
  CHECK(fake().destroy_calls.load() == fake().create_calls.load());

  // 5) StartGrabbing失败：未进入采流，只Close+Destroy，不调用StopGrabbing，不复位USB。
  {
    auto & f = fake();
    f.reset();
    f.start_result = FAKE_OTHER_ERROR;
    std::unique_ptr<io::HikRobot> camera(make_camera());
    CHECK(wait_for([&] { return f.destroy_calls.load() >= 1; }));
    CHECK(f.start_calls.load() >= 1);
    CHECK(f.stop_calls.load() == 0);
    CHECK(f.close_calls.load() >= 1);
    CHECK(f.reset_calls.load() == 0);
  }
  CHECK(fake().reset_calls.load() == 0);
  CHECK(fake().close_calls.load() == fake().create_calls.load());
  CHECK(fake().destroy_calls.load() == fake().create_calls.load());

  // 6) 转换/构造异常：先归还SDK缓冲并结束采集，随后才按阶段释放并复位恢复。
  {
    auto & f = fake();
    f.reset();
    f.frame_width = 0;
    f.frame_height = 0;
    std::unique_ptr<io::HikRobot> camera(make_camera());
    CHECK(wait_for([&] { return f.free_calls.load() >= 1 && f.reset_calls.load() >= 1; }));
    const auto counts = f.stopCounts();
    CHECK(!counts.empty() && counts.front() == 1);
    CHECK(f.destroy_calls.load() >= 1);
  }
  CHECK(fake().free_calls.load() == fake().get_calls.load());

  // 7) StopGrabbing、CloseDevice返回错误时仍继续后面的Close/Destroy；正常关停路径不触发USB复位。
  {
    auto & f = fake();
    f.reset();
    f.stop_result = static_cast<int>(FAKE_OTHER_ERROR);
    f.close_result = static_cast<int>(FAKE_OTHER_ERROR);
    {
      std::unique_ptr<io::HikRobot> camera(make_camera());
      CHECK(wait_for([&] { return f.free_calls.load() >= 3; }));
      CHECK(f.stop_calls.load() == 0);
      CHECK(f.reset_calls.load() == 0);
    }
    CHECK(f.stop_calls.load() >= 1);
    CHECK(f.close_calls.load() >= 1);
    CHECK(f.destroy_calls.load() == f.create_calls.load());
    CHECK(f.reset_calls.load() == 0);
  }
  CHECK(fake().reset_calls.load() == 0);

  std::printf(
    "hikrobot_recovery_test passed: intermittent NODATA stays, 3 consecutive NODATA resets once after stream, "
    "open/start failures clean only reached stages, conversion exception frees buffer, stop/close errors continue cleanup\n");
  return 0;
}
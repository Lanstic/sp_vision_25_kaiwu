#include "hikrobot.hpp"

#include <libusb-1.0/libusb.h>

#include "tools/logger.hpp"

using namespace std::chrono_literals;

namespace io
{
namespace
{
// 单次 GetImageBuffer 超时只说明这次没取到数据；连续多次无数据才结束本次采流并尝试恢复
constexpr int MAX_CONSECUTIVE_NODATA = 3;

// 取到 SDK 缓冲后由守卫负责归还，异常路径也不会漏掉 MV_CC_FreeImageBuffer
struct FrameBufferGuard
{
  void * handle;
  MV_FRAME_OUT * frame;
  bool released = false;

  ~FrameBufferGuard()
  {
    if (!released) (void)MV_CC_FreeImageBuffer(handle, frame);
  }

  unsigned int release()
  {
    if (released) return MV_OK;
    released = true;
    return MV_CC_FreeImageBuffer(handle, frame);
  }
};
}  // namespace

HikRobot::HikRobot(double exposure_ms, double gain, const std::string & vid_pid)
: exposure_us_(exposure_ms * 1e3), gain_(gain), queue_(1), daemon_quit_(false), vid_(-1), pid_(-1)
{
  set_vid_pid(vid_pid);
  if (libusb_init(NULL)) tools::logger()->warn("Unable to init libusb!");

  daemon_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's daemon thread started.");

    capture_start();

    while (!daemon_quit_) {
      std::this_thread::sleep_for(100ms);

      if (capturing_) continue;

      // 只有本次确实进入过采流才复位USB；枚举/打开/启动阶段失败盲目复位只会拖慢恢复
      const bool had_stream = stream_started_;
      capture_stop();
      if (daemon_quit_) break;
      if (had_stream) reset_usb();
      capture_start();
    }

    capture_stop();

    tools::logger()->info("HikRobot's daemon thread stopped.");
  }};
}

HikRobot::~HikRobot()
{
  daemon_quit_ = true;
  if (daemon_thread_.joinable()) daemon_thread_.join();
  tools::logger()->info("HikRobot destructed.");
}

void HikRobot::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

void HikRobot::capture_start()
{
  capturing_ = false;
  capture_quit_ = false;
  stream_started_ = false;

  unsigned int ret;

  MV_CC_DEVICE_INFO_LIST device_list;
  ret = MV_CC_EnumDevices(MV_USB_DEVICE, &device_list);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_EnumDevices failed: {:#x}", ret);
    return;
  }

  if (device_list.nDeviceNum == 0) {
    tools::logger()->warn("Not found camera!");
    return;
  }

  ret = MV_CC_CreateHandle(&handle_, device_list.pDeviceInfo[0]);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_CreateHandle failed: {:#x}", ret);
    handle_ = nullptr;
    capture_release();
    return;
  }
  handle_created_ = true;

  ret = MV_CC_OpenDevice(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_OpenDevice failed: {:#x}", ret);
    capture_release();
    return;
  }
  device_opened_ = true;

  set_enum_value("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS);
  set_enum_value("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF);
  set_enum_value("GainAuto", MV_GAIN_MODE_OFF);
  set_float_value("ExposureTime", exposure_us_);
  set_float_value("Gain", gain_);
  MV_CC_SetFrameRate(handle_, 150);

  ret = MV_CC_StartGrabbing(handle_);
  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_StartGrabbing failed: {:#x}", ret);
    capture_release();
    return;
  }
  grabbing_ = true;
  stream_started_ = true;
  capturing_ = true;

  capture_thread_ = std::thread{[this] {
    tools::logger()->info("HikRobot's capture thread started.");

    MV_FRAME_OUT raw;
    int nodata_count = 0;

    while (!capture_quit_) {
      std::this_thread::sleep_for(1ms);
      if (capture_quit_) break;

      unsigned int ret;
      const unsigned int nMsec = 100;

      ret = MV_CC_GetImageBuffer(handle_, &raw, nMsec);
      if (ret == MV_E_NODATA) {
        ++nodata_count;
        if (nodata_count < MAX_CONSECUTIVE_NODATA) continue;
        tools::logger()->warn(
          "MV_CC_GetImageBuffer: {} consecutive MV_E_NODATA ({:#x}), restarting capture",
          nodata_count, ret);
        break;
      }
      if (ret != MV_OK) {
        tools::logger()->warn("MV_CC_GetImageBuffer failed: {:#x}", ret);
        break;
      }
      nodata_count = 0;

      // 时间戳从SDK交还缓冲后开始，不含曝光、设备缓存和USB/网络传输
      auto timestamp = std::chrono::steady_clock::now();
      // 成功取到缓冲后立即交给守卫；之后的Mat构造、像素转换或入队异常都会释放它
      FrameBufferGuard buffer{handle_, &raw};
      try {
        cv::Mat img(
          cv::Size(raw.stFrameInfo.nWidth, raw.stFrameInfo.nHeight), CV_8U, raw.pBufAddr);

        const auto & frame_info = raw.stFrameInfo;
        const auto pixel_type = frame_info.enPixelType;
        cv::Mat dst_image;
        const static std::unordered_map<MvGvspPixelType, cv::ColorConversionCodes> type_map = {
          {PixelType_Gvsp_BayerGR8, cv::COLOR_BayerGR2RGB},
          {PixelType_Gvsp_BayerRG8, cv::COLOR_BayerRG2RGB},
          {PixelType_Gvsp_BayerGB8, cv::COLOR_BayerGB2RGB},
          {PixelType_Gvsp_BayerBG8, cv::COLOR_BayerBG2RGB}};
        const auto type_it = type_map.find(pixel_type);
        if (type_it == type_map.end()) {
          // 未知像素格式不能抛异常逃出采集线程（会直接 std::terminate）
          tools::logger()->warn(
            "Unsupported pixel type: {:#x}", static_cast<unsigned int>(pixel_type));
          ret = buffer.release();
          if (ret != MV_OK)
            tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
          break;
        }
        cv::cvtColor(img, dst_image, type_it->second);
        // dst_image 拥有转换后的独立数据，入队后可安全归还SDK缓冲
        queue_.push({dst_image, timestamp});

        ret = buffer.release();
        if (ret != MV_OK) {
          tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
          break;
        }
      } catch (const std::exception & e) {
        // 转换/构造失败同样先归还SDK缓冲，不能让异常逃出采集线程
        tools::logger()->warn("Frame processing failed: {}", e.what());
        ret = buffer.release();
        if (ret != MV_OK)
          tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
        break;
      } catch (...) {
        tools::logger()->warn("Frame processing failed with unknown exception");
        ret = buffer.release();
        if (ret != MV_OK)
          tools::logger()->warn("MV_CC_FreeImageBuffer failed: {:#x}", ret);
        break;
      }
    }

    // 断流后清空单槽，避免重连前消费方拿到断流前残留的旧帧
    queue_.clear();
    capturing_ = false;
    tools::logger()->info("HikRobot's capture thread stopped.");
  }};
}

void HikRobot::capture_stop()
{
  capture_quit_ = true;
  if (capture_thread_.joinable()) capture_thread_.join();

  queue_.clear();
  capture_release();
}

void HikRobot::capture_release()
{
  // 只对实际到达的阶段调用SDK，避免打开失败时调用StopGrabbing等无关接口
  if (handle_ == nullptr) {
    handle_created_ = false;
    device_opened_ = false;
    grabbing_ = false;
    return;
  }

  unsigned int ret;

  if (grabbing_) {
    ret = MV_CC_StopGrabbing(handle_);
    if (ret != MV_OK) tools::logger()->warn("MV_CC_StopGrabbing failed: {:#x}", ret);
  }

  if (device_opened_) {
    ret = MV_CC_CloseDevice(handle_);
    if (ret != MV_OK) tools::logger()->warn("MV_CC_CloseDevice failed: {:#x}", ret);
  }

  if (handle_created_) {
    ret = MV_CC_DestroyHandle(handle_);
    if (ret != MV_OK) tools::logger()->warn("MV_CC_DestroyHandle failed: {:#x}", ret);
  }

  // 各步已经按顺序尽力执行；无论返回码如何都清空阶段位，避免重连复用旧句柄
  handle_ = nullptr;
  handle_created_ = false;
  device_opened_ = false;
  grabbing_ = false;
}

void HikRobot::set_float_value(const std::string & name, double value)
{
  unsigned int ret;

  ret = MV_CC_SetFloatValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetFloatValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_enum_value(const std::string & name, unsigned int value)
{
  unsigned int ret;

  ret = MV_CC_SetEnumValue(handle_, name.c_str(), value);

  if (ret != MV_OK) {
    tools::logger()->warn("MV_CC_SetEnumValue(\"{}\", {}) failed: {:#x}", name, value, ret);
    return;
  }
}

void HikRobot::set_vid_pid(const std::string & vid_pid)
{
  auto index = vid_pid.find(':');
  if (index == std::string::npos) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
    return;
  }

  auto vid_str = vid_pid.substr(0, index);
  auto pid_str = vid_pid.substr(index + 1);

  try {
    vid_ = std::stoi(vid_str, 0, 16);
    pid_ = std::stoi(pid_str, 0, 16);
  } catch (const std::exception &) {
    tools::logger()->warn("Invalid vid_pid: \"{}\"", vid_pid);
  }
}

void HikRobot::reset_usb() const
{
  if (vid_ == -1 || pid_ == -1) return;

  // https://github.com/ralight/usb-reset/blob/master/usb-reset.c
  auto handle = libusb_open_device_with_vid_pid(NULL, vid_, pid_);
  if (!handle) {
    tools::logger()->warn("Unable to open usb!");
    return;
  }

  if (libusb_reset_device(handle))
    tools::logger()->warn("Unable to reset usb!");
  else
    tools::logger()->info("Reset usb successfully :)");

  libusb_close(handle);
}

}  // namespace io

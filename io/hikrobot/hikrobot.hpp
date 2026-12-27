#ifndef IO__HIKROBOT_HPP
#define IO__HIKROBOT_HPP

#include <atomic>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "MvCameraControl.h"
#include "io/camera.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
class HikRobot : public CameraBase
{
public:
  HikRobot(double exposure_ms, double gain, const std::string & vid_pid);
  ~HikRobot() override;
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp) override;

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  double exposure_us_;
  double gain_;

  std::thread daemon_thread_;
  std::atomic<bool> daemon_quit_;

  void * handle_ = nullptr;
  std::thread capture_thread_;
  std::atomic<bool> capturing_;
  std::atomic<bool> capture_quit_;
  // 容量仍为1；处理变慢时丢弃队列里的旧帧，保留最新取回的帧
  tools::ThreadSafeQueue<CameraData, true> queue_;

  // 按实际已达阶段释放 SDK 资源，只对成功进入过的阶段调用对应接口
  bool handle_created_ = false;
  bool device_opened_ = false;
  bool grabbing_ = false;
  // 本次 capture_start 是否成功进入过采流（守护线程据此决定是否需要复位USB）
  bool stream_started_ = false;

  int vid_, pid_;

  void capture_start();
  void capture_stop();
  // 按 Stop -> Close -> Destroy 顺序释放相机句柄；每步失败只告警，绝不提前返回
  void capture_release();

  void set_float_value(const std::string & name, double value);
  void set_enum_value(const std::string & name, unsigned int value);

  void set_vid_pid(const std::string & vid_pid);
  void reset_usb() const;
};

}  // namespace io

#endif  // IO__HIKROBOT_HPP

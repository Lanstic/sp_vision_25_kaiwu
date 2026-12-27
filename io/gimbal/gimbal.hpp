#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>

#include "serial/serial.h"
#include "tools/thread_safe_queue.hpp"

namespace io
{
struct __attribute__((packed)) GimbalToVision
{
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 空闲, 1: 自瞄, 2: 小符, 3: 大符
  float q[4];    // wxyz顺序
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;  // 子弹累计发送次数
  uint16_t crc16;
};

static_assert(sizeof(GimbalToVision) <= 64);

struct __attribute__((packed)) VisionToGimbal
{
  uint8_t head[2] = {'S', 'P'};
  uint8_t mode;  // 0: 不控制, 1: 控制云台但不开火，2: 控制云台且开火
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  uint16_t crc16;
};

static_assert(sizeof(VisionToGimbal) <= 64);

enum class GimbalMode
{
  IDLE,        // 空闲
  AUTO_AIM,    // 自瞄
  SMALL_BUFF,  // 小符
  BIG_BUFF     // 大符
};

struct GimbalState
{
  // 收到下位机第一帧有效姿态遥测后才置true，防止启动时把全0状态当成真实目标姿态下发
  bool valid = false;
  // 最近一次有效IMU遥测的本机接收时间；消费方需据此判断遥测是否仍新鲜，valid本身不会因断流变false
  std::chrono::steady_clock::time_point stamp{};
  // 下位机回传的云台绝对角与角速度，角度单位为rad，速度单位为rad/s
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  // 0x5A遥测无有效弹速时使用配置中的bullet_speed_default
  float bullet_speed;
  // 当前0x5A遥测固定为0，不能作为真实发弹数使用
  uint16_t bullet_count;
};

class Gimbal
{
public:
  Gimbal(const std::string & config_path);

  ~Gimbal();

  GimbalMode mode() const;
  GimbalState state() const;
  std::string str(GimbalMode mode) const;
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);

  void send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc, bool fric_on = false);

  void send(io::VisionToGimbal VisionToGimbal);

private:
  serial::Serial serial_;

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;

  GimbalToVision rx_data_;
  VisionToGimbal tx_data_;

  GimbalMode mode_ = GimbalMode::IDLE;
  GimbalState state_{};
  // 最近一次有效 IMU 姿态：队列暂时没有可插值样本时兜底，避免阻塞相机主循环
  Eigen::Quaterniond last_q_ = Eigen::Quaterniond::Identity();
  tools::ThreadSafeQueue<std::tuple<Eigen::Quaterniond, std::chrono::steady_clock::time_point>>
    queue_{1000};

  // 检测到下位机 0x5A 协议后置位，后续改用该协议收发云台数据
  std::atomic<bool> protocol_5a_ = false;
  // 0x5A 协议暂不携带弹速时的后备值，可通过配置文件覆盖
  float bullet_speed_default_ = 22.0f;

  bool read(uint8_t * buffer, size_t size);
  void send_5a(bool control, bool fire, bool fric_on, float yaw, float pitch);
  void read_thread();
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP

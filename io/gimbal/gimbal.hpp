#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <deque>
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
  float yaw;
  float yaw_vel;
  float pitch;
  float pitch_vel;
  float bullet_speed;
  uint16_t bullet_count;

  // 0x5A 扩展遥测：电调在线状态 + 关节角 + 发射/云台电机反馈（供开火前电调自检与 Real2Sim 标定）
  bool robot_info_valid = false;
  bool shoot_telem_valid = false;
  uint8_t robot_info_state = 0U;
  uint16_t esc_online_mask = 0U;  // b0..3=CH1..4, b4=YAW, b5=PITCH, b6=TRIG, b7=FRIC_L, b8=FRIC_R
  uint8_t shoot_mode = 0U;
  uint8_t shoot_flags = 0U;       // b0=fric_ready, b1=fric_fault, b2=trig_jam_locked, b3=rc_ok, b4=ref_ok
  float joint_yaw = 0.0f;
  float joint_pitch = 0.0f;
  float joint_yaw_set = 0.0f;
  float joint_pitch_set = 0.0f;
  int16_t fric1_rpm = 0;
  int16_t fric2_rpm = 0;
  int16_t trig_rpm = 0;
  int16_t yaw_current = 0;
  int16_t pitch_current = 0;
  int16_t fric1_current = 0;
  int16_t fric2_current = 0;
  int16_t trig_current = 0;
  uint8_t fric1_temp = 0U;
  uint8_t fric2_temp = 0U;
  uint8_t yaw_temp = 0U;
  uint8_t pitch_temp = 0U;
  uint32_t imu_rx_count = 0U;
  uint32_t robot_info_rx_count = 0U;
  uint32_t shoot_telem_rx_count = 0U;
  int64_t shoot_telem_age_ms = 999999;
};

static constexpr uint16_t ESC_BIT_CH1 = (1U << 0);
static constexpr uint16_t ESC_BIT_CH2 = (1U << 1);
static constexpr uint16_t ESC_BIT_CH3 = (1U << 2);
static constexpr uint16_t ESC_BIT_CH4 = (1U << 3);
static constexpr uint16_t ESC_BIT_YAW = (1U << 4);
static constexpr uint16_t ESC_BIT_PITCH = (1U << 5);
static constexpr uint16_t ESC_BIT_TRIG = (1U << 6);
static constexpr uint16_t ESC_BIT_FRIC_L = (1U << 7);
static constexpr uint16_t ESC_BIT_FRIC_R = (1U << 8);
static constexpr uint16_t ESC_MASK_FIRE_CRITICAL =
  ESC_BIT_YAW | ESC_BIT_PITCH | ESC_BIT_TRIG | ESC_BIT_FRIC_L | ESC_BIT_FRIC_R;
static constexpr uint16_t ESC_MASK_CHASSIS_ALL =
  ESC_BIT_CH1 | ESC_BIT_CH2 | ESC_BIT_CH3 | ESC_BIT_CH4;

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
  std::chrono::steady_clock::time_point last_shoot_telem_tp_{};
  Eigen::Quaterniond last_q_ = Eigen::Quaterniond::Identity();
  std::deque<std::tuple<Eigen::Quaterniond, std::chrono::steady_clock::time_point>> history_;

  // 检测到下位机 0x5A 协议后置位，后续改用该协议收发云台数据
  std::atomic<bool> protocol_5a_ = false;
  // 0x5A 协议暂不携带弹速时的后备值，可通过配置文件覆盖
  float bullet_speed_default_ = 22.0f;

  bool read(uint8_t * buffer, size_t size);
  void send_5a(
    bool control, bool fire, bool fric_on, float yaw, float pitch, float yaw_vel = 0.0f,
    float pitch_vel = 0.0f, float yaw_acc = 0.0f, float pitch_acc = 0.0f);
  void read_thread();
  void reconnect();
};

}  // namespace io

#endif  // IO__GIMBAL_HPP

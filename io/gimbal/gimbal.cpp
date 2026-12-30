#include "gimbal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "tools/crc.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
namespace
{
constexpr uint8_t ROBOT_COMM_SOF = 0x5AU;
constexpr uint8_t ROBOT_COMM_CMD_ID = 0x01U;
constexpr uint8_t ROBOT_COMM_IMU_ID = 0x02U;
constexpr uint8_t ROBOT_COMM_ROBOT_INFO_ID = 0x03U;
constexpr uint8_t ROBOT_COMM_JOINT_STATE_ID = 0x0CU;
constexpr uint8_t ROBOT_COMM_SHOOT_TELEMETRY_ID = 0x0DU;
constexpr uint8_t ROBOT_COMM_CMD_DATA_SIZE = 43U;
constexpr uint8_t ROBOT_COMM_MAX_DATA_SIZE = 200U;

struct __attribute__((packed)) RobotCommHeader
{
  uint8_t sof;
  uint8_t len;
  uint8_t id;
  uint8_t crc8;
};

struct __attribute__((packed)) RobotCommImu
{
  RobotCommHeader header;
  uint32_t timestamp;
  float yaw;
  float pitch;
  float roll;
  float yaw_vel;
  float pitch_vel;
  float roll_vel;
  uint16_t crc16;
};

struct __attribute__((packed)) RobotCommControl
{
  RobotCommHeader header;
  uint32_t timestamp;
  float vx;
  float vy;
  float wz;
  float chassis_roll;
  float chassis_pitch;
  float chassis_yaw;
  float leg_length;
  float pitch;
  float yaw;
  uint8_t fire;
  uint8_t fric_on;
  uint8_t tracking;
  uint16_t crc16;
};

struct __attribute__((packed)) RobotCommRobotInfo
{
  RobotCommHeader header;
  uint32_t timestamp;
  uint16_t type;
  uint8_t state;
  uint16_t crc16;
};

struct __attribute__((packed)) RobotCommJoint
{
  RobotCommHeader header;
  uint32_t timestamp;
  float pitch;
  float yaw;
  float pitch_set;
  float yaw_set;
  uint16_t crc16;
};

struct __attribute__((packed)) RobotCommShootTelemetry
{
  RobotCommHeader header;
  uint32_t timestamp;
  int16_t fric1_rpm;
  int16_t fric2_rpm;
  int16_t trig_rpm;
  int16_t yaw_current;
  int16_t pitch_current;
  int16_t fric1_current;
  int16_t fric2_current;
  int16_t trig_current;
  uint8_t fric1_temp;
  uint8_t fric2_temp;
  uint8_t yaw_temp;
  uint8_t pitch_temp;
  uint16_t esc_online_mask;
  uint8_t shoot_mode;
  uint8_t shoot_flags;
  uint16_t crc16;
};

static_assert(sizeof(RobotCommImu) == 34U);
static_assert(sizeof(RobotCommRobotInfo) == 13U);
static_assert(sizeof(RobotCommJoint) == 26U);
static_assert(sizeof(RobotCommShootTelemetry) == 34U);
static_assert(sizeof(RobotCommControl) == 49U);

Eigen::Quaterniond euler_to_quaternion(float yaw, float pitch, float roll)
{
  // 与下位机 INS 的标准 ZYX 欧拉角顺序保持一致，避免视觉世界系整体偏转
  return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
}
}  // namespace

Gimbal::Gimbal(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto com_port = tools::read<std::string>(yaml, "com_port");
  if (yaml["bullet_speed_default"]) {
    bullet_speed_default_ = yaml["bullet_speed_default"].as<float>();
  }

  auto timeout = serial::Timeout::simpleTimeout(100);

  try {
    serial_.setPort(com_port);
    serial_.setTimeout(timeout);
    serial_.open();
  } catch (const std::exception & e) {
    tools::logger()->error("[Gimbal] Failed to open serial: {}", e.what());
    exit(1);
  }

  thread_ = std::thread(&Gimbal::read_thread, this);

  tools::logger()->info("[Gimbal] Waiting for first frame...");
}

Gimbal::~Gimbal()
{
  quit_ = true;
  if (thread_.joinable()) thread_.join();
  serial_.close();
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  GimbalState copy = state_;
  if (copy.shoot_telem_valid) {
    copy.shoot_telem_age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - last_shoot_telem_tp_)
                                .count();
  } else {
    copy.shoot_telem_age_ms = 999999;
  }
  return copy;
}

std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (history_.empty()) return last_q_;
  if (t <= std::get<1>(history_.front())) return std::get<0>(history_.front());
  if (t >= std::get<1>(history_.back())) return std::get<0>(history_.back());

  // Reverse scan: t is almost always near the newest samples
  for (size_t i = history_.size() - 1; i > 0; --i) {
    const auto & [q_a, t_a] = history_[i - 1];
    const auto & [q_b, t_b] = history_[i];
    if (t_a <= t && t <= t_b) {
      double dt_ab = std::chrono::duration<double>(t_b - t_a).count();
      if (dt_ab <= 1e-9) return q_b;
      double k = std::chrono::duration<double>(t - t_a).count() / dt_ab;
      return q_a.slerp(k, q_b).normalized();
    }
  }
  return last_q_;
}

void Gimbal::send(io::VisionToGimbal VisionToGimbal)
{
  if (protocol_5a_) {
    send_5a(
      VisionToGimbal.mode != 0, false, false, VisionToGimbal.yaw, VisionToGimbal.pitch,
      VisionToGimbal.yaw_vel, VisionToGimbal.pitch_vel, VisionToGimbal.yaw_acc,
      VisionToGimbal.pitch_acc);
    return;
  }

  tx_data_.mode = VisionToGimbal.mode;
  tx_data_.yaw = VisionToGimbal.yaw;
  tx_data_.yaw_vel = VisionToGimbal.yaw_vel;
  tx_data_.yaw_acc = VisionToGimbal.yaw_acc;
  tx_data_.pitch = VisionToGimbal.pitch;
  tx_data_.pitch_vel = VisionToGimbal.pitch_vel;
  tx_data_.pitch_acc = VisionToGimbal.pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc, bool fric_on)
{
  if (protocol_5a_) {
    send_5a(control, fire, fric_on, yaw, pitch, yaw_vel, pitch_vel, yaw_acc, pitch_acc);
    return;
  }

  tx_data_.mode = control ? (fire ? 2 : 1) : 0;
  tx_data_.yaw = yaw;
  tx_data_.yaw_vel = yaw_vel;
  tx_data_.yaw_acc = yaw_acc;
  tx_data_.pitch = pitch;
  tx_data_.pitch_vel = pitch_vel;
  tx_data_.pitch_acc = pitch_acc;
  tx_data_.crc16 = tools::get_crc16(
    reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_) - sizeof(tx_data_.crc16));

  try {
    serial_.write(reinterpret_cast<uint8_t *>(&tx_data_), sizeof(tx_data_));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write serial: {}", e.what());
  }
}

void Gimbal::send_5a(
  bool control, bool fire, bool fric_on, float yaw, float pitch, float yaw_vel, float pitch_vel,
  float yaw_acc, float pitch_acc)
{
  RobotCommControl frame{};
  frame.header.sof = ROBOT_COMM_SOF;
  frame.header.len = ROBOT_COMM_CMD_DATA_SIZE;
  frame.header.id = ROBOT_COMM_CMD_ID;

  // 下位机只要求时间戳非零；统一使用本机单调时钟毫秒值避免整帧被当作心跳
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  frame.timestamp =
    static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
  if (frame.timestamp == 0U) frame.timestamp = 1U;

  // 自瞄程序不接管底盘，速度字段保持为零；复用未使用的底盘姿态字段传递云台前馈：
  // chassis_yaw/chassis_pitch -> yaw_vel/pitch_vel (rad/s)
  // chassis_roll/leg_length   -> yaw_acc/pitch_acc (rad/s^2)
  frame.vx = 0.0F;
  frame.vy = 0.0F;
  frame.wz = 0.0F;
  frame.chassis_roll =
    (control && std::isfinite(yaw_acc)) ? std::clamp(yaw_acc, -40.0F, 40.0F) : 0.0F;
  frame.chassis_pitch =
    (control && std::isfinite(pitch_vel)) ? std::clamp(pitch_vel, -10.0F, 10.0F) : 0.0F;
  frame.chassis_yaw =
    (control && std::isfinite(yaw_vel)) ? std::clamp(yaw_vel, -10.0F, 10.0F) : 0.0F;
  frame.leg_length =
    (control && std::isfinite(pitch_acc)) ? std::clamp(pitch_acc, -60.0F, 60.0F) : 0.0F;

  if (control) {
    frame.pitch = pitch;
    frame.yaw = yaw;
  } else {
    // NaN 会让下位机判定云台字段无效并释放控制，停止发送时不会把云台拉回零位
    frame.pitch = std::numeric_limits<float>::quiet_NaN();
    frame.yaw = std::numeric_limits<float>::quiet_NaN();
  }

  frame.fire = (control && fric_on && fire) ? 1U : 0U;
  frame.fric_on = (control && fric_on) ? 1U : 0U;
  frame.tracking = 0U;

  // CRC8 覆盖帧头前三字节，CRC16 覆盖除末尾校验外的整帧
  frame.header.crc8 =
    tools::get_crc8(reinterpret_cast<const uint8_t *>(&frame), sizeof(RobotCommHeader) - 1U);
  frame.crc16 = tools::get_crc16(
    reinterpret_cast<const uint8_t *>(&frame), sizeof(frame) - sizeof(frame.crc16));

  try {
    serial_.write(reinterpret_cast<const uint8_t *>(&frame), sizeof(frame));
  } catch (const std::exception & e) {
    tools::logger()->warn("[Gimbal] Failed to write 0x5A frame: {}", e.what());
  }
}

bool Gimbal::read(uint8_t * buffer, size_t size)
{
  try {
    return serial_.read(buffer, size) == size;
  } catch (const std::exception & e) {
    // tools::logger()->warn("[Gimbal] Failed to read serial: {}", e.what());
    return false;
  }
}

void Gimbal::read_thread()
{
  tools::logger()->info("[Gimbal] read_thread started.");
  int error_count = 0;
  uint8_t head = 0;

  while (!quit_) {
    if (error_count > 5000) {
      error_count = 0;
      tools::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    if (!read(&head, 1)) {
      error_count++;
      continue;
    }

    // 下位机 0x5A 协议：5A | len | id | crc8 | data | crc16
    if (head == ROBOT_COMM_SOF) {
      uint8_t len = 0;
      if (!read(&len, 1)) {
        error_count++;
        continue;
      }

      if (len == 0U || len > ROBOT_COMM_MAX_DATA_SIZE) {
        error_count++;
        continue;
      }

      std::vector<uint8_t> buffer(static_cast<size_t>(len) + 6U, 0U);
      buffer[0] = ROBOT_COMM_SOF;
      buffer[1] = len;
      if (!read(buffer.data() + 2, buffer.size() - 2U)) {
        error_count++;
        continue;
      }

      if (!tools::check_crc8(buffer.data(), sizeof(RobotCommHeader)) ||
          !tools::check_crc16(buffer.data(), buffer.size())) {
        tools::logger()->debug("[Gimbal] 0x5A CRC check failed.");
        continue;
      }

      if (!protocol_5a_) {
        protocol_5a_ = true;
        tools::logger()->info("[Gimbal] 0x5A protocol detected.");
      }

      if (buffer[2] == ROBOT_COMM_IMU_ID && buffer.size() == sizeof(RobotCommImu)) {
        RobotCommImu imu;
        std::memcpy(&imu, buffer.data(), sizeof(imu));

        // 下位机时间戳是 STM32 毫秒计时，不与 Jetson 单调时钟同步，因此按本机收帧时刻入队
        const auto receive_time = std::chrono::steady_clock::now();
        const Eigen::Quaterniond attitude =
          euler_to_quaternion(imu.yaw, imu.pitch, imu.roll).normalized();
        std::lock_guard<std::mutex> lock(mutex_);
        history_.push_back({attitude, receive_time});
        if (history_.size() > 250) history_.pop_front();
        last_q_ = attitude;
        state_.yaw = imu.yaw;
        // sentry_ctrl send_imu() maps gyro[0](wx)->yaw_vel and gyro[2](wz)->roll_vel;
        // recover world-aligned yaw rate using gimbal_task.c formula: cos(p)*wz - sin(p)*wx
        state_.yaw_vel = std::cos(imu.pitch) * imu.roll_vel - std::sin(imu.pitch) * imu.yaw_vel;
        state_.pitch = imu.pitch;
        state_.pitch_vel = imu.pitch_vel;
        state_.bullet_speed = bullet_speed_default_;
        state_.bullet_count = 0U;
        state_.imu_rx_count++;
        mode_ = GimbalMode::AUTO_AIM;
      } else if (
        buffer[2] == ROBOT_COMM_ROBOT_INFO_ID && buffer.size() == sizeof(RobotCommRobotInfo)) {
        RobotCommRobotInfo info;
        std::memcpy(&info, buffer.data(), sizeof(info));
        std::lock_guard<std::mutex> lock(mutex_);
        state_.robot_info_valid = true;
        state_.robot_info_state = info.state;
        state_.robot_info_rx_count++;
        if (!state_.shoot_telem_valid) {
          uint16_t fallback_mask = 0U;
          if (info.state & 0x01U) fallback_mask |= ESC_MASK_CHASSIS_ALL;
          if (info.state & 0x40U) fallback_mask |= ESC_BIT_YAW;
          if (info.state & 0x80U) fallback_mask |= ESC_BIT_PITCH;
          if ((info.state & 0x02U) && !(info.state & 0xC0U)) {
            fallback_mask |= (ESC_BIT_YAW | ESC_BIT_PITCH);
          }
          if (info.state & 0x04U) fallback_mask |= ESC_BIT_TRIG;
          if (info.state & 0x08U) fallback_mask |= ESC_BIT_FRIC_L;
          if (info.state & 0x10U) fallback_mask |= ESC_BIT_FRIC_R;
          state_.esc_online_mask = fallback_mask;
        }
      } else if (
        buffer[2] == ROBOT_COMM_JOINT_STATE_ID && buffer.size() == sizeof(RobotCommJoint)) {
        RobotCommJoint joint;
        std::memcpy(&joint, buffer.data(), sizeof(joint));
        std::lock_guard<std::mutex> lock(mutex_);
        state_.joint_pitch = joint.pitch;
        state_.joint_yaw = joint.yaw;
        state_.joint_pitch_set = joint.pitch_set;
        state_.joint_yaw_set = joint.yaw_set;
      } else if (
        buffer[2] == ROBOT_COMM_SHOOT_TELEMETRY_ID &&
        buffer.size() == sizeof(RobotCommShootTelemetry)) {
        RobotCommShootTelemetry st;
        std::memcpy(&st, buffer.data(), sizeof(st));
        const auto receive_time = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mutex_);
        state_.shoot_telem_valid = true;
        state_.esc_online_mask = st.esc_online_mask;
        state_.shoot_mode = st.shoot_mode;
        state_.shoot_flags = st.shoot_flags;
        state_.fric1_rpm = st.fric1_rpm;
        state_.fric2_rpm = st.fric2_rpm;
        state_.trig_rpm = st.trig_rpm;
        state_.yaw_current = st.yaw_current;
        state_.pitch_current = st.pitch_current;
        state_.fric1_current = st.fric1_current;
        state_.fric2_current = st.fric2_current;
        state_.trig_current = st.trig_current;
        state_.fric1_temp = st.fric1_temp;
        state_.fric2_temp = st.fric2_temp;
        state_.yaw_temp = st.yaw_temp;
        state_.pitch_temp = st.pitch_temp;
        state_.shoot_telem_rx_count++;
        last_shoot_telem_tp_ = receive_time;
      }

      error_count = 0;
      continue;
    }

    if (head != 'S') continue;

    uint8_t second = 0;
    if (!read(&second, 1)) {
      error_count++;
      continue;
    }

    if (second != 'P') continue;

    auto t = std::chrono::steady_clock::now();

    rx_data_.head[0] = 'S';
    rx_data_.head[1] = 'P';

    if (!read(
          reinterpret_cast<uint8_t *>(&rx_data_) + sizeof(rx_data_.head),
          sizeof(rx_data_) - sizeof(rx_data_.head))) {
      error_count++;
      continue;
    }

    if (!tools::check_crc16(reinterpret_cast<uint8_t *>(&rx_data_), sizeof(rx_data_))) {
      tools::logger()->debug("[Gimbal] CRC16 check failed.");
      continue;
    }

    error_count = 0;
    Eigen::Quaterniond q(rx_data_.q[0], rx_data_.q[1], rx_data_.q[2], rx_data_.q[3]);
    std::lock_guard<std::mutex> lock(mutex_);
    history_.push_back({q, t});
    if (history_.size() > 250) history_.pop_front();

    state_.yaw = rx_data_.yaw;
    state_.yaw_vel = rx_data_.yaw_vel;
    state_.pitch = rx_data_.pitch;
    state_.pitch_vel = rx_data_.pitch_vel;
    state_.bullet_speed = rx_data_.bullet_speed;
    state_.bullet_count = rx_data_.bullet_count;

    switch (rx_data_.mode) {
      case 0:
        mode_ = GimbalMode::IDLE;
        break;
      case 1:
        mode_ = GimbalMode::AUTO_AIM;
        break;
      case 2:
        mode_ = GimbalMode::SMALL_BUFF;
        break;
      case 3:
        mode_ = GimbalMode::BIG_BUFF;
        break;
      default:
        mode_ = GimbalMode::IDLE;
        tools::logger()->warn("[Gimbal] Invalid mode: {}", rx_data_.mode);
        break;
    }
  }

  tools::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::reconnect()
{
  int max_retry_count = 10;
  for (int i = 0; i < max_retry_count && !quit_; ++i) {
    tools::logger()->warn("[Gimbal] Reconnecting serial, attempt {}/{}...", i + 1, max_retry_count);
    try {
      serial_.close();
      std::this_thread::sleep_for(std::chrono::seconds(1));
    } catch (...) {
    }

    try {
      serial_.open();  // 尝试重新打开
      { std::lock_guard<std::mutex> lock(mutex_); history_.clear(); }
      tools::logger()->info("[Gimbal] Reconnected serial successfully.");
      break;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Reconnect failed: {}", e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
}

}  // namespace io

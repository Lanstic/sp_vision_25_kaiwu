#ifndef IO__GIMBAL__PROTOCOL_HPP
#define IO__GIMBAL__PROTOCOL_HPP

#include <cstdint>
#include <string>

namespace io
{
// 旧版ASCII协议命令；0x5A二进制链路不调用此序列化器，保留用于兼容与单元测试
struct VisionToGimbal
{
  uint8_t mode;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
};

// 生成带CRC16的ASCII云台命令帧
std::string serialize_vision_to_gimbal(const VisionToGimbal & command);

}  // namespace io

#endif  // IO__GIMBAL__PROTOCOL_HPP

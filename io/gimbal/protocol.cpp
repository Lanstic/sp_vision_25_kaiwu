#include "protocol.hpp"

#include <iomanip>
#include <locale>
#include <sstream>

#include "tools/crc.hpp"

namespace io
{
std::string serialize_vision_to_gimbal(const VisionToGimbal & command)
{
  // 固定使用经典区域设置，避免不同机器的小数点符号改变协议内容
  std::ostringstream payload;
  payload.imbue(std::locale::classic());
  payload << "SP,mode:" << static_cast<unsigned>(command.mode)
          << std::fixed << std::setprecision(6)
          << ",yaw:" << command.yaw
          << ",yaw_vel:" << command.yaw_vel
          << ",yaw_acc:" << command.yaw_acc
          << ",pitch:" << command.pitch
          << ",pitch_vel:" << command.pitch_vel
          << ",pitch_acc:" << command.pitch_acc;

  const auto payload_text = payload.str();
  // CRC只覆盖载荷文本，不包含星号和十六进制校验文本
  const auto crc = tools::get_crc16(
    reinterpret_cast<const uint8_t *>(payload_text.data()),
    static_cast<uint32_t>(payload_text.size()));

  std::ostringstream frame;
  // 输出四位大写十六进制CRC16和CRLF帧尾
  frame.imbue(std::locale::classic());
  frame << payload_text << '*'
        << std::uppercase << std::hex << std::setfill('0') << std::setw(4) << crc << "\r\n";
  return frame.str();
}

}  // namespace io

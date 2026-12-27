use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ProtocolError {
    #[error("frame has wrong length: {0}")]
    WrongLength(usize),
    #[error("frame has an invalid header or id")]
    InvalidHeader,
    #[error("CRC8 mismatch")]
    Crc8,
    #[error("CRC16 mismatch")]
    Crc16,
    #[error("unsupported data length {length} for id {id}")]
    UnsupportedFrame { id: u8, length: u8 },
}

/// CRC-16/CCITT reflected (poly 0x8408, init 0xffff), low byte first on wire.
pub fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xffff;
    for &byte in data {
        crc ^= byte as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x8408
            } else {
                crc >> 1
            };
        }
    }
    crc
}

/// CRC-8/MAXIM reflected (poly 0x8c, init 0xff). The reference's table is equivalent.
pub fn crc8(data: &[u8]) -> u8 {
    let mut crc: u8 = 0xff;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x8c
            } else {
                crc >> 1
            };
        }
    }
    crc
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VisionToGimbal {
    pub mode: u8,
    pub yaw: f32,
    pub yaw_vel: f32,
    pub yaw_acc: f32,
    pub pitch: f32,
    pub pitch_vel: f32,
    pub pitch_acc: f32,
}

/// Legacy ASCII control frame including CRC16 and CRLF, byte-for-byte compatible with the source.
pub fn encode_ascii(command: &VisionToGimbal) -> String {
    let payload = format!(
        "SP,mode:{},yaw:{:.6},yaw_vel:{:.6},yaw_acc:{:.6},pitch:{:.6},pitch_vel:{:.6},pitch_acc:{:.6}",
        command.mode, command.yaw, command.yaw_vel, command.yaw_acc, command.pitch,
        command.pitch_vel, command.pitch_acc
    );
    let checksum = crc16(payload.as_bytes());
    format!("{payload}*{checksum:04X}\r\n")
}

pub const ROBOT_SOF: u8 = 0x5a;
pub const ROBOT_CMD_ID: u8 = 0x01;
pub const ROBOT_IMU_ID: u8 = 0x02;
pub const ROBOT_CMD_DATA_LEN: u8 = 43;
pub const ROBOT_IMU_DATA_LEN: u8 = 28;
pub const ROBOT_CONTROL_LEN: usize = 49;
pub const ROBOT_IMU_LEN: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobotControl {
    pub timestamp: u32,
    pub vx: f32,
    pub vy: f32,
    pub wz: f32,
    pub chassis_roll: f32,
    pub chassis_pitch: f32,
    pub chassis_yaw: f32,
    pub leg_length: f32,
    pub pitch: f32,
    pub yaw: f32,
    pub fire: bool,
    pub fric_on: bool,
    pub tracking: bool,
}

impl RobotControl {
    /// Construct a non-chassis-controlling command. Inactive yaw/pitch are quiet NaN so
    /// the MCU releases rather than drives toward zero. Timestamp zero is normalized to one.
    pub fn logical(
        timestamp: u32,
        control: bool,
        fire: bool,
        fric_on: bool,
        yaw: f32,
        pitch: f32,
    ) -> Result<Self, ProtocolError> {
        if control && (!yaw.is_finite() || !pitch.is_finite()) {
            return Err(ProtocolError::InvalidHeader);
        }
        let ts = if timestamp == 0 { 1 } else { timestamp };
        Ok(Self {
            timestamp: ts,
            vx: 0.0,
            vy: 0.0,
            wz: 0.0,
            chassis_roll: 0.0,
            chassis_pitch: 0.0,
            chassis_yaw: 0.0,
            leg_length: 0.0,
            pitch: if control { pitch } else { f32::NAN },
            yaw: if control { yaw } else { f32::NAN },
            fire: control && fire,
            fric_on: control && fric_on,
            tracking: false,
        })
    }
}

pub fn encode_robot_control(frame: &RobotControl) -> [u8; ROBOT_CONTROL_LEN] {
    let mut b = [0u8; ROBOT_CONTROL_LEN];
    b[0] = ROBOT_SOF;
    b[1] = ROBOT_CMD_DATA_LEN;
    b[2] = ROBOT_CMD_ID;
    b[4..8].copy_from_slice(&frame.timestamp.to_le_bytes());
    let floats = [
        frame.vx,
        frame.vy,
        frame.wz,
        frame.chassis_roll,
        frame.chassis_pitch,
        frame.chassis_yaw,
        frame.leg_length,
        frame.pitch,
        frame.yaw,
    ];
    for (i, value) in floats.iter().enumerate() {
        b[8 + i * 4..12 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    b[44] = u8::from(frame.fire);
    b[45] = u8::from(frame.fric_on);
    b[46] = u8::from(frame.tracking);
    b[3] = crc8(&b[..3]);
    let checksum = crc16(&b[..47]);
    b[47..49].copy_from_slice(&checksum.to_le_bytes());
    b
}

pub fn decode_robot_control(bytes: &[u8]) -> Result<RobotControl, ProtocolError> {
    if bytes.len() != ROBOT_CONTROL_LEN {
        return Err(ProtocolError::WrongLength(bytes.len()));
    }
    if bytes[0] != ROBOT_SOF || bytes[1] != ROBOT_CMD_DATA_LEN || bytes[2] != ROBOT_CMD_ID {
        return Err(ProtocolError::InvalidHeader);
    }
    if crc8(&bytes[..3]) != bytes[3] {
        return Err(ProtocolError::Crc8);
    }
    let expected = u16::from_le_bytes([bytes[47], bytes[48]]);
    if crc16(&bytes[..47]) != expected {
        return Err(ProtocolError::Crc16);
    }
    let f = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    Ok(RobotControl {
        timestamp: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        vx: f(8),
        vy: f(12),
        wz: f(16),
        chassis_roll: f(20),
        chassis_pitch: f(24),
        chassis_yaw: f(28),
        leg_length: f(32),
        pitch: f(36),
        yaw: f(40),
        fire: bytes[44] != 0,
        fric_on: bytes[45] != 0,
        tracking: bytes[46] != 0,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RobotImu {
    pub timestamp: u32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub yaw_vel: f32,
    pub pitch_vel: f32,
    pub roll_vel: f32,
}

pub fn encode_robot_imu(frame: &RobotImu) -> [u8; ROBOT_IMU_LEN] {
    let mut b = [0u8; ROBOT_IMU_LEN];
    b[0] = ROBOT_SOF;
    b[1] = ROBOT_IMU_DATA_LEN;
    b[2] = ROBOT_IMU_ID;
    b[4..8].copy_from_slice(&frame.timestamp.to_le_bytes());
    for (i, value) in [
        frame.yaw,
        frame.pitch,
        frame.roll,
        frame.yaw_vel,
        frame.pitch_vel,
        frame.roll_vel,
    ]
    .iter()
    .enumerate()
    {
        b[8 + i * 4..12 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    b[3] = crc8(&b[..3]);
    let checksum = crc16(&b[..32]);
    b[32..34].copy_from_slice(&checksum.to_le_bytes());
    b
}

pub fn decode_robot_imu(bytes: &[u8]) -> Result<RobotImu, ProtocolError> {
    if bytes.len() != ROBOT_IMU_LEN {
        return Err(ProtocolError::WrongLength(bytes.len()));
    }
    if bytes[0] != ROBOT_SOF || bytes[2] != ROBOT_IMU_ID || bytes[1] != ROBOT_IMU_DATA_LEN {
        return Err(ProtocolError::InvalidHeader);
    }
    if crc8(&bytes[..3]) != bytes[3] {
        return Err(ProtocolError::Crc8);
    }
    if crc16(&bytes[..32]) != u16::from_le_bytes([bytes[32], bytes[33]]) {
        return Err(ProtocolError::Crc16);
    }
    let f = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
    Ok(RobotImu {
        timestamp: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        yaw: f(8),
        pitch: f(12),
        roll: f(16),
        yaw_vel: f(20),
        pitch_vel: f(24),
        roll_vel: f(28),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireEvent {
    Control([u8; ROBOT_CONTROL_LEN]),
    Imu([u8; ROBOT_IMU_LEN]),
    Other { id: u8, payload_len: u8 },
}
pub const MAX_WIRE_DATA: usize = 80;

/// Incremental stream splitter. It resynchronizes on SOF, validates header length/CRC8,
/// then waits for the full body and validates CRC16. Malformed headers are skipped by one byte.
pub fn split_frames(stream: &mut Vec<u8>) -> Vec<WireEvent> {
    let mut out = Vec::new();
    loop {
        let Some(start) = stream.iter().position(|&b| b == ROBOT_SOF) else {
            stream.clear();
            break;
        };
        if start > 0 {
            stream.drain(..start);
        }
        if stream.len() < 4 {
            break;
        }
        let data_len = stream[1] as usize;
        let id = stream[2];
        if data_len > MAX_WIRE_DATA || crc8(&stream[..3]) != stream[3] {
            stream.remove(0);
            continue;
        }
        let total = 4 + data_len + 2;
        if stream.len() < total {
            break;
        }
        let frame = stream[..total].to_vec();
        let expected = u16::from_le_bytes([frame[total - 2], frame[total - 1]]);
        if crc16(&frame[..total - 2]) != expected {
            stream.remove(0);
            continue;
        }
        match (id, data_len) {
            (ROBOT_CMD_ID, 43) => {
                let mut a = [0u8; 49];
                a.copy_from_slice(&frame);
                out.push(WireEvent::Control(a));
            }
            (ROBOT_IMU_ID, 28) => {
                let mut a = [0u8; 34];
                a.copy_from_slice(&frame);
                out.push(WireEvent::Imu(a));
            }
            _ => out.push(WireEvent::Other {
                id,
                payload_len: data_len as u8,
            }),
        }
        stream.drain(..total);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ascii_golden_frames() {
        let cmd = VisionToGimbal {
            mode: 1,
            yaw: 0.12,
            yaw_vel: 0.03,
            yaw_acc: 0.5,
            pitch: -0.08,
            pitch_vel: 0.01,
            pitch_acc: 0.2,
        };
        assert_eq!(encode_ascii(&cmd), "SP,mode:1,yaw:0.120000,yaw_vel:0.030000,yaw_acc:0.500000,pitch:-0.080000,pitch_vel:0.010000,pitch_acc:0.200000*338C\r\n");
        assert_eq!(encode_ascii(&VisionToGimbal::default()), "SP,mode:0,yaw:0.000000,yaw_vel:0.000000,yaw_acc:0.000000,pitch:0.000000,pitch_vel:0.000000,pitch_acc:0.000000*78DC\r\n");
    }
    #[test]
    fn robot_control_round_trip_and_safety_bits() {
        let c = RobotControl::logical(0, true, true, true, 0.25, -0.1).unwrap();
        let bytes = encode_robot_control(&c);
        assert_eq!(bytes.len(), 49);
        assert_eq!(bytes[1], 43);
        assert_eq!(bytes[0], 0x5a);
        assert_eq!(bytes[4..8], 1u32.to_le_bytes());
        let d = decode_robot_control(&bytes).unwrap();
        assert_eq!(d, c);
        let mut bad = bytes;
        bad[12] ^= 1;
        assert_eq!(decode_robot_control(&bad), Err(ProtocolError::Crc16));
        let inactive = RobotControl::logical(7, false, true, true, 0.25, 0.2).unwrap();
        let encoded = encode_robot_control(&inactive);
        let decoded = decode_robot_control(&encoded).unwrap();
        assert!(
            decoded.yaw.is_nan() && decoded.pitch.is_nan() && !decoded.fire && !decoded.fric_on
        );
    }
    #[test]
    fn splitter_handles_fragments_noise_and_bad_crc() {
        let a =
            encode_robot_control(&RobotControl::logical(10, true, false, true, 0.1, 0.2).unwrap());
        let b = encode_robot_imu(&RobotImu {
            timestamp: 11,
            yaw: 0.1,
            pitch: -0.2,
            roll: 0.3,
            yaw_vel: 1.0,
            pitch_vel: 2.0,
            roll_vel: 3.0,
        });
        let mut stream = vec![0x00, 0x5a, 0xff];
        stream.extend_from_slice(&a[..17]);
        assert!(split_frames(&mut stream).is_empty());
        stream.extend_from_slice(&a[17..]);
        stream.extend_from_slice(&b);
        let events = split_frames(&mut stream);
        assert_eq!(events.len(), 2);
        assert!(stream.is_empty());
        assert_eq!(events[0], WireEvent::Control(a));
        assert_eq!(events[1], WireEvent::Imu(b));
        let mut corrupted = a;
        corrupted[10] ^= 0x40;
        let mut s = corrupted.to_vec();
        s.extend_from_slice(&b);
        let events = split_frames(&mut s);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WireEvent::Imu(_)));
    }
}

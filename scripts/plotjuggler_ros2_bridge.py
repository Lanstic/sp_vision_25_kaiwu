#!/usr/bin/env python3
"""
Lightweight UDP (9870, Tongji Plotter JSON) -> ROS 2 JointState (/autoaim/telemetry) bridge.
Run on Jetson with RMW_IMPLEMENTATION=rmw_fastrtps_cpp so remote PC PlotJuggler receives
all autoaim/MPC/EKF/gimbal curves over LAN with zero GUI overhead on Jetson.
"""
import argparse
import json
import socket
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState


class PlotJugglerBridge(Node):
    def __init__(self, listen_host: str, listen_port: int, topic: str):
        super().__init__("autoaim_plotjuggler_bridge")
        self.pub = self.create_publisher(JointState, topic, 10)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((listen_host, listen_port))
        self.sock.setblocking(False)
        self.count = 0
        self.timer = self.create_timer(0.005, self.poll_udp)
        self.get_logger().info(
            f"Bridging UDP {listen_host}:{listen_port} -> ROS2 {topic} (sensor_msgs/JointState)"
        )

    def poll_udp(self):
        latest = None
        while True:
            try:
                pkt, _ = self.sock.recvfrom(8192)
                latest = pkt
            except BlockingIOError:
                break
        if latest is None:
            return
        try:
            d = json.loads(latest.decode("utf-8"))
        except Exception:
            return

        def f(k, default=0.0):
            try:
                v = float(d.get(k, default))
                return v
            except Exception:
                return default

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [
            "yaw_gimbal",
            "yaw_target",
            "yaw_plan",
            "pitch_gimbal",
            "pitch_target",
            "pitch_plan",
            "target_state",
            "fire_status",
            "perf",
        ]
        msg.position = [
            f("gimbal_yaw"),
            f("target_yaw"),
            f("plan_yaw"),
            f("gimbal_pitch"),
            f("target_pitch"),
            f("plan_pitch"),
            f("target_z"),
            f("fire"),
            f("fps"),
        ]
        msg.velocity = [
            f("gimbal_yaw_vel"),
            0.0,
            f("plan_yaw_vel"),
            f("gimbal_pitch_vel"),
            0.0,
            f("plan_pitch_vel"),
            f("target_vz"),
            f("fired"),
            f("detect_ms"),
        ]
        msg.effort = [
            f("yaw_err"),
            0.0,
            f("plan_yaw_acc"),
            f("pitch_err"),
            0.0,
            f("plan_pitch_acc"),
            f("w"),
            f("control"),
            f("armor_count"),
        ]
        self.pub.publish(msg)
        self.count += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9870)
    parser.add_argument("--topic", default="/autoaim/telemetry")
    args = parser.parse_args()

    rclpy.init()
    node = PlotJugglerBridge(args.host, args.port, args.topic)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

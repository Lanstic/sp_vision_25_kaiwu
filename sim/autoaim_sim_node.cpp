#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <example_interfaces/msg/u_int8.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <string>

#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/searcher.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace
{
double wall_time()
{
  return std::chrono::duration<double>(
           std::chrono::system_clock::now().time_since_epoch())
    .count();
}
}  // namespace

class AutoAimSimNode : public rclcpp::Node
{
public:
  AutoAimSimNode()
  : Node("autoaim_sim_node"),
    planner_(this->declare_parameter<std::string>(
      "config_path", "/home/whiper/ros_ws/sp_vision_25_kaiwu/configs/standard3.yaml"))
  {
    target_distance_ = this->declare_parameter<double>("target_distance", 3.0);
    target_w_ = this->declare_parameter<double>("target_w", 4.0);
    target_radius_ = this->declare_parameter<double>("target_radius", 0.2);
    target_h_ = this->declare_parameter<double>("target_h", 0.1);
    bullet_speed_ = this->declare_parameter<double>("bullet_speed", 22.0);
    auto_fire_tolerance_ =
      this->declare_parameter<double>("auto_fire_gimbal_tolerance", 0.8) / 57.3;
    auto_fire_hold_time_ =
      this->declare_parameter<double>("auto_fire_hold_time", 0.12);
    target_visible_ = this->declare_parameter<bool>("target_visible_default", true);
    const bool require_enable = this->declare_parameter<bool>("require_enable", true);
    enabled_ = !require_enable;

    const auto config_path =
      this->get_parameter("config_path").as_string();
    auto yaml = tools::load(config_path);
    if (yaml["auto_fire_gimbal_tolerance"]) {
      auto_fire_tolerance_ =
        yaml["auto_fire_gimbal_tolerance"].as<double>() / 57.3;
    }
    if (yaml["auto_fire_hold_time"]) {
      auto_fire_hold_time_ = yaml["auto_fire_hold_time"].as<double>();
    }

    gimbal_yaw_ = 0.0;
    gimbal_pitch_ = 0.0;
    gimbal_valid_ = false;
    last_tick_ = std::chrono::steady_clock::now();

    gimbal_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/serial/gimbal_joint_state", 10,
      std::bind(&AutoAimSimNode::onGimbalJoint, this, std::placeholders::_1));
    target_visible_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      "/sim/target_visible", 10,
      std::bind(&AutoAimSimNode::onTargetVisible, this, std::placeholders::_1));
    enable_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      "/decision/autoaim_enable", 10,
      std::bind(&AutoAimSimNode::onAutoaimEnable, this, std::placeholders::_1));

    cmd_gimbal_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
      "/cmd_gimbal_joint", 10);
    cmd_shoot_pub_ = this->create_publisher<example_interfaces::msg::UInt8>(
      "/cmd_shoot", 10);
    status_pub_ = this->create_publisher<std_msgs::msg::String>(
      "/sim/autoaim_status", 10);
    engaged_pub_ = this->create_publisher<std_msgs::msg::Bool>(
      "/autoaim/engaged", 10);

    const double tick_hz =
      this->declare_parameter<double>("tick_hz", 100.0);
    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, tick_hz));
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&AutoAimSimNode::tick, this));

    RCLCPP_INFO(
      this->get_logger(),
      "autoaim sim ready: config=%s target=(%.2f,w=%.2f) tol=%.3frad hold=%.2fs",
      config_path.c_str(), target_distance_, target_w_, auto_fire_tolerance_,
      auto_fire_hold_time_);
  }

private:
  void onGimbalJoint(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    bool got_yaw = false;
    bool got_pitch = false;
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      if (msg->name[i] == "gimbal_yaw_joint") {
        gimbal_yaw_ = msg->position[i];
        got_yaw = true;
      } else if (msg->name[i] == "gimbal_pitch_joint") {
        gimbal_pitch_ = msg->position[i];
        got_pitch = true;
      }
    }
    if (got_yaw && got_pitch) {
      gimbal_valid_ = true;
    }
  }

  void onTargetVisible(const std_msgs::msg::Bool::SharedPtr msg)
  {
    if (target_visible_ != msg->data) {
      RCLCPP_INFO(
        this->get_logger(), "sim target visible -> %s",
        msg->data ? "true" : "false");
    }
    target_visible_ = msg->data;
  }

  void onAutoaimEnable(const std_msgs::msg::Bool::SharedPtr msg)
  {
    if (enabled_ == msg->data) {
      return;
    }
    enabled_ = msg->data;
    RCLCPP_INFO(
      this->get_logger(), "autoaim enable -> %s", enabled_ ? "true" : "false");
    if (!enabled_) {
      target_.reset();
      target_present_prev_ = false;
      (void)planner_.plan(std::optional<auto_aim::Target>{}, bullet_speed_);
      searcher_ = auto_aim::Searcher{};
      fire_wait_active_ = false;
    }
  }

  void tick()
  {
    const auto now = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(now - last_tick_).count();
    dt = std::clamp(dt, 0.0, 0.05);
    last_tick_ = now;

    auto_aim::Plan plan{};
    bool target_present = false;
    bool target_changed = false;
    bool engaged = false;
    bool fire_candidate = false;
    double yaw_error = 0.0;
    double pitch_error = 0.0;

    if (enabled_) {
      if (target_visible_) {
        if (!target_.has_value()) {
          target_.emplace(target_distance_, target_w_, target_radius_, target_h_);
          target_changed = true;
        } else {
          target_->predict(dt);
        }
        target_present = true;
        plan = planner_.plan(*target_, bullet_speed_);
      } else {
        if (target_present_prev_) {
          target_.reset();
        }
        // Reset the planner's locked armor id while no target is present.
        (void)planner_.plan(std::optional<auto_aim::Target>{}, bullet_speed_);
      }

      if (plan.control) {
        searcher_.observe_target(plan, now);
      } else {
        plan = searcher_.search(now, gimbal_yaw_, gimbal_pitch_);
      }

      fire_candidate = plan.control && plan.fire && target_.has_value();
      yaw_error = std::abs(tools::limit_rad(gimbal_yaw_ - plan.target_yaw));
      pitch_error = std::abs(gimbal_pitch_ - plan.target_pitch);
      const bool aligned =
        fire_candidate && gimbal_valid_ &&
        yaw_error <= auto_fire_tolerance_ &&
        pitch_error <= auto_fire_tolerance_;

      if (target_changed || !target_present) {
        fire_wait_active_ = false;
      }
      if (aligned) {
        if (!fire_wait_active_) {
          fire_wait_active_ = true;
          fire_wait_start_ = now;
        }
        const double held =
          std::chrono::duration<double>(now - fire_wait_start_).count();
        plan.fire = held >= auto_fire_hold_time_;
      } else {
        fire_wait_active_ = false;
        plan.fire = false;
      }
      target_present_prev_ = target_present;
      engaged = target_present && plan.control && gimbal_valid_;

      if (gimbal_valid_ && plan.control) {
        sensor_msgs::msg::JointState cmd;
        cmd.header.stamp = this->now();
        cmd.name = {"gimbal_pitch_joint", "gimbal_yaw_joint"};
        cmd.position = {plan.pitch, plan.yaw};
        cmd_gimbal_pub_->publish(cmd);
      }
    } else {
      plan.control = false;
      plan.fire = false;
      plan.fric_on = false;
      target_present_prev_ = false;
      fire_wait_active_ = false;
    }

    std_msgs::msg::Bool engaged_msg;
    engaged_msg.data = engaged;
    engaged_pub_->publish(engaged_msg);

    example_interfaces::msg::UInt8 shoot;
    shoot.data = plan.fire ? 1 : 0;
    cmd_shoot_pub_->publish(shoot);

    nlohmann::json status;
    status["wall_t"] = wall_time();
    status["enabled"] = enabled_;
    status["engaged"] = engaged;
    status["gimbal_valid"] = gimbal_valid_;
    status["target_visible"] = target_visible_;
    status["target_present"] = target_present;
    status["control"] = plan.control;
    status["fire"] = plan.fire;
    status["fire_candidate"] = fire_candidate;
    status["fric_on"] = plan.fric_on;
    status["plan_yaw"] = plan.yaw;
    status["plan_pitch"] = plan.pitch;
    status["target_yaw"] = plan.target_yaw;
    status["target_pitch"] = plan.target_pitch;
    status["gimbal_yaw"] = gimbal_yaw_;
    status["gimbal_pitch"] = gimbal_pitch_;
    status["yaw_error"] = yaw_error;
    status["pitch_error"] = pitch_error;

    std_msgs::msg::String msg;
    msg.data = status.dump();
    status_pub_->publish(msg);
  }

  auto_aim::Planner planner_;
  auto_aim::Searcher searcher_;
  std::optional<auto_aim::Target> target_;
  bool target_visible_ = true;
  bool enabled_ = false;
  bool target_present_prev_ = false;
  bool gimbal_valid_ = false;
  double gimbal_yaw_ = 0.0;
  double gimbal_pitch_ = 0.0;
  double target_distance_ = 3.0;
  double target_w_ = 4.0;
  double target_radius_ = 0.2;
  double target_h_ = 0.1;
  double bullet_speed_ = 22.0;
  double auto_fire_tolerance_ = 0.8 / 57.3;
  double auto_fire_hold_time_ = 0.12;
  bool fire_wait_active_ = false;
  std::chrono::steady_clock::time_point fire_wait_start_{};
  std::chrono::steady_clock::time_point last_tick_{};

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr gimbal_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr target_visible_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr cmd_gimbal_pub_;
  rclcpp::Publisher<example_interfaces::msg::UInt8>::SharedPtr cmd_shoot_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr engaged_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<AutoAimSimNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

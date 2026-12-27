#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <nlohmann/json.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "io/camera.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/searcher.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/freshness.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace
{
using Clock = std::chrono::steady_clock;

double wall_time()
{
  return std::chrono::duration<double>(
           std::chrono::system_clock::now().time_since_epoch())
    .count();
}

struct ImuSample
{
  Clock::time_point t;
  Eigen::Quaterniond q;
};
}  // namespace

/// Real-camera auto-aim adapter for the navigation/decision stack.
///
/// The camera/YOLO/Tracker pipeline runs continuously, but gimbal control and
/// "engaged" reporting are strictly gated by /decision/autoaim_enable.  This
/// node intentionally has no /cmd_shoot publisher: firing/friction-wheel
/// control stays disabled while the navigation + search integration is tested.
class AutoAimRos2Node : public rclcpp::Node
{
public:
  AutoAimRos2Node()
  : Node("autoaim_ros2_node")
  {
    config_path_ = this->declare_parameter<std::string>("config_path", "configs/standard3.yaml");
    tick_hz_ = this->declare_parameter<double>("tick_hz", 100.0);
    bullet_speed_ = this->declare_parameter<double>("bullet_speed", 22.0);
    enable_timeout_s_ = this->declare_parameter<double>("enable_timeout_s", 2.0);
    gimbal_timeout_s_ = this->declare_parameter<double>("gimbal_timeout_s", 0.5);
    target_timeout_s_ = this->declare_parameter<double>("target_timeout_s", 0.3);
    require_enable_ = this->declare_parameter<bool>("require_enable", true);
    snapshot_prefix_ = this->declare_parameter<std::string>("snapshot_prefix", "");
    snapshot_interval_s_ = this->declare_parameter<double>("snapshot_interval_s", 1.0);
    video_path_ = this->declare_parameter<std::string>("video_path", "");
    video_loop_ = this->declare_parameter<bool>("video_loop", false);
    video_start_frame_ = this->declare_parameter<int>("video_start_frame", 0);
    video_end_frame_ = this->declare_parameter<int>("video_end_frame", 0);
    auto_fire_tolerance_ =
      this->declare_parameter<double>("auto_fire_gimbal_tolerance", 0.8) / 57.3;
    auto_fire_hold_time_ =
      this->declare_parameter<double>("auto_fire_hold_time", 0.12);
    search_detect_hz_ = this->declare_parameter<double>("search_detect_hz", 10.0);
    disabled_sleep_ms_ = this->declare_parameter<double>("disabled_sleep_ms", 20.0);

    auto yaml = tools::load(config_path_);
    if (yaml["bullet_speed_default"]) {
      bullet_speed_ = yaml["bullet_speed_default"].as<double>();
    }
    if (yaml["auto_fire_gimbal_tolerance"]) {
      auto_fire_tolerance_ = yaml["auto_fire_gimbal_tolerance"].as<double>() / 57.3;
    }
    if (yaml["auto_fire_hold_time"]) {
      auto_fire_hold_time_ = yaml["auto_fire_hold_time"].as<double>();
    }

    // 与调试入口共用同一份YAML搜索等待配置，不能再用与配置脱钩的默认实例
    searcher_ = auto_aim::Searcher(config_path_);

    solver_ = std::make_unique<auto_aim::Solver>(config_path_);
    tracker_ = std::make_unique<auto_aim::Tracker>(config_path_, *solver_);
    yolo_ = std::make_unique<auto_aim::YOLO>(config_path_, false);
    planner_ = std::make_unique<auto_aim::Planner>(config_path_);
    if (video_path_.empty()) {
      camera_ = std::make_unique<io::Camera>(config_path_);
    } else {
      use_video_ = true;
      if (!openVideo()) {
        throw std::runtime_error("failed to open video: " + video_path_);
      }
      RCLCPP_INFO(
        this->get_logger(),
        "video input enabled: %s [%d, %d] loop=%s", video_path_.c_str(),
        video_start_frame_, video_end_frame_, video_loop_ ? "true" : "false");
    }

    const auto enable_topic =
      this->declare_parameter<std::string>("enable_topic", "/decision/autoaim_enable");
    const auto engaged_topic =
      this->declare_parameter<std::string>("engaged_topic", "/autoaim/engaged");
    const auto status_topic =
      this->declare_parameter<std::string>("status_topic", "/autoaim/status");
    const auto cmd_gimbal_topic =
      this->declare_parameter<std::string>("cmd_gimbal_topic", "/cmd_gimbal_joint");
    const auto gimbal_joint_topic = this->declare_parameter<std::string>(
      "gimbal_joint_topic", "/serial/gimbal_joint_state");
    const auto imu_topic =
      this->declare_parameter<std::string>("imu_topic", "/serial/imu");

    imu_sub_ = this->create_subscription<sensor_msgs::msg::Imu>(
      imu_topic, 50,
      std::bind(&AutoAimRos2Node::onImu, this, std::placeholders::_1));
    gimbal_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      gimbal_joint_topic, 50,
      std::bind(&AutoAimRos2Node::onGimbalJoint, this, std::placeholders::_1));
    enable_sub_ = this->create_subscription<std_msgs::msg::Bool>(
      enable_topic, 10,
      std::bind(&AutoAimRos2Node::onEnable, this, std::placeholders::_1));

    cmd_gimbal_pub_ =
      this->create_publisher<sensor_msgs::msg::JointState>(cmd_gimbal_topic, 10);
    engaged_pub_ = this->create_publisher<std_msgs::msg::Bool>(engaged_topic, 10);
    status_pub_ = this->create_publisher<std_msgs::msg::String>(status_topic, 10);

    const double hz = std::max(1.0, tick_hz_);
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / hz)),
      std::bind(&AutoAimRos2Node::tick, this));

    RCLCPP_INFO(
      this->get_logger(),
      "autoaim_ros2_node ready: config=%s bullet=%.1f require_enable=%s "
      "enable=%s engaged=%s status=%s (NO /cmd_shoot publisher)",
      config_path_.c_str(), bullet_speed_, require_enable_ ? "true" : "false",
      enable_topic.c_str(), engaged_topic.c_str(), status_topic.c_str());
  }

  void runCameraLoop()
  {
    cv::Mat img;
    Clock::time_point t;
    bool was_enabled = false;
    // 节流依据上一处理周期“过滤后是否完全没有框”，冷却从处理开始计时
    Clock::time_point last_process_start{};
    bool throttle_next = false;
    while (rclcpp::ok() && !quit_.load()) {
      const auto loop_now = Clock::now();
      const bool enabled = effectiveEnabled(loop_now);
      if (!enabled) {
        // Do not run camera capture/YOLO/Tracker while autoaim is gated off.
        // This saves ~1.5 CPU cores on the Jetson so navigation keeps its
        // timing budget during patrol.
        throttle_next = false;
        last_process_start = {};
        if (was_enabled) {
          std::lock_guard<std::mutex> lock(target_mutex_);
          latest_raw_detections_ = 0;
          latest_detections_ = 0;
          latest_tracker_state_ = "disabled";
          latest_frame_time_ = loop_now;
          has_frame_ = false;
          latest_frame_stamp_ = {};
          latest_pre_detect_ms_ = 0.0;
          latest_detect_ms_ = 0.0;
          has_target_ = false;
          latest_target_.reset();
        }
        was_enabled = false;
        std::this_thread::sleep_for(
          std::chrono::milliseconds(
            static_cast<int64_t>(std::max(1.0, disabled_sleep_ms_))));
        continue;
      }
      was_enabled = true;
      // 仅当上一帧过滤后完全无框时按search_detect_hz限频；有框（含候选确认）跑满帧率。
      if (
        throttle_next && search_detect_hz_ > 0.0 &&
        last_process_start.time_since_epoch().count() != 0)
      {
        const auto next_due = last_process_start +
          std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(1.0 / search_detect_hz_));
        if (Clock::now() < next_due) {
          std::this_thread::sleep_until(next_due);
        }
      }
      const auto cycle_start = Clock::now();
      Eigen::Quaterniond q;
      if (use_video_) {
        if (!readVideoFrame(img, t)) {
          throttle_next = false;
          last_process_start = {};
          {
            std::lock_guard<std::mutex> lock(target_mutex_);
            latest_detections_ = 0;
            latest_tracker_state_ = "lost";
            has_frame_ = false;
            latest_frame_stamp_ = {};
            has_target_ = false;
            latest_target_.reset();
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          continue;
        }
        q = video_q_;
      } else {
        camera_->read(img, t);
        if (!rclcpp::ok() || quit_.load()) break;
        if (!imuQuaternionAt(t, q)) {
          // Wait for the first valid gimbal IMU sample before running PnP.
          continue;
        }
      }
      if (!rclcpp::ok() || quit_.load()) break;

      solver_->set_R_gimbal2world(q);
      // t是相机采集时间；pre_detect_ms表示取回图像到YOLO开始前的延迟
      const auto detect_begin = Clock::now();
      const double pre_detect_ms =
        std::chrono::duration<double, std::milli>(detect_begin - t).count();
      auto armors = yolo_->detect(img);
      const auto detect_end = Clock::now();
      const double detect_ms = std::chrono::duration<double, std::milli>(detect_end - detect_begin).count();
      const size_t raw_detections = armors.size();
      auto targets = tracker_->track(armors, t);
      // tracker在原地按阵营过滤了armors；剩下的就是过滤后保留的框数
      const size_t kept_detections = armors.size();

      if (!snapshot_prefix_.empty()) {
        const auto now_snap = Clock::now();
        if (last_snapshot_time_.time_since_epoch().count() == 0 ||
          std::chrono::duration<double>(now_snap - last_snapshot_time_).count() >=
            std::max(0.1, snapshot_interval_s_))
        {
          last_snapshot_time_ = now_snap;
          const std::string path =
            snapshot_prefix_ + "_" + std::to_string(snapshot_index_++) + ".jpg";
          cv::imwrite(path, img);
          RCLCPP_INFO(
            this->get_logger(), "snapshot saved: %s (armors=%zu)", path.c_str(),
            kept_detections);
        }
      }

      const auto processed_at = Clock::now();
      {
        std::lock_guard<std::mutex> lock(target_mutex_);
        latest_raw_detections_ = raw_detections;
        latest_detections_ = kept_detections;
        latest_tracker_state_ = tracker_->state();
        latest_frame_time_ = processed_at;
        latest_frame_stamp_ = t;
        has_frame_ = true;
        latest_pre_detect_ms_ = pre_detect_ms;
        latest_detect_ms_ = detect_ms;
        if (!targets.empty()) {
          latest_target_ = targets.front();
          latest_target_time_ = t;
          has_target_ = true;
        } else {
          latest_target_.reset();
          has_target_ = false;
        }
      }
      camera_frames_++;
      last_process_start = cycle_start;
      throttle_next = kept_detections == 0;
    }
  }

  void requestQuit()
  {
    quit_.store(true);
  }

private:
  bool openVideo()
  {
    video_.release();
    if (!video_.open(video_path_)) return false;
    if (video_start_frame_ > 0) {
      video_.set(cv::CAP_PROP_POS_FRAMES, video_start_frame_);
    }
    video_frame_index_ = std::max(0, video_start_frame_);
    std::string txt_path = video_path_;
    const auto dot = txt_path.rfind('.');
    if (dot != std::string::npos) txt_path = txt_path.substr(0, dot);
    txt_path += ".txt";
    video_text_.close();
    video_text_.clear();
    video_text_.open(txt_path);
    if (video_text_.is_open()) {
      for (int i = 0; i < video_start_frame_; ++i) {
        std::string line;
        if (!std::getline(video_text_, line)) break;
      }
    }
    return true;
  }

  bool readVideoFrame(cv::Mat & img, Clock::time_point & t)
  {
    if (video_end_frame_ > 0 && video_frame_index_ >= video_end_frame_) {
      return false;
    }
    if (!video_.read(img) || img.empty()) {
      if (!video_loop_) return false;
      if (!openVideo()) return false;
      if (!video_.read(img) || img.empty()) return false;
    }
    t = Clock::now();
    ++video_frame_index_;
    if (video_text_.is_open()) {
      double vt = 0.0, w = 1.0, x = 0.0, y = 0.0, z = 0.0;
      if (video_text_ >> vt >> w >> x >> y >> z) {
        Eigen::Quaterniond q(w, x, y, z);
        if (std::isfinite(q.w()) && q.norm() > 0.5) {
          video_q_ = q.normalized();
        }
      }
    }
    return true;
  }

  void onImu(const sensor_msgs::msg::Imu::SharedPtr msg)
  {
    Eigen::Quaterniond q(
      msg->orientation.w, msg->orientation.x, msg->orientation.y, msg->orientation.z);
    if (!std::isfinite(q.w()) || !std::isfinite(q.x()) ||
      !std::isfinite(q.y()) || !std::isfinite(q.z()) ||
      q.norm() < 0.5) {
      return;
    }
    q.normalize();
    const auto now = Clock::now();
    std::lock_guard<std::mutex> lock(imu_mutex_);
    imu_samples_.push_back({now, q});
    while (imu_samples_.size() > 400 ||
      (!imu_samples_.empty() &&
       std::chrono::duration<double>(now - imu_samples_.front().t).count() > 1.5))
    {
      imu_samples_.pop_front();
    }
    imu_valid_ = true;
  }

  bool imuQuaternionAt(Clock::time_point t, Eigen::Quaterniond & out) const
  {
    std::lock_guard<std::mutex> lock(imu_mutex_);
    if (imu_samples_.empty()) return false;
    if (t <= imu_samples_.front().t) {
      out = imu_samples_.front().q;
      return true;
    }
    if (t >= imu_samples_.back().t) {
      out = imu_samples_.back().q;
      return true;
    }
    auto it = std::lower_bound(
      imu_samples_.begin(), imu_samples_.end(), t,
      [](const ImuSample & sample, const Clock::time_point & value) {
        return sample.t < value;
      });
    if (it == imu_samples_.begin()) {
      out = it->q;
      return true;
    }
    if (it == imu_samples_.end()) {
      out = imu_samples_.back().q;
      return true;
    }
    const auto & b = *it;
    const auto & a = *(it - 1);
    const double dt_ab = std::chrono::duration<double>(b.t - a.t).count();
    if (dt_ab <= 1e-6) {
      out = b.q;
      return true;
    }
    const double k = std::clamp(
      std::chrono::duration<double>(t - a.t).count() / dt_ab, 0.0, 1.0);
    out = a.q.slerp(k, b.q).normalized();
    return true;
  }

  void onGimbalJoint(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    double yaw = 0.0;
    double pitch = 0.0;
    bool got_yaw = false;
    bool got_pitch = false;
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      if (msg->name[i] == "gimbal_yaw_joint") {
        yaw = msg->position[i];
        got_yaw = true;
      } else if (msg->name[i] == "gimbal_pitch_joint") {
        pitch = msg->position[i];
        got_pitch = true;
      }
    }
    if (!got_yaw || !got_pitch || !std::isfinite(yaw) || !std::isfinite(pitch)) {
      return;
    }
    std::lock_guard<std::mutex> lock(gimbal_mutex_);
    gimbal_yaw_ = yaw;
    gimbal_pitch_ = pitch;
    gimbal_stamp_ = Clock::now();
    gimbal_valid_ = true;
  }

  void onEnable(const std_msgs::msg::Bool::SharedPtr msg)
  {
    const bool enabled = msg->data;
    {
      std::lock_guard<std::mutex> lock(enable_mutex_);
      enable_cmd_ = enabled;
      last_enable_msg_ = Clock::now();
      has_enable_msg_ = true;
    }
    if (enable_cmd_ != last_logged_enable_cmd_) {
      last_logged_enable_cmd_ = enable_cmd_;
      RCLCPP_INFO(
        this->get_logger(), "autoaim enable command -> %s",
        enable_cmd_ ? "true" : "false");
    }
  }

  bool effectiveEnabled(Clock::time_point now) const
  {
    if (!require_enable_) return true;
    std::lock_guard<std::mutex> lock(enable_mutex_);
    if (!has_enable_msg_ || !enable_cmd_) return false;
    if (require_enable_ && enable_timeout_s_ > 0.0 &&
      std::chrono::duration<double>(now - last_enable_msg_).count() > enable_timeout_s_)
    {
      return false;
    }
    return true;
  }

  void tick()
  {
    const auto now = Clock::now();
    const bool enabled = effectiveEnabled(now);

    if (enabled != prev_enabled_) {
      prev_enabled_ = enabled;
      RCLCPP_INFO(this->get_logger(), "autoaim active -> %s", enabled ? "true" : "false");
      fire_wait_active_ = false;
      if (!enabled) {
        searcher_.reset();
        (void)planner_->plan(std::optional<auto_aim::Target>{}, bullet_speed_);
        inputs_were_fresh_ = false;
      }
    }

    double yaw = 0.0;
    double pitch = 0.0;
    bool gimbal_valid = false;
    double gimbal_age_ms = 1e9;
    {
      std::lock_guard<std::mutex> lock(gimbal_mutex_);
      if (gimbal_valid_) {
        gimbal_age_ms =
          std::chrono::duration<double>(now - gimbal_stamp_).count() * 1000.0;
        gimbal_valid = gimbal_age_ms <= gimbal_timeout_s_ * 1000.0;
      }
      yaw = gimbal_yaw_;
      pitch = gimbal_pitch_;
    }

    std::optional<auto_aim::Target> target;
    size_t detections = 0;
    size_t raw_detections = 0;
    std::string tracker_state = "unknown";
    double pre_detect_ms = 0.0;
    double detect_ms = 0.0;
    double frame_age_ms = -1.0;
    bool frame_fresh = false;
    {
      std::lock_guard<std::mutex> lock(target_mutex_);
      raw_detections = latest_raw_detections_;
      detections = latest_detections_;
      tracker_state = latest_tracker_state_;
      pre_detect_ms = latest_pre_detect_ms_;
      detect_ms = latest_detect_ms_;
      if (has_frame_) {
        // frame_age按相机采集时间计算，处理完成时间不能代表图像有多旧
        const auto health = tools::input_freshness(
          true, latest_frame_stamp_, now, target_timeout_s_);
        frame_age_ms = health.age_ms;
        frame_fresh = health.fresh;
      }
      if (frame_fresh && has_target_ && latest_target_.has_value()) {
        target = latest_target_;
      }
    }

    auto_aim::Plan plan{};
    bool engaged = false;
    bool planner_control = false;
    bool target_present = false;
    bool search_active = false;
    bool fire_candidate = false;
    bool aligned = false;
    bool candidate = false;
    bool hold = false;
    double yaw_error = 0.0;
    double pitch_error = 0.0;
    std::string search_phase = "IDLE";
    const bool inputs_ready = enabled && gimbal_valid && frame_fresh;
    candidate = inputs_ready && tracker_state == "detecting";

    if (enabled) {
      if (inputs_ready) {
        target_present = target.has_value();
        if (target_present) {
          plan = planner_->plan(*target, bullet_speed_);
          planner_control = plan.control;
          if (planner_control) {
            searcher_.observe_target(plan, now);
          }
        } else {
          // Reset planner's locked armor id while frame is fresh but no target is present.
          (void)planner_->plan(std::optional<auto_aim::Target>{}, bullet_speed_);
        }

        if (!plan.control) {
          plan = searcher_.search(now, yaw, pitch);
          search_active = true;
          if (searcher_.phase() == auto_aim::SearcherPhase::SEARCH) {
            search_phase = "SEARCH";
          } else {
            search_phase = "HOLD";
            hold = true;
          }
        }

        // Firing/friction-wheel control is explicitly disabled in this node.
        fire_candidate = planner_control && plan.fire && target_present;
        plan.fire = false;
        plan.fric_on = false;

        yaw_error = std::abs(tools::limit_rad(yaw - plan.target_yaw));
        pitch_error = std::abs(pitch - plan.target_pitch);
        aligned = fire_candidate &&
          yaw_error <= auto_fire_tolerance_ && pitch_error <= auto_fire_tolerance_;
        if (!target_present) {
          fire_wait_active_ = false;
        } else if (aligned) {
          if (!fire_wait_active_) {
            fire_wait_active_ = true;
            fire_wait_start_ = now;
          }
        } else {
          fire_wait_active_ = false;
        }

        if (plan.control) {
          sensor_msgs::msg::JointState cmd;
          cmd.header.stamp = this->now();
          cmd.name = {"gimbal_pitch_joint", "gimbal_yaw_joint"};
          cmd.position = {static_cast<double>(plan.pitch), static_cast<double>(plan.yaw)};
          cmd_gimbal_pub_->publish(cmd);
        }

        engaged = target_present && planner_control;
      } else {
        // 使能中但无新鲜帧或无有效云台遥测：禁止控制、不发新的位置指令、复位等待和搜索
        fire_wait_active_ = false;
        searcher_.reset();
        if (inputs_were_fresh_) {
          (void)planner_->plan(std::optional<auto_aim::Target>{}, bullet_speed_);
        }
        plan.control = false;
        plan.fire = false;
        plan.fric_on = false;
      }
    } else {
      plan.control = false;
      plan.fire = false;
      plan.fric_on = false;
      fire_wait_active_ = false;
      search_active = false;
    }
    inputs_were_fresh_ = inputs_ready;

    std_msgs::msg::Bool engaged_msg;
    engaged_msg.data = engaged;
    engaged_pub_->publish(engaged_msg);

    if (enabled && gimbal_valid && engaged != last_logged_engaged_) {
      last_logged_engaged_ = engaged;
      RCLCPP_INFO(
        this->get_logger(), "autoaim engaged -> %s (target_present=%s detections=%zu)",
        engaged ? "true" : "false", target_present ? "true" : "false", detections);
    }

    if (now - last_status_time_ >= std::chrono::milliseconds(50)) {
      last_status_time_ = now;
      nlohmann::json status;
      status["wall_t"] = wall_time();
      status["enabled"] = enabled;
      status["engaged"] = engaged;
      status["gimbal_valid"] = gimbal_valid;
      status["gimbal_age_ms"] = gimbal_age_ms;
      status["target_present"] = target_present;
      status["tracker_state"] = tracker_state;
      status["raw_detections"] = raw_detections;
      status["detections"] = detections;
      status["frame_age_ms"] = frame_age_ms;
      status["frame_timeout_ms"] = target_timeout_s_ * 1000.0;
      status["frame_fresh"] = frame_fresh;
      status["pre_detect_ms"] = pre_detect_ms;
      status["detect_ms"] = detect_ms;
      status["candidate"] = candidate;
      status["hold"] = hold;
      status["search_phase"] = search_phase;
      status["camera_frames"] = camera_frames_.load();
      status["control"] = plan.control;
      status["search_active"] = search_active;
      status["plan_yaw"] = plan.yaw;
      status["plan_pitch"] = plan.pitch;
      status["target_yaw"] = plan.target_yaw;
      status["target_pitch"] = plan.target_pitch;
      status["gimbal_yaw"] = yaw;
      status["gimbal_pitch"] = pitch;
      status["yaw_error_deg"] = yaw_error * 57.3;
      status["pitch_error_deg"] = pitch_error * 57.3;
      status["fire_candidate"] = fire_candidate;
      status["aligned"] = aligned;
      status["fire"] = false;
      status["fric_on"] = false;
      status["shoot_publisher_created"] = false;

      std_msgs::msg::String msg;
      msg.data = status.dump();
      status_pub_->publish(msg);
    }
  }

  std::string config_path_;
  double tick_hz_ = 100.0;
  double bullet_speed_ = 22.0;
  double enable_timeout_s_ = 2.0;
  double gimbal_timeout_s_ = 0.5;
  double target_timeout_s_ = 0.3;
  bool require_enable_ = true;
  std::string snapshot_prefix_;
  double snapshot_interval_s_ = 1.0;
  Clock::time_point last_snapshot_time_{};
  int snapshot_index_ = 0;
  std::string video_path_;
  bool video_loop_ = false;
  int video_start_frame_ = 0;
  int video_end_frame_ = 0;
  bool use_video_ = false;
  cv::VideoCapture video_;
  std::ifstream video_text_;
  Eigen::Quaterniond video_q_ = Eigen::Quaterniond::Identity();
  int video_frame_index_ = 0;
  double auto_fire_tolerance_ = 0.8 / 57.3;
  double auto_fire_hold_time_ = 0.12;

  std::unique_ptr<auto_aim::Solver> solver_;
  std::unique_ptr<auto_aim::Tracker> tracker_;
  std::unique_ptr<auto_aim::YOLO> yolo_;
  std::unique_ptr<auto_aim::Planner> planner_;
  auto_aim::Searcher searcher_;
  std::unique_ptr<io::Camera> camera_;

  mutable std::mutex imu_mutex_;
  std::deque<ImuSample> imu_samples_;
  bool imu_valid_ = false;

  mutable std::mutex gimbal_mutex_;
  bool gimbal_valid_ = false;
  double gimbal_yaw_ = 0.0;
  double gimbal_pitch_ = 0.0;
  Clock::time_point gimbal_stamp_{};

  mutable std::mutex target_mutex_;
  bool has_target_ = false;
  std::optional<auto_aim::Target> latest_target_;
  Clock::time_point latest_target_time_{};
  Clock::time_point latest_frame_time_{};
  // 最新处理帧的相机采集时间及其预检测/检测耗时；没有已处理帧时has_frame_为false
  bool has_frame_ = false;
  Clock::time_point latest_frame_stamp_{};
  double latest_pre_detect_ms_ = 0.0;
  double latest_detect_ms_ = 0.0;
  size_t latest_raw_detections_ = 0;
  size_t latest_detections_ = 0;
  std::string latest_tracker_state_ = "lost";
  std::atomic<uint64_t> camera_frames_{0};

  double search_detect_hz_ = 10.0;
  double disabled_sleep_ms_ = 20.0;
  mutable std::mutex enable_mutex_;
  std::atomic<bool> enable_cmd_{false};
  bool has_enable_msg_ = false;
  Clock::time_point last_enable_msg_{};
  bool last_logged_enable_cmd_ = false;

  bool prev_enabled_ = false;
  bool last_logged_engaged_ = false;
  bool fire_wait_active_ = false;
  Clock::time_point fire_wait_start_{};
  Clock::time_point last_status_time_{};
  // 上一tick是否在新鲜帧且云台遥测有效时实际执行了规划/搜索，用于复位规划器暂存目标
  bool inputs_were_fresh_ = false;
  std::atomic<bool> quit_{false};

  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr gimbal_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr cmd_gimbal_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr engaged_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int result = 0;
  try {
    auto node = std::make_shared<AutoAimRos2Node>();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::thread spin_thread([&executor]() { executor.spin(); });
    node->runCameraLoop();
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
    spin_thread.join();
  } catch (const std::exception & e) {
    std::fprintf(stderr, "autoaim_ros2_node fatal: %s\n", e.what());
    if (rclcpp::ok()) rclcpp::shutdown();
    result = 1;
  }
  rclcpp::shutdown();
  return result;
}

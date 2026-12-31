cmake_minimum_required(VERSION 3.16.3)

project(sp_vision)

enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release)
message(STATUS "--------------------CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}--------------------")

find_package(OpenCV REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
set(OpenVINO_DIR "/opt/intel/openvino_2024.6.0/runtime/cmake/")
find_package(OpenVINO REQUIRED)

include_directories(${EIGEN3_INCLUDE_DIR})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR})

add_subdirectory(tools)
add_subdirectory(io)
add_subdirectory(tasks/auto_aim)
add_subdirectory(tasks/auto_buff)
add_subdirectory(tasks/omniperception)

# Keep executable targets in this directory so existing build/<target> paths
# and commands such as "cmake --build build --target sentry" stay valid.
function(sp_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} ${OpenCV_LIBS} fmt::fmt ${ARGN})
endfunction()

# Sentry applications and the navigation tests require the custom ROS 2 messages.
find_package(ament_cmake QUIET)
find_package(rclcpp QUIET)
find_package(std_msgs QUIET)
find_package(rosidl_typesupport_cpp QUIET)
find_package(sp_msgs QUIET)
set(SP_HAS_NAV_MSGS OFF)
if(ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND rosidl_typesupport_cpp_FOUND AND sp_msgs_FOUND)
    set(SP_HAS_NAV_MSGS ON)
else()
    message(STATUS "ROS2 navigation dependencies not found, skipping sentry and navigation tests.")
endif()

include(src/targets.cmake)
include(tests/targets.cmake)

# Calibration tools
sp_executable(capture calibration/capture.cpp tools io)
sp_executable(calibrate_camera calibration/calibrate_camera.cpp yaml-cpp tools)
sp_executable(calibrate_handeye calibration/calibrate_handeye.cpp yaml-cpp tools)
sp_executable(calibrate_robotworld_handeye calibration/calibrate_robotworld_handeye.cpp yaml-cpp tools)
sp_executable(split_video calibration/split_video.cpp tools)

# 真实相机 + ROS2 导航/决策联调节点：仅依赖基础 ROS2 消息，不发布 /cmd_shoot。
find_package(sensor_msgs QUIET)
if(ament_cmake_FOUND AND rclcpp_FOUND AND std_msgs_FOUND AND sensor_msgs_FOUND)
    sp_executable(autoaim_ros2_node ros2/autoaim_ros2_node.cpp yaml-cpp auto_aim tools io)
    ament_target_dependencies(autoaim_ros2_node rclcpp std_msgs sensor_msgs)
else()
    message(STATUS "ROS2 sensor_msgs not found, skipping autoaim_ros2_node.")
endif()

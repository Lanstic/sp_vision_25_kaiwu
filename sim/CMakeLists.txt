cmake_minimum_required(VERSION 3.16)
project(autoaim_fusion_sim CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

set(AUTO_AIM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(example_interfaces REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(spdlog REQUIRED)
find_package(fmt REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)

add_executable(autoaim_sim_node
  autoaim_sim_node.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner/planner.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/target.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/searcher.cpp
  ${AUTO_AIM_ROOT}/tools/math_tools.cpp
  ${AUTO_AIM_ROOT}/tools/trajectory.cpp
  ${AUTO_AIM_ROOT}/tools/logger.cpp
  ${AUTO_AIM_ROOT}/tools/extended_kalman_filter.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner/tinympc/admm.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner/tinympc/tiny_api.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner/tinympc/codegen.cpp
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner/tinympc/rho_benchmark.cpp
)

target_include_directories(autoaim_sim_node PRIVATE
  ${AUTO_AIM_ROOT}
  ${AUTO_AIM_ROOT}/tasks/auto_aim/planner
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(autoaim_sim_node rclcpp std_msgs sensor_msgs example_interfaces nlohmann_json)
target_link_libraries(autoaim_sim_node
  yaml-cpp
  spdlog::spdlog
  fmt::fmt
  ${OpenCV_LIBS}
  pthread
)

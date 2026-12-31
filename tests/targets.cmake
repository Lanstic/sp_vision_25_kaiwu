# Only these two executables belong to CTest. Other programs can require
# input recordings, ROS 2, cameras or a serial connection.
sp_executable(gimbal_protocol_test tests/unit/gimbal_protocol_test.cpp yaml-cpp tools)
target_sources(gimbal_protocol_test PRIVATE io/gimbal/protocol.cpp)
add_test(NAME gimbal_protocol_test COMMAND gimbal_protocol_test)

sp_executable(searcher_test tests/unit/searcher_test.cpp yaml-cpp tools)
target_sources(searcher_test PRIVATE tasks/auto_aim/searcher.cpp)
add_test(NAME searcher_test COMMAND searcher_test)

sp_executable(auto_aim_test tests/offline/auto_aim_test.cpp yaml-cpp tools io auto_aim)
sp_executable(auto_buff_test tests/offline/auto_buff_test.cpp yaml-cpp auto_buff tools io)
sp_executable(detector_video_test tests/offline/detector_video_test.cpp yaml-cpp tools auto_aim)
sp_executable(planner_test_offline tests/offline/planner_test_offline.cpp yaml-cpp auto_aim tools io)

sp_executable(camera_test tests/camera/camera_test.cpp tools io)
sp_executable(camera_thread_test tests/camera/camera_thread_test.cpp auto_aim tools io)
sp_executable(camera_detect_test tests/camera/camera_detect_test.cpp yaml-cpp tools auto_aim io)
sp_executable(handeye_test tests/camera/handeye_test.cpp yaml-cpp tools io auto_aim)
sp_executable(usbcamera_test tests/camera/usbcamera_test.cpp yaml-cpp tools io)
sp_executable(usbcamera_detect_test tests/camera/usbcamera_detect_test.cpp yaml-cpp tools io auto_aim)
sp_executable(multi_usbcamera_test tests/camera/multi_usbcamera_test.cpp tools io)

sp_executable(cboard_test tests/hardware/cboard_test.cpp tools io)
sp_executable(dm_test tests/hardware/dm_test.cpp yaml-cpp tools io)
sp_executable(gimbal_test tests/hardware/gimbal_test.cpp yaml-cpp auto_aim tools io)
sp_executable(gimbal_response_test tests/hardware/gimbal_response_test.cpp yaml-cpp tools io)
sp_executable(fire_test tests/hardware/fire_test.cpp tools io)

sp_executable(minimum_vision_system tests/integration/minimum_vision_system.cpp yaml-cpp tools io auto_aim)
sp_executable(planner_test tests/integration/planner_test.cpp yaml-cpp auto_aim tools io)

if(SP_HAS_NAV_MSGS)
    sp_executable(publish_test tests/ros2/publish_test.cpp tools io auto_aim)
    sp_executable(subscribe_test tests/ros2/subscribe_test.cpp tools io)
    sp_executable(topic_loop_test tests/ros2/topic_loop_test.cpp tools io)
endif()

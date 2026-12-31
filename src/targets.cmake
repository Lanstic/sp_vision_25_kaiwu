# Included by the root CMakeLists.txt. Paths are relative to the project root.
sp_executable(standard src/standard/standard.cpp yaml-cpp auto_aim auto_buff tools io)
sp_executable(mt_standard src/standard/mt_standard.cpp yaml-cpp auto_aim auto_buff tools io)
sp_executable(standard_mpc src/standard/standard_mpc.cpp yaml-cpp auto_aim auto_buff tools io)

sp_executable(auto_aim_debug_mpc src/debug/auto_aim_debug_mpc.cpp yaml-cpp auto_aim auto_buff tools io)
sp_executable(mt_auto_aim_debug src/debug/mt_auto_aim_debug.cpp yaml-cpp auto_aim auto_buff tools io)
sp_executable(auto_buff_debug src/debug/auto_buff_debug.cpp yaml-cpp auto_buff tools io ${CERES_LIBRARIES})
sp_executable(auto_buff_debug_mpc src/debug/auto_buff_debug_mpc.cpp yaml-cpp auto_buff tools io ${CERES_LIBRARIES})

sp_executable(uav src/uav/uav.cpp yaml-cpp auto_aim auto_buff tools io)
sp_executable(uav_debug src/uav/uav_debug.cpp yaml-cpp auto_aim tools io)

if(SP_HAS_NAV_MSGS)
    sp_executable(sentry src/sentry/sentry.cpp yaml-cpp auto_aim omniperception tools io)
    sp_executable(sentry_bp src/sentry/sentry_bp.cpp yaml-cpp auto_aim omniperception tools io)
    sp_executable(sentry_debug src/sentry/sentry_debug.cpp yaml-cpp auto_aim omniperception tools io)
    sp_executable(sentry_multithread src/sentry/sentry_multithread.cpp yaml-cpp auto_aim omniperception tools io)
endif()

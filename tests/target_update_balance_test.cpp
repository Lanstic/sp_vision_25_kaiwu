#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <list>
#include <string>

#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/target.hpp"
#include "tasks/auto_aim/tracker.hpp"

namespace
{
#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition); \
      return 1;                                                                \
    }                                                                          \
  } while (false)

// class_id 与 armor.hpp armor_properties 顺序一致：red/four/big 与 red/outpost/small
constexpr int CLASS_RED_FOUR_BIG = 33;
constexpr int CLASS_RED_FOUR_SMALL = 13;
constexpr int CLASS_RED_OUTPOST_SMALL = 19;

const std::string CONFIG_PATH = "/tmp/target_update_balance_test_config.yaml";

bool write_test_config()
{
  std::ofstream ofs(CONFIG_PATH);
  if (!ofs.is_open()) return false;
  ofs << "enemy_color: 'red'\n"
         "min_detect_count: 1\n"
         "max_temp_lost_count: 15\n"
         "outpost_max_temp_lost_count: 75\n"
         "mode: 1\n"
         "search_delay_s: 2.0\n"
         "R_gimbal2imubody: [1, 0, 0, 0, 1, 0, 0, 0, 1]\n"
         "R_camera2gimbal: [1, 0, 0, 0, 1, 0, 0, 0, 1]\n"
         "t_camera2gimbal: [0, 0, 0]\n"
         "camera_matrix: [800, 0, 640, 0, 800, 360, 0, 0, 1]\n"
         "distort_coeffs: [0, 0, 0, 0, 0]\n";
  ofs.close();
  return ofs.good();
}

// 在归一化画面中央附近合成一块3m处的装甲板，供 Solver 离线 PnP
auto_aim::Armor make_armor(
  auto_aim::Solver & solver, int class_id, auto_aim::ArmorName name,
  auto_aim::ArmorType type)
{
  constexpr double W = 1280.0, H = 720.0, FX = 800.0;
  constexpr double NX = 0.45, NY = 0.5;
  const Eigen::Vector3d xyz((NX * W - 640.0) / FX * 3.0, (NY * H - 360.0) / FX * 3.0, 3.0);
  auto points = solver.reproject_armor(xyz, 0.0, type, name);
  cv::Rect box(static_cast<int>(points[3].x), static_cast<int>(points[0].y),
               static_cast<int>(points[1].x - points[3].x),
               static_cast<int>(points[3].y - points[0].y));
  auto_aim::Armor armor(class_id, 0.95F, box, points);
  armor.name = name;
  armor.type = type;
  armor.center_norm = cv::Point2f(
    armor.center.x / static_cast<float>(W), armor.center.y / static_cast<float>(H));
  solver.solve(armor);
  return armor;
}

// 直接驱动 Target::update，验证候选装甲板块数少于3时不再越界读候选列表
bool check_target_updates(const std::string & label, auto_aim::Target & target,
                          const auto_aim::Armor & armor, int armor_num)
{
  (void)label;
  using namespace std::chrono_literals;
  auto t = std::chrono::steady_clock::time_point{} + 20s;
  for (int i = 0; i < 30; ++i) {
    t += 10ms;
    target.predict(t);
    target.update(armor);
    if (target.last_id < 0 || target.last_id >= armor_num) return false;
    if (target.armor_xyza_list().size() != static_cast<std::size_t>(armor_num)) return false;
    if (!target.ekf_x().allFinite()) return false;
  }
  return true;
}
}  // namespace

int main()
{
  using namespace std::chrono_literals;
  if (!write_test_config()) return 1;

  auto_aim::Solver solver(CONFIG_PATH);
  const auto t0 = std::chrono::steady_clock::time_point{} + 10s;

  // 1) 平衡步兵大装甲：armor_num_=2，旧实现固定循环3次会越界读 xyza_i_list[2]
  {
    auto armor = make_armor(
      solver, CLASS_RED_FOUR_BIG, auto_aim::ArmorName::four, auto_aim::ArmorType::big);
    Eigen::VectorXd P0_balance{{1, 64, 1, 64, 1, 64, 0.4, 100, 1, 1, 1}};
    auto_aim::Target target(armor, t0, 0.2, 2, P0_balance);
    CHECK(target.armor_xyza_list().size() == 2);
    CHECK(check_target_updates("balance", target, armor, 2));
    std::printf("[PASS] balance big armor (armor_num=2) update x30\n");
  }

  // 2) Tracker 端到端确认 big/four 确实按2块装甲板创建航迹，并连续跟踪多帧不死锁/不崩溃
  {
    auto armor = make_armor(
      solver, CLASS_RED_FOUR_BIG, auto_aim::ArmorName::four, auto_aim::ArmorType::big);
    auto_aim::Tracker tracker(CONFIG_PATH, solver);
    auto t = t0;
    int non_empty = 0;
    for (int i = 0; i < 12; ++i) {
      t += 10ms;
      std::list<auto_aim::Armor> frame{armor};
      auto targets = tracker.track(frame, t);
      if (!targets.empty()) {
        ++non_empty;
        CHECK(targets.front().name == auto_aim::ArmorName::four);
        CHECK(targets.front().armor_type == auto_aim::ArmorType::big);
        CHECK(targets.front().armor_xyza_list().size() == 2);
        CHECK(targets.front().last_id >= 0 && targets.front().last_id < 2);
      }
    }
    CHECK(non_empty > 0);
    std::printf("[PASS] Tracker balance big/four path: non-empty=%d/12\n", non_empty);
  }

  // 3) 普通四装甲步兵（small）：回归确认仍枚举4块并只匹配有效 id
  {
    auto armor = make_armor(
      solver, CLASS_RED_FOUR_SMALL, auto_aim::ArmorName::four, auto_aim::ArmorType::small);
    Eigen::VectorXd P0_normal{{1, 64, 1, 64, 1, 64, 0.4, 100, 1e-3, 1e-3, 1}};
    auto_aim::Target target(armor, t0, 0.2, 4, P0_normal);
    CHECK(target.armor_xyza_list().size() == 4);
    CHECK(check_target_updates("normal", target, armor, 4));
    std::printf("[PASS] normal small armor (armor_num=4) update x30\n");
  }

  // 4) 前哨站（3块）：边界情况候选数正好等于3
  {
    auto armor = make_armor(
      solver, CLASS_RED_OUTPOST_SMALL, auto_aim::ArmorName::outpost, auto_aim::ArmorType::small);
    Eigen::VectorXd P0_outpost{{1, 64, 1, 64, 1, 81, 0.4, 100, 1e-4, 0, 0}};
    auto_aim::Target target(armor, t0, 0.2765, 3, P0_outpost);
    CHECK(target.armor_xyza_list().size() == 3);
    CHECK(check_target_updates("outpost", target, armor, 3));
    std::printf("[PASS] outpost (armor_num=3) update x30\n");
  }

  std::remove(CONFIG_PATH.c_str());
  return 0;
}
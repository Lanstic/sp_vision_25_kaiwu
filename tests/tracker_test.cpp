#include <cstdio>
#include <fstream>
#include <list>
#include <string>

#include "tasks/auto_aim/searcher.hpp"
#include "tasks/auto_aim/tracker.hpp"

namespace
{
#define CHECK(condition)                              \
  do {                                                \
    if (!(condition)) {                               \
      std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #condition); \
      return 1;                                       \
    }                                                 \
  } while (false)

// class_id 与 armor.hpp 中 armor_properties 的 red/small 对应项一致
constexpr int CLASS_RED_ONE_SMALL = 4;
constexpr int CLASS_RED_THREE_SMALL = 10;

// 在给定归一化画面位置合成一块3m处的装甲板，供 Solver 离线解算与排序使用
auto_aim::Armor make_armor(
  auto_aim::Solver & solver, int class_id, auto_aim::ArmorName name, float norm_x, float norm_y,
  auto_aim::ArmorType type = auto_aim::ArmorType::small)
{
  constexpr double W = 1280.0, H = 720.0, FX = 800.0;
  const double px = norm_x * W, py = norm_y * H;
  const Eigen::Vector3d xyz((px - 640.0) / FX * 3.0, (py - 360.0) / FX * 3.0, 3.0);
  auto points = solver.reproject_armor(xyz, 0.0, type, name);
  cv::Rect box(static_cast<int>(points[3].x), static_cast<int>(points[0].y),
               static_cast<int>(points[1].x - points[3].x),
               static_cast<int>(points[3].y - points[0].y));
  auto_aim::Armor armor(class_id, 0.95F, box, points);
  armor.type = type;
  armor.center_norm = cv::Point2f(armor.center.x / static_cast<float>(W), armor.center.y / static_cast<float>(H));
  return armor;
}

const std::string CONFIG_PATH = "/tmp/tracker_switch_test_config.yaml";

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
}  // namespace

int main()
{
  using namespace std::chrono_literals;
  if (!write_test_config()) return 1;

  auto_aim::Solver solver(CONFIG_PATH);
  const auto t0 = std::chrono::steady_clock::time_point{} + 10s;
  auto armor_three = [&]() {
    return make_armor(solver, CLASS_RED_THREE_SMALL, auto_aim::ArmorName::three, 0.45F, 0.5F);
  };
  auto armor_one = [&](float nx = 0.52F, float ny = 0.5F) {
    return make_armor(solver, CLASS_RED_ONE_SMALL, auto_aim::ArmorName::one, nx, ny);
  };

  // 场景1：原目标(three, 最高优先级)消失，低优先级第二目标(one)持续存在超过2s与15帧容忍。
  // 期望：每一帧都输出非空 Target，主循环不会调用 Searcher。
  {
    auto_aim::Tracker tracker(CONFIG_PATH, solver);
    auto_aim::Searcher searcher(CONFIG_PATH);
    auto t = t0;
    std::list<auto_aim::Armor> first{armor_three()};
    auto targets = tracker.track(first, t);
    CHECK(!targets.empty() && targets.front().name == auto_aim::ArmorName::three);

    int search_calls = 0;
    for (int i = 0; i < 250; ++i) {
      t += 10ms;
      // 混入少量大小类型分类抖动（name仍为one），验证分类抖动时也不落入空目标
      auto a = armor_one();
      if (i % 7 == 0) a.type = auto_aim::ArmorType::big;
      std::list<auto_aim::Armor> frame{a};
      targets = tracker.track(frame, t);
      CHECK(!targets.empty());
      CHECK(targets.front().name == auto_aim::ArmorName::one);
      auto_aim::Plan plan{};
      plan.control = true;
      if (targets.empty()) {
        plan = searcher.search(t, 0.0, 0.0);
        ++search_calls;
      } else {
        searcher.observe_target(plan, t);
      }
      CHECK(plan.control);
    }
    CHECK(search_calls == 0);
    CHECK(tracker.state() == "tracking");
    CHECK(targets.front().name == auto_aim::ArmorName::one);
  }

  // 场景1b：20/33/100/130 ms帧间隔下主目标与备选同帧可见12帧后只留备选；
  // 主目标消失后的首个可处理帧立即接管并持续返回非空，接管延迟等于一个帧间隔且不进入Searcher。
  for (const int interval_ms : {20, 33, 100, 130}) {
    auto_aim::Tracker tracker(CONFIG_PATH, solver);
    auto t = t0;
    for (int i = 0; i < 12; ++i) {
      t += std::chrono::milliseconds(interval_ms);
      std::list<auto_aim::Armor> both{armor_three(), armor_one()};
      auto out = tracker.track(both, t);
      CHECK(!out.empty());
      CHECK(out.front().name == auto_aim::ArmorName::three);
    }
    CHECK(tracker.state() == "tracking");
    const auto last_primary_frame = t;

    int takeover_frames = 0;
    int search_calls = 0;
    for (int i = 0; i < 20; ++i) {
      t += std::chrono::milliseconds(interval_ms);
      std::list<auto_aim::Armor> only_one{armor_one()};
      auto out = tracker.track(only_one, t);
      if (!out.empty()) {
        CHECK(out.front().name == auto_aim::ArmorName::one);
        takeover_frames = i + 1;
        break;
      }
      auto_aim::Plan plan = auto_aim::Searcher(CONFIG_PATH).search(t, 0.0, 0.0);
      CHECK(plan.control);
      ++search_calls;
    }
    CHECK(takeover_frames == 1);
    CHECK(search_calls == 0);
    CHECK(t - last_primary_frame == std::chrono::milliseconds(interval_ms));
    CHECK(tracker.state() == "tracking");

    // 接管后备选持续存在，不因总时长超过报告搜索等待2s而回落丢失/搜索。
    for (int i = 0; i < 20; ++i) {
      t += std::chrono::milliseconds(interval_ms);
      std::list<auto_aim::Armor> only_one{armor_one()};
      auto out = tracker.track(only_one, t);
      CHECK(!out.empty());
      CHECK(out.front().name == auto_aim::ArmorName::one);
    }
  }

  // 场景2：原目标消失且无任何其他目标时，才进入 temp_lost 并返回空；超阈值后回到 lost 可重锁。
  {
    auto_aim::Tracker tracker(CONFIG_PATH, solver);
    auto t = t0;
    for (int i = 0; i < 3; ++i) {
      t += 10ms;
      std::list<auto_aim::Armor> init{armor_three()};
      CHECK(!tracker.track(init, t).empty());
    }
    CHECK(tracker.state() == "tracking");

    int lost_state_frames = 0;
    for (int i = 0; i < 40; ++i) {
      t += 10ms;
      std::list<auto_aim::Armor> empty_frame;
      auto out = tracker.track(empty_frame, t);
      CHECK(out.empty());
      if (i == 0) CHECK(tracker.state() == "temp_lost");
      if (tracker.state() == "lost") ++lost_state_frames;
      else CHECK(tracker.state() == "temp_lost");
    }
    CHECK(tracker.state() == "lost");
    CHECK(lost_state_frames > 0);

    // 无目标容错期间只要第二目标重新出现，无需等满原容忍帧数即可恢复非空输出
    for (int i = 0; i < 3; ++i) {
      t += 10ms;
      std::list<auto_aim::Armor> only_one{armor_one()};
      auto out = tracker.track(only_one, t);
      CHECK(!out.empty() && out.front().name == auto_aim::ArmorName::one);
    }
  }

  // 场景3：原目标仍在场时，高优先级候选2帧确认切换且锁定正确候选；低优先级不抢占；边缘预切换2帧生效。
  {
    auto_aim::Tracker tracker(CONFIG_PATH, solver);
    auto t = t0;
    std::list<auto_aim::Armor> only_one{armor_one(0.5F, 0.5F)};
    CHECK(tracker.track(only_one, t).front().name == auto_aim::ArmorName::one);

    t += 10ms;
    std::list<auto_aim::Armor> both{armor_one(0.5F, 0.5F), armor_three()};
    auto f1 = tracker.track(both, t);
    CHECK(!f1.empty() && f1.front().name == auto_aim::ArmorName::one);
    t += 10ms;
    auto f2 = tracker.track(both, t);
    CHECK(!f2.empty() && f2.front().name == auto_aim::ArmorName::three);

    // 已跟踪最高优先级three后，低优先级one即使存在6帧以上也不抢占
    for (int i = 0; i < 8; ++i) {
      t += 10ms;
      auto out = tracker.track(both, t);
      CHECK(!out.empty() && out.front().name == auto_aim::ArmorName::three);
    }

    // 原目标进入画面边缘时，中心另一目标2帧预切换，全程不返回空
    auto edge_three = [&]() {
      return make_armor(solver, CLASS_RED_THREE_SMALL, auto_aim::ArmorName::three, 0.05F, 0.5F);
    };
    for (int i = 0; i < 2; ++i) {
      t += 10ms;
      std::list<auto_aim::Armor> edge_pair{edge_three(), armor_one(0.5F, 0.5F)};
      auto out = tracker.track(edge_pair, t);
      CHECK(!out.empty());
      if (i == 0) CHECK(out.front().name == auto_aim::ArmorName::three);
      else CHECK(out.front().name == auto_aim::ArmorName::one);
    }
  }

  std::remove(CONFIG_PATH.c_str());
  return 0;
}
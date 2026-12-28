#include <trajopt_common/macros.h>
TRAJOPT_IGNORE_WARNINGS_PUSH
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
TRAJOPT_IGNORE_WARNINGS_POP

#include <tesseract/common/resource_locator.h>
#include <tesseract/common/utils.h>
#include <tesseract/collision/types.h>
#include <tesseract/environment/environment.h>
#include <tesseract/geometry/impl/convex_mesh.h>
#include <tesseract/kinematics/joint_group.h>
#include <tesseract/scene_graph/graph.h>
#include <tesseract/scene_graph/joint.h>
#include <tesseract/scene_graph/link.h>
#include <tesseract/srdf/srdf_model.h>

#include <trajopt_common/collision_types.h>
#include <tesseract/common/logging.h>
#include <trajopt_ifopt/constraints/collision/continuous_collision_evaluators.h>

using namespace trajopt_ifopt;
using namespace tesseract::collision;
using namespace tesseract::environment;

namespace
{
/** @brief How many link entries came back under each continuous collision type */
struct CcTypeCounts
{
  int none{ 0 };
  int time0{ 0 };
  int time1{ 0 };
  int between{ 0 };

  std::string str() const
  {
    return "none=" + std::to_string(none) + " time0=" + std::to_string(time0) + " time1=" + std::to_string(time1) +
           " between=" + std::to_string(between);
  }
};

/**
 * @brief Assert the guarantees the cc_type/cc_time pair carries, and count the segment ends.
 *
 * The type fixes the time, not the reverse. A contact typed Time0 sits at the start of the segment
 * and carries cc_time 0; one typed Time1 sits at the end and carries cc_time 1; a link that took no
 * part in the cast is typed None and keeps a negative time. The converse must not be asserted: the
 * backend chooses Time0 or Time1 over Between from a support-function comparison with its own
 * tolerance, so a Between contact may legitimately carry a time arbitrarily close to 0 or 1.
 *
 * @return A count of the link entries under each type, so a failure says what did come back
 */
CcTypeCounts checkCcTypeInvariants(const ContactResultMap& contacts)
{
  CcTypeCounts counts;
  for (const auto& pair : contacts)
  {
    for (const auto& r : pair.second)
    {
      for (std::size_t j = 0; j < 2; ++j)
      {
        switch (r.cc_type[j])
        {
          case ContinuousCollisionType::CCType_Time0:
            EXPECT_TRUE(tesseract::common::almostEqualRelativeAndAbs(r.cc_time[j], 0.0));
            ++counts.time0;
            break;
          case ContinuousCollisionType::CCType_Time1:
            EXPECT_TRUE(tesseract::common::almostEqualRelativeAndAbs(r.cc_time[j], 1.0));
            ++counts.time1;
            break;
          case ContinuousCollisionType::CCType_Between:
            EXPECT_GE(r.cc_time[j], 0.0);
            EXPECT_LE(r.cc_time[j], 1.0);
            ++counts.between;
            break;
          case ContinuousCollisionType::CCType_None:
            EXPECT_LT(r.cc_time[j], 0.0);
            ++counts.none;
            break;
        }
      }
    }
  }
  return counts;
}

void checkRotatingWitness(int casts, double offset)
{
  namespace sg = tesseract::scene_graph;
  using tesseract::common::JointId;
  using tesseract::common::LinkId;
  using tesseract::common::VectorVector3d;
  const auto tetra = [](VectorVector3d points) {
    auto faces = std::make_shared<Eigen::VectorXi>(16);
    *faces << 3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3;
    auto shape = std::make_shared<sg::Collision>();
    shape->geometry = std::make_shared<tesseract::geometry::ConvexMesh>(
        std::make_shared<VectorVector3d>(std::move(points)), faces);
    return shape;
  };

  sg::Link obstacle{ LinkId("obstacle") }, hub{ LinkId("hub") }, rotor{ LinkId("rotor") };
  obstacle.collision.push_back(tetra({ { 1.125, -0.25, 0 }, { 1.5, -0.375, -0.125 },
                                       { 1.375, 0, -0.125 }, { 1.75, -0.25, 0.25 } }));
  VectorVector3d vertices{ { 1, 0, 0 }, { 0.25, 0.125, -0.125 }, { 0.25, -0.25, -0.125 }, { 0, 0, 0.25 } };
  for (auto& v : vertices)
    v.x() -= offset;  // Move the link frame without moving the solid.
  rotor.collision.push_back(tetra(std::move(vertices)));
  sg::Joint spin{ JointId("spin") }, mount{ JointId("mount") };
  spin.type = sg::JointType::REVOLUTE;
  spin.axis = Eigen::Vector3d::UnitZ();
  spin.limits = std::make_shared<sg::JointLimits>(-2, 2, 1, 1, 1, 1);
  spin.parent_link_id = obstacle.getId();
  spin.child_link_id = hub.getId();
  mount.type = sg::JointType::FIXED;
  mount.parent_link_id = hub.getId();
  mount.child_link_id = rotor.getId();
  mount.parent_to_joint_origin_transform.translation().x() = offset;
  sg::SceneGraph graph("probe");
  ASSERT_TRUE(graph.addLink(obstacle));
  ASSERT_TRUE(graph.addLink(hub, spin));
  ASSERT_TRUE(graph.addLink(rotor, mount));
  auto srdf = std::make_shared<tesseract::srdf::SRDFModel>();
  srdf->initString(graph, R"(<robot name="probe">
    <contact_managers_plugin_config filename="package://trajopt_common/data/contact_manager_plugins.yaml"/>
    </robot>)", tesseract::common::GeneralResourceLocator{});
  auto env = std::make_shared<Environment>();
  ASSERT_TRUE(env->init(graph, srdf));
  ASSERT_TRUE(env->setActiveContinuousContactManager("BulletCastBVHManager"));
  const auto group = env->getJointGroup("arm", { spin.getId() });
  constexpr double margin = 0.30;
  trajopt_common::TrajOptCollisionConfig cfg(margin, 1, {}, CollisionEvaluatorType::LVS_CONTINUOUS, 1.25);
  LVSContinuousCollisionEvaluator evaluator(group, env, cfg);
  const Eigen::VectorXd q = Eigen::VectorXd::Constant(1, casts * std::asin(0.5));
  trajopt_common::CollisionCacheData data;
  evaluator.calcCollisionData(data, -q, q, false, false, 1);
  ASSERT_EQ(data.contact_results_map.count(), 1);
  const auto& hit = data.contact_results_map.begin()->second.front();
  const std::size_t i = hit.link_ids[0] == rotor.getId() ? 0 : 1;
  ASSERT_EQ(hit.link_ids[i], rotor.getId());
  ASSERT_EQ(hit.cc_type[i], ContinuousCollisionType::CCType_Between);
  const auto equal = [](double x, double y) { return tesseract::common::almostEqualRelativeAndAbs(x, y); };
  ASSERT_PRED2(equal, hit.cc_time[i], 0.5 - 0.25 / casts);
  ASSERT_PRED2(equal, hit.distance, 1.125 - std::sqrt(3.0) / 2);
  ASSERT_PRED2(equal, hit.nearest_points[i].y(), -0.25);
  ASSERT_PRED2(equal, hit.nearest_points_local[i].x(), 1 - offset);

  // The moving tip at (1,0,0) sweeps a chord. The obstacle tip projects 1/4 along it.
  // d = 1.125 cos(m) - 0.25 sin(m) - cos(h), m=(q0+q1)/2, h=(q1-q0)/(2*casts).
  ASSERT_EQ(data.gradient_results_sets.size(), 1U);
  const auto& row = data.gradient_results_sets.front();
  ASSERT_EQ(row.results.size(), 1U);
  ASSERT_PRED2(equal, row.getMaxError(), margin - hit.distance);
  const auto& g0 = row.results.front().gradients[i];
  const auto& g1 = row.results.front().cc_gradients[i];
  ASSERT_TRUE(g0.has_gradient && g1.has_gradient);
  ASSERT_EQ(g0.gradient.size(), 1);
  ASSERT_EQ(g1.gradient.size(), 1);
  EXPECT_PRED2(equal, g0.scale * g0.gradient[0], -0.125 - 0.25 / casts);
  EXPECT_PRED2(equal, g1.scale * g1.gradient[0], -0.125 + 0.25 / casts);
}

// The plate starts 10 mm inside the left stop and ends 5 mm inside the right stop.
// Both stops belong to one link, so a closest-only query can hide the movable contact.
TEST(ClosestCast, ClosestIsSelectedAmongMovableContacts)  // NOLINT
{
  const std::string urdf =
      R"(<robot name="stops" xmlns:tesseract="http://ros.org/wiki/tesseract" tesseract:make_convex="false">
    <link name="stops">
      <collision><origin xyz="-0.09 0 0"/><geometry><box size="0.1 1 1"/></geometry></collision>
      <collision><origin xyz="0.295 0 0"/><geometry><box size="0.1 1 1"/></geometry></collision>
    </link>
    <link name="plate"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
    <joint name="x" type="prismatic"><parent link="stops"/><child link="plate"/>
      <axis xyz="1 0 0"/><limit effort="1" velocity="1" lower="-1" upper="1"/></joint>
  </robot>)";
  const std::string srdf = R"(<robot name="stops">
    <contact_managers_plugin_config filename="package://trajopt_common/data/contact_manager_plugins.yaml"/>
  </robot>)";
  auto env = std::make_shared<Environment>();
  ASSERT_TRUE(env->init(urdf, srdf, std::make_shared<tesseract::common::GeneralResourceLocator>()));
  ASSERT_TRUE(env->setActiveContinuousContactManager("BulletCastBVHManager"));
  const auto group = env->getJointGroup("arm", { "x" });
  trajopt_common::TrajOptCollisionConfig cfg(0.01, 1);
  cfg.collision_check_config.type = CollisionEvaluatorType::CONTINUOUS;
  cfg.collision_check_config.contact_request.type = ContactTestType::CLOSEST;
  LVSContinuousCollisionEvaluator evaluator(group, env, cfg);

  const Eigen::VectorXd left = Eigen::VectorXd::Zero(1);
  const Eigen::VectorXd right = Eigen::VectorXd::Constant(1, 0.2);
  trajopt_common::CollisionCacheData data;
  for (const bool reverse : { false, true })
  {
    for (const bool fix_left : { false, true })
    {
      evaluator.calcCollisionData(
          data, reverse ? right : left, reverse ? left : right, !reverse && fix_left, reverse && fix_left, 1);
      ASSERT_EQ(data.contact_results_map.count(), 1);
      const auto& contact = data.contact_results_map.begin()->second.front();
      // One tenth of the separation of the two penetration depths, in metres.
      constexpr double depth_tolerance = (0.010 - 0.005) / 10;
      EXPECT_NEAR(contact.distance, fix_left ? -0.005 : -0.010, depth_tolerance);
      ASSERT_EQ(data.gradient_results_sets.size(), 1U);
    }
  }
}

TEST(RotatingWitness, SingleCastControl) { checkRotatingWitness(1, 0); }
TEST(RotatingWitness, SingleCastShiftedFrame) { checkRotatingWitness(1, 0.5); }
TEST(RotatingWitness, InteriorCast) { checkRotatingWitness(3, 0); }
TEST(RotatingWitness, InteriorCastShiftedFrame) { checkRotatingWitness(3, 0.5); }
}  // namespace

class ContinuousCollisionEvaluatorTest : public testing::Test
{
public:
  Environment::Ptr env = std::make_shared<Environment>();

  void SetUp() override
  {
    const std::filesystem::path urdf_file(std::string(TRAJOPT_DATA_DIR) + "/spherebot.urdf");
    const std::filesystem::path srdf_file(std::string(TRAJOPT_DATA_DIR) + "/spherebot.srdf");

    const tesseract::common::ResourceLocator::Ptr locator =
        std::make_shared<tesseract::common::GeneralResourceLocator>();
    ASSERT_TRUE(env->init(urdf_file, srdf_file, locator));

    tesseract::common::getLogger()->set_level(spdlog::level::err);
  }

  static trajopt_common::TrajOptCollisionConfig makeConfig(CollisionEvaluatorType type)
  {
    trajopt_common::TrajOptCollisionConfig config(0.02, 1);
    config.collision_check_config.type = type;
    config.collision_check_config.longest_valid_segment_length = 0.05;
    config.collision_margin_buffer = 0.05;
    return config;
  }
};

// A segment subdivided into casts ends at the last cast, so a contact there is at cc_time 1 and
// must be typed Time1.
//
// The end joint values need real margin on both sides: the manager types a contact Time1 only when
// its support-function comparison places the deepest approach at the far end of the cast. Measured
// at longest_valid_segment_length 0.05, a Time1 comes back for a (d, -d) end value with d in
// [-0.74, -0.27]; -0.5 is central, ~0.24 from either edge, and holds for every
// longest_valid_segment_length from 0.03 to 0.08.
TEST_F(ContinuousCollisionEvaluatorTest, LVSContinuousSegmentEndIsTime1)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");
  LVSContinuousCollisionEvaluator evaluator(manip, env, makeConfig(CollisionEvaluatorType::LVS_CONTINUOUS));

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  trajopt_common::CollisionCacheData data;
  evaluator.calcCollisionData(data, dof_vals0, dof_vals1, false, false, 1000);

  ASSERT_FALSE(data.contact_results_map.empty());
  const CcTypeCounts counts = checkCcTypeInvariants(data.contact_results_map);
  EXPECT_GT(counts.time1, 0) << "Nothing was typed Time1, so the arm marking the end of a subdivided segment never "
                                "fired. Types seen: "
                             << counts.str();
}

// The discrete evaluator enumerates sub-states rather than the casts between them, so its last
// index is one higher. It is the control for the test above: both must hold the same invariant.
TEST_F(ContinuousCollisionEvaluatorTest, LVSDiscreteSegmentEndIsTime1)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");
  LVSDiscreteCollisionEvaluator evaluator(manip, env, makeConfig(CollisionEvaluatorType::LVS_DISCRETE));

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  trajopt_common::CollisionCacheData data;
  evaluator.calcCollisionData(data, dof_vals0, dof_vals1, false, false, 1000);

  ASSERT_FALSE(data.contact_results_map.empty());
  const CcTypeCounts counts = checkCcTypeInvariants(data.contact_results_map);
  EXPECT_GT(counts.time1, 0) << "Nothing was typed Time1, so the arm marking the end of a subdivided segment never "
                                "fired. Types seen: "
                             << counts.str();
}

// CONTINUOUS casts a segment once whatever longest_valid_segment_length says; sub-stepping it is
// what LVS_CONTINUOUS is for. The segment is about seven configured lengths long, so a sub-stepped
// check reports a contact for every sub-cast within the contact distance where a single cast
// reports one per pair.
TEST_F(ContinuousCollisionEvaluatorTest, ContinuousCastsSegmentOnce)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");
  LVSContinuousCollisionEvaluator continuous(manip, env, makeConfig(CollisionEvaluatorType::CONTINUOUS));

  // The same length under LVS_CONTINUOUS sub-steps the segment
  LVSContinuousCollisionEvaluator sub_stepped(manip, env, makeConfig(CollisionEvaluatorType::LVS_CONTINUOUS));

  // An LVS_CONTINUOUS check whose segment is shorter than the configured length is a single cast
  trajopt_common::TrajOptCollisionConfig single_cast_config = makeConfig(CollisionEvaluatorType::LVS_CONTINUOUS);
  single_cast_config.collision_check_config.longest_valid_segment_length = 1.0;
  LVSContinuousCollisionEvaluator single_cast(manip, env, single_cast_config);

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  trajopt_common::CollisionCacheData continuous_data;
  continuous.calcCollisionData(continuous_data, dof_vals0, dof_vals1, false, false, 1000);
  trajopt_common::CollisionCacheData sub_stepped_data;
  sub_stepped.calcCollisionData(sub_stepped_data, dof_vals0, dof_vals1, false, false, 1000);
  trajopt_common::CollisionCacheData single_cast_data;
  single_cast.calcCollisionData(single_cast_data, dof_vals0, dof_vals1, false, false, 1000);

  const ContactResultMap& continuous_results = continuous_data.contact_results_map;
  const ContactResultMap& sub_stepped_results = sub_stepped_data.contact_results_map;
  const ContactResultMap& single_cast_results = single_cast_data.contact_results_map;
  ASSERT_FALSE(single_cast_results.empty());
  // Sub-stepping must change the result on this segment, or the comparison below cannot tell a
  // sub-stepped check from a single cast
  ASSERT_GT(sub_stepped_results.count(), single_cast_results.count());
  EXPECT_EQ(continuous_results.count(), single_cast_results.count());
  EXPECT_TRUE(continuous_results == single_cast_results);
}

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

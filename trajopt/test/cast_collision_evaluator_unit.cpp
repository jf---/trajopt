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

#include <trajopt/collision_terms.hpp>
#include <trajopt_common/collision_types.h>
#include <tesseract/common/logging.h>

using namespace trajopt;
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

// Zero-offset RotatingWitness from continuous_collision_evaluator_unit.cpp, through the legacy SCO expression.
void checkLegacyRotatingWitness(int casts)
{
  namespace sg = tesseract::scene_graph;
  using tesseract::common::JointId;
  using tesseract::common::LinkId;
  using tesseract::common::VectorVector3d;
  const auto tetra = [](VectorVector3d points) {
    auto faces = std::make_shared<Eigen::VectorXi>(16);
    *faces << 3, 0, 2, 1, 3, 0, 1, 3, 3, 0, 3, 2, 3, 1, 2, 3;
    auto shape = std::make_shared<sg::Collision>();
    shape->geometry =
        std::make_shared<tesseract::geometry::ConvexMesh>(std::make_shared<VectorVector3d>(std::move(points)), faces);
    return shape;
  };

  sg::Link obstacle{ LinkId("obstacle") }, hub{ LinkId("hub") }, rotor{ LinkId("rotor") };
  obstacle.collision.push_back(
      tetra({ { 1.125, -0.25, 0 }, { 1.5, -0.375, -0.125 }, { 1.375, 0, -0.125 }, { 1.75, -0.25, 0.25 } }));
  rotor.collision.push_back(tetra({ { 1, 0, 0 }, { 0.25, 0.125, -0.125 }, { 0.25, -0.25, -0.125 }, { 0, 0, 0.25 } }));
  sg::Joint spin{ JointId("spin") }, mount{ JointId("mount") };
  spin.type = sg::JointType::REVOLUTE;
  spin.axis = Eigen::Vector3d::UnitZ();
  spin.limits = std::make_shared<sg::JointLimits>(-2, 2, 1, 1, 1, 1);
  spin.parent_link_id = obstacle.getId();
  spin.child_link_id = hub.getId();
  mount.type = sg::JointType::FIXED;
  mount.parent_link_id = hub.getId();
  mount.child_link_id = rotor.getId();
  sg::SceneGraph graph("probe");
  ASSERT_TRUE(graph.addLink(obstacle));
  ASSERT_TRUE(graph.addLink(hub, spin));
  ASSERT_TRUE(graph.addLink(rotor, mount));
  auto srdf = std::make_shared<tesseract::srdf::SRDFModel>();
  srdf->initString(graph,
                   R"(<robot name="probe">
    <contact_managers_plugin_config filename="package://trajopt_common/data/contact_manager_plugins.yaml"/>
    </robot>)",
                   tesseract::common::GeneralResourceLocator{});
  auto env = std::make_shared<Environment>();
  ASSERT_TRUE(env->init(graph, srdf));
  ASSERT_TRUE(env->setActiveContinuousContactManager("BulletCastBVHManager"));
  const auto group = env->getJointGroup("arm", { spin.getId() });
  const trajopt_common::TrajOptCollisionConfig cfg(0.30, 1, {}, CollisionEvaluatorType::LVS_CONTINUOUS, 1.25);
  const sco::Var start(std::make_shared<sco::VarRep>(0, "start", nullptr));
  const sco::Var end(std::make_shared<sco::VarRep>(1, "end", nullptr));
  CastCollisionEvaluator evaluator(
      group, env, cfg, { start }, { end }, CollisionExpressionEvaluatorType::START_FREE_END_FREE);
  const double q = casts * std::asin(0.5);
  const DblVec x{ -q, q };
  sco::AffExprVector rows;
  DblVec margins, coeffs;
  evaluator.CalcDistExpressions(x, rows, margins, coeffs);
  ASSERT_EQ(rows.size(), 1U);
  const auto& row = rows.front();
  const auto equal = [](double a, double b) { return tesseract::common::almostEqualRelativeAndAbs(a, b); };
  ASSERT_PRED2(equal, row.value(x), 1.125 - std::sqrt(3.0) / 2);

  // The obstacle projects 1/4 along the chord from -pi/6 to pi/6.
  EXPECT_PRED2(equal, row.value(DblVec{ 1, 0 }) - row.constant, -0.125 - 0.25 / casts);
  EXPECT_PRED2(equal, row.value(DblVec{ 0, 1 }) - row.constant, -0.125 + 0.25 / casts);
}

TEST(LegacyRotatingWitness, SingleCastControl) { checkLegacyRotatingWitness(1); }
TEST(LegacyRotatingWitness, InteriorCast) { checkLegacyRotatingWitness(3); }
}  // namespace

class CastCollisionEvaluatorTest : public testing::Test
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
};

// A segment subdivided into casts ends at the last cast, so a contact there is at cc_time 1 and
// must be typed Time1. CalcCollisions on joint values does not read the variable vectors, so the
// evaluator is constructed with empty ones.
//
// The end joint values need real margin on both sides: the manager types a contact Time1 only when
// its support-function comparison places the deepest approach at the far end of the cast. Measured
// at longest_valid_segment_length 0.05, a Time1 comes back for a (d, -d) end value with d in
// [-0.74, -0.27]; -0.5 is central, ~0.24 from either edge, and holds for every
// longest_valid_segment_length from 0.03 to 0.08.
TEST_F(CastCollisionEvaluatorTest, SubdividedSegmentEndIsTime1)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");

  trajopt_common::TrajOptCollisionConfig config(0.02, 1);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_CONTINUOUS;
  config.collision_check_config.longest_valid_segment_length = 0.05;
  config.collision_margin_buffer = 0.05;

  CastCollisionEvaluator evaluator(
      manip, env, config, sco::VarVector{}, sco::VarVector{}, CollisionExpressionEvaluatorType::START_FREE_END_FREE);

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  ContactResultMap dist_results;
  evaluator.CalcCollisions(dof_vals0, dof_vals1, dist_results);

  ASSERT_FALSE(dist_results.empty());
  const CcTypeCounts counts = checkCcTypeInvariants(dist_results);
  EXPECT_GT(counts.time1, 0) << "Nothing was typed Time1, so the arm marking the end of a subdivided segment never "
                                "fired. Types seen: "
                             << counts.str();
}

// A fixed end variable cannot be moved away from a contact, so a contact at the segment's end is
// dropped rather than costed. That filtering keys off the Time1 type, which is what makes the
// typing above load-bearing rather than cosmetic: the same run typed Between survives the filter
// and contributes a term the solver cannot act on.
TEST_F(CastCollisionEvaluatorTest, SubdividedSegmentEndIsFilteredWhenEndFixed)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");

  trajopt_common::TrajOptCollisionConfig config(0.02, 1);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_CONTINUOUS;
  config.collision_check_config.longest_valid_segment_length = 0.05;
  config.collision_margin_buffer = 0.05;

  CastCollisionEvaluator evaluator(
      manip, env, config, sco::VarVector{}, sco::VarVector{}, CollisionExpressionEvaluatorType::START_FREE_END_FIXED);

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  ContactResultMap dist_results;
  evaluator.CalcCollisions(dof_vals0, dof_vals1, dist_results);

  ASSERT_FALSE(dist_results.empty());
  const CcTypeCounts counts = checkCcTypeInvariants(dist_results);
  EXPECT_EQ(counts.time1, 0) << "A contact at the end of the segment survived the fixed-end filter. Types seen: "
                             << counts.str();
}

// CONTINUOUS casts a segment once whatever longest_valid_segment_length says; sub-stepping it is
// what LVS_CONTINUOUS is for. The segment is about seven configured lengths long, so a sub-stepped
// check reports a contact for every sub-cast within the contact distance where a single cast
// reports one per pair.
TEST_F(CastCollisionEvaluatorTest, ContinuousCastsSegmentOnce)  // NOLINT
{
  auto manip = env->getJointGroup("manipulator");

  trajopt_common::TrajOptCollisionConfig config(0.02, 1);
  config.collision_check_config.type = CollisionEvaluatorType::CONTINUOUS;
  config.collision_check_config.longest_valid_segment_length = 0.05;
  config.collision_margin_buffer = 0.05;
  CastCollisionEvaluator continuous(
      manip, env, config, sco::VarVector{}, sco::VarVector{}, CollisionExpressionEvaluatorType::START_FREE_END_FREE);

  // The same length under LVS_CONTINUOUS sub-steps the segment
  config.collision_check_config.type = CollisionEvaluatorType::LVS_CONTINUOUS;
  CastCollisionEvaluator sub_stepped(
      manip, env, config, sco::VarVector{}, sco::VarVector{}, CollisionExpressionEvaluatorType::START_FREE_END_FREE);

  // An LVS_CONTINUOUS check whose segment is shorter than the configured length is a single cast
  config.collision_check_config.longest_valid_segment_length = 1.0;
  CastCollisionEvaluator single_cast(
      manip, env, config, sco::VarVector{}, sco::VarVector{}, CollisionExpressionEvaluatorType::START_FREE_END_FREE);

  Eigen::VectorXd dof_vals0(2);
  dof_vals0 << -0.75, 0.75;
  Eigen::VectorXd dof_vals1(2);
  dof_vals1 << -0.5, 0.5;

  ContactResultMap continuous_results;
  continuous.CalcCollisions(dof_vals0, dof_vals1, continuous_results);
  ContactResultMap sub_stepped_results;
  sub_stepped.CalcCollisions(dof_vals0, dof_vals1, sub_stepped_results);
  ContactResultMap single_cast_results;
  single_cast.CalcCollisions(dof_vals0, dof_vals1, single_cast_results);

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

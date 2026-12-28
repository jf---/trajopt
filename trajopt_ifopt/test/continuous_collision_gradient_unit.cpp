/**
 * @file continuous_collision_gradient_unit.cpp
 * @brief  Unit test for the different methods for combining the gradients
 *
 * @author Levi Armstrong
 * @author Matthew Powelson
 * @date June 1, 2021
 *
 * @copyright Copyright (c) 2021, Southwest Research Institute
 *
 * @par License
 * Software License Agreement (Apache License)
 * @par
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * @par
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <trajopt_common/macros.h>
TRAJOPT_IGNORE_WARNINGS_PUSH
#include <ctime>
#include <gtest/gtest.h>
#include <tesseract/common/logging.h>
#include <tesseract/common/resource_locator.h>
#include <tesseract/collision/continuous_contact_manager.h>
#include <tesseract/kinematics/joint_group.h>
#include <tesseract/state_solver/state_solver.h>
#include <tesseract/scene_graph/scene_state.h>
#include <tesseract/environment/environment.h>
#include <tesseract/environment/utils.h>
#include <tesseract/common/types.h>
#include <trajopt_common/collision_types.h>
#include <trajopt_common/config.hpp>
#include <trajopt_common/eigen_conversions.hpp>
#include <trajopt_common/stl_to_string.hpp>
TRAJOPT_IGNORE_WARNINGS_POP

#include <trajopt_common/collision_utils.h>
#include <trajopt_ifopt/constraints/collision/continuous_collision_numerical_constraint.h>
#include <trajopt_ifopt/core/problem.h>
#include <trajopt_ifopt/constraints/collision/continuous_collision_constraint.h>
#include <trajopt_ifopt/constraints/collision/continuous_collision_evaluators.h>
#include <trajopt_ifopt/constraints/joint_position_constraint.h>
#include <trajopt_ifopt/variable_sets/nodes_variables.h>
#include <trajopt_ifopt/variable_sets/node.h>
#include <trajopt_ifopt/variable_sets/var.h>
#include <trajopt_ifopt/utils/numeric_differentiation.h>
#include <trajopt_ifopt/utils/ifopt_utils.h>

using namespace trajopt_ifopt;
using namespace std;
using namespace trajopt_common;
using namespace tesseract::environment;
using namespace tesseract::kinematics;
using namespace tesseract::collision;
using namespace tesseract::scene_graph;
using namespace tesseract::geometry;
using namespace tesseract::common;

class ContinuousCollisionGradientTest : public testing::TestWithParam<const char*>
{
public:
  Environment::Ptr env = std::make_shared<Environment>(); /**< Tesseract */

  void SetUp() override
  {
    const std::filesystem::path urdf_file(std::string(TRAJOPT_DATA_DIR) + "/spherebot.urdf");
    const std::filesystem::path srdf_file(std::string(TRAJOPT_DATA_DIR) + "/spherebot.srdf");

    const ResourceLocator::Ptr locator = std::make_shared<tesseract::common::GeneralResourceLocator>();
    EXPECT_TRUE(env->init(urdf_file, srdf_file, locator));

    tesseract::common::getLogger()->set_level(spdlog::level::err);
  }
};

void runContinuousGradientTest(const Environment::Ptr& env, double coeff)
{
  SceneState::JointValues ipos;
  ipos["spherebot_x_joint"] = -1.9;
  ipos["spherebot_y_joint"] = 0;
  env->setState(ipos);

  std::vector<ContactResultMap> collisions;
  const StateSolver::Ptr state_solver = env->getStateSolver();
  const ContinuousContactManager::Ptr manager = env->getContinuousContactManager();
  const JointGroup::ConstPtr manip = env->getJointGroup("manipulator");
  const std::vector<Bounds> bounds = toBounds(manip->getLimits().joint_limits);

  manager->setActiveCollisionObjects(manip->getActiveLinkIds());
  manager->setDefaultCollisionMargin(0);

  collisions.clear();

  // 1) Add Variables
  std::vector<std::unique_ptr<Node>> nodes;
  std::vector<std::shared_ptr<const Var>> vars;
  std::vector<Eigen::VectorXd> positions;
  const std::vector<std::string> joint_names = tesseract::common::toNames(manip->getJointIds());
  {
    nodes.push_back(std::make_unique<Node>("Joint_Position_0"));
    Eigen::VectorXd pos(2);
    pos << -1.9, 0;
    positions.push_back(pos);
    vars.push_back(nodes.back()->addVar("position", joint_names, pos, bounds));
  }

  {
    nodes.push_back(std::make_unique<Node>("Joint_Position_1"));
    Eigen::VectorXd pos(2);
    pos << 0, 1.9;
    positions.push_back(pos);
    vars.push_back(nodes.back()->addVar("position", joint_names, pos, bounds));
  }

  {
    nodes.push_back(std::make_unique<Node>("Joint_Position_2"));
    Eigen::VectorXd pos(2);
    pos << 1.9, 3.8;
    positions.push_back(pos);
    vars.push_back(nodes.back()->addVar("position", joint_names, pos, bounds));
  }
  auto variables = std::make_shared<NodesVariables>("joint_trajectory", std::move(nodes));

  // 2) Create the problem
  Problem nlp(variables);

  // Step 3: Setup collision
  const double margin_coeff = coeff;
  const double margin = 0.02;
  trajopt_common::TrajOptCollisionConfig trajopt_collision_config(margin, margin_coeff);
  trajopt_collision_config.collision_check_config.type = tesseract::collision::CollisionEvaluatorType::LVS_CONTINUOUS;
  trajopt_collision_config.collision_margin_buffer = 0.05;

  for (std::size_t i = 1; i < vars.size(); ++i)
  {
    auto collision_evaluator = std::make_shared<LVSContinuousCollisionEvaluator>(manip, env, trajopt_collision_config);

    const std::array<std::shared_ptr<const Var>, 2> position_vars{ vars[i - 1], vars[i] };
    auto cnt = std::make_shared<ContinuousCollisionConstraint>(collision_evaluator, position_vars, false, false, 3);
    nlp.addConstraintSet(cnt);
  }

  nlp.setVariables(variables->getValues().data());
  std::cout << "Jacobian: \n" << nlp.getJacobianOfConstraints().toDense() << '\n';
  std::vector<double> init_vals{ -1.9, 0, 0, 1.9, 1.9, 3.8 };
  const Jacobian num_jac_block = calcNumericalConstraintGradient(init_vals.data(), nlp, 1e-8);
  std::cout << "Numerical Jacobian: \n" << num_jac_block.toDense() << '\n';
}

TEST_F(ContinuousCollisionGradientTest, ContinuousCollisionGradientTest)  // NOLINT
{
  TESSERACT_LOG_DEBUG("ContinuousCollisionGradientTest, ContinuousCollisionGradientTest");
  runContinuousGradientTest(env, 1);
  runContinuousGradientTest(env, 10);
}

TEST_F(ContinuousCollisionGradientTest, RequiresEvaluatorAndBothEndpointVariables)  // NOLINT
{
  const auto group = env->getJointGroup("manipulator");
  const auto names = toNames(group->getJointIds());
  const auto bounds = toBounds(group->getLimits().joint_limits);
  TrajOptCollisionConfig config(0.25, 20);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_DISCRETE;
  auto evaluator = std::make_shared<LVSDiscreteCollisionEvaluator>(group, env, config);
  Node a("a");
  Node b("b");
  const std::array<std::shared_ptr<const Var>, 2> pair{ a.addVar("position", names, Eigen::Vector2d::Zero(), bounds),
                                                        b.addVar("position", names, Eigen::Vector2d::Zero(), bounds) };

  ASSERT_THROW(ContinuousCollisionConstraint(nullptr, pair, false, false), std::invalid_argument);
  ASSERT_THROW(ContinuousCollisionConstraintD(nullptr, pair, false, false), std::invalid_argument);
  ASSERT_THROW(ContinuousCollisionNumericalConstraint(nullptr, pair, false, false), std::invalid_argument);
  for (std::size_t missing : { 0U, 1U })
  {
    auto endpoints = pair;
    endpoints[missing] = nullptr;
    EXPECT_THROW(ContinuousCollisionConstraint(evaluator, endpoints, false, false), std::invalid_argument);
    EXPECT_THROW(ContinuousCollisionConstraintD(evaluator, endpoints, false, false), std::invalid_argument);
    EXPECT_THROW(ContinuousCollisionNumericalConstraint(evaluator, endpoints, false, false), std::invalid_argument);
  }
}

// For a metre-scale witness the central difference loses a few units of
// roundoff per position, divided by the perturbation in joint units.
const double slope_roundoff =
    8 * std::numeric_limits<double>::epsilon() / std::cbrt(std::numeric_limits<double>::epsilon());

TEST_F(ContinuousCollisionGradientTest, MaximumUsesOneContactForBothBlocks)  // NOLINT
{
  const auto group = env->getJointGroup("manipulator");
  const auto names = toNames(group->getJointIds());
  const auto bounds = toBounds(group->getLimits().joint_limits);
  TrajOptCollisionConfig config(0.25, 20);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_DISCRETE;
  config.collision_check_config.longest_valid_segment_length = 0.09375;
  auto evaluator = std::make_shared<LVSDiscreteCollisionEvaluator>(group, env, config);

  // The two radii sum to 1 m and the fixed sphere is at y = 0.75 m.
  // Hence error = 2 - y. A 1/8 m segment has one interior sample, at its midpoint.
  auto check = [&](double y0, double y1, bool fixed0, bool fixed1, double value, double dy0, double dy1) {
    std::vector<std::unique_ptr<Node>> nodes;
    nodes.push_back(std::make_unique<Node>("start"));
    auto a = nodes.back()->addVar("position", names, Eigen::Vector2d(0, y0), bounds);
    nodes.push_back(std::make_unique<Node>("end"));
    auto b = nodes.back()->addVar("position", names, Eigen::Vector2d(0, y1), bounds);
    auto vars = std::make_shared<NodesVariables>("path", std::move(nodes));
    const std::array<std::shared_ptr<const Var>, 2> pair{ a, b };
    ContinuousCollisionConstraint c(evaluator, pair, fixed0, fixed1);
    c.linkWithVariables(vars);
    c.update();
    EXPECT_DOUBLE_EQ(c.getValues()[0], value);
    const auto jac = c.getJacobian();
    EXPECT_DOUBLE_EQ(jac.coeff(0, a->getIndex() + 1), dy0);
    EXPECT_DOUBLE_EQ(jac.coeff(0, b->getIndex() + 1), dy1);
    ContinuousCollisionNumericalConstraint numerical(evaluator, pair, fixed0, fixed1);
    numerical.linkWithVariables(vars);
    numerical.update();
    EXPECT_DOUBLE_EQ(numerical.getValues()[0], value);
    const auto num = numerical.getJacobian();
    if (fixed0 || fixed1)
      EXPECT_EQ(num.coeff(0, (fixed0 ? a : b)->getIndex() + 1), 0);
    EXPECT_TRUE(num.toDense().isApprox(jac.toDense(), slope_roundoff));
  };
  check(1.8125, 1.9375, false, false, 0.1875, -1, 0);
  check(1.9375, 1.8125, false, false, 0.1875, 0, -1);
  check(1.8125, 1.8125, false, false, 0.1875, -1, 0);  // exact tie, first sample
  check(1.8125, 1.9375, true, false, 0.125, 0, -0.5);
  check(1.9375, 1.8125, false, true, 0.125, -0.5, 0);
  check(1.8125, 1.875, false, true, 0.1875, -1, 0);  // one eligible contact

  // A forward step of 1e-8 adds a midpoint only for the second length.
  for (double length : { 0.12500002, 0.125000005 })
  {
    SCOPED_TRACE(length);
    config.collision_check_config.longest_valid_segment_length = length;
    evaluator = std::make_shared<LVSDiscreteCollisionEvaluator>(group, env, config);
    check(1.8125, 1.9375, true, false, 0.0625, 0, -1);
  }
}

TEST_F(ContinuousCollisionGradientTest, SharedAndReversedEndpointColumns)  // NOLINT
{
  const auto group = env->getJointGroup("manipulator");
  const auto names = toNames(group->getJointIds());
  const auto bounds = toBounds(group->getLimits().joint_limits);
  TrajOptCollisionConfig config(0.25, 20);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_DISCRETE;
  config.collision_check_config.longest_valid_segment_length = 0.09375;
  auto evaluator = std::make_shared<LVSDiscreteCollisionEvaluator>(group, env, config);
  std::vector<std::unique_ptr<Node>> nodes;
  nodes.push_back(std::make_unique<Node>("a"));
  auto a = nodes.back()->addVar("position", names, Eigen::Vector2d(0, 1.8125), bounds);
  nodes.push_back(std::make_unique<Node>("b"));
  auto b = nodes.back()->addVar("position", names, Eigen::Vector2d(0, 1.9375), bounds);
  auto vars = std::make_shared<NodesVariables>("path", std::move(nodes));

  using Pair = std::array<std::shared_ptr<const Var>, 2>;
  for (const auto& pair : { Pair{ a, b }, Pair{ a, a }, Pair{ b, a } })
  {
    SCOPED_TRACE(pair[0]->getIndex());
    SCOPED_TRACE(pair[1]->getIndex());
    const bool shared = pair[0] == pair[1];
    ContinuousCollisionNumericalConstraint numerical(evaluator, pair, false, false, 2, true);
    numerical.linkWithVariables(vars);
    numerical.update();
    const auto num = numerical.getJacobian();
    EXPECT_EQ(num.nonZeros(), shared ? 4 : 8);
    EXPECT_NEAR(num.coeff(0, a->getIndex() + 1), -1, slope_roundoff);
    EXPECT_EQ(num.coeff(0, b->getIndex() + 1), 0);
    EXPECT_TRUE(num.toDense().row(1).isZero(0));

    ContinuousCollisionConstraintD dynamic(evaluator, pair, false, false);
    dynamic.linkWithVariables(vars);
    ASSERT_EQ(dynamic.update(), shared ? 2 : 3);
    const auto jac = dynamic.getJacobian();
    const auto values = dynamic.getValues();
    for (Eigen::Index i = 0; i < jac.rows(); ++i)
    {
      Eigen::Index previous = -1;
      for (Jacobian::InnerIterator it(jac, i); it; ++it)
      {
        EXPECT_GT(it.col(), previous);
        previous = it.col();
      }
      // Each sample's error is 1/16 + (weight of a) / 8, including when both ends are a.
      const double weight = (values[i] - 0.0625) / 0.125;
      EXPECT_DOUBLE_EQ(jac.coeff(i, a->getIndex() + 1), -weight);
      EXPECT_DOUBLE_EQ(jac.coeff(i, b->getIndex() + 1), weight - 1);
    }
  }
}

TEST_F(ContinuousCollisionGradientTest, AdditionalSamplesCannotDuplicateMerit)  // NOLINT
{
  const auto group = env->getJointGroup("manipulator");
  const auto names = toNames(group->getJointIds());
  const auto bounds = toBounds(group->getLimits().joint_limits);
  TrajOptCollisionConfig config(0.25, 20);
  config.collision_check_config.type = CollisionEvaluatorType::LVS_DISCRETE;
  // A 1/8 m segment sampled twice. Errors at the three samples are 3/16, 2/16 and 1/16 m.
  config.collision_check_config.longest_valid_segment_length = 0.09375;
  auto evaluator = std::make_shared<LVSDiscreteCollisionEvaluator>(group, env, config);
  std::vector<std::unique_ptr<Node>> nodes;
  nodes.push_back(std::make_unique<Node>("start"));
  auto a = nodes.back()->addVar("position", names, Eigen::Vector2d(0, 1.8125), bounds);
  nodes.push_back(std::make_unique<Node>("end"));
  auto b = nodes.back()->addVar("position", names, Eigen::Vector2d(0, 1.9375), bounds);
  auto vars = std::make_shared<NodesVariables>("path", std::move(nodes));
  const std::array<std::shared_ptr<const Var>, 2> pair{ a, b };

  for (bool fixed_start : { false, true })
  {
    ContinuousCollisionConstraint analytic(evaluator, pair, fixed_start, false, 2);
    ContinuousCollisionNumericalConstraint numerical(evaluator, pair, fixed_start, false, 2);
    analytic.linkWithVariables(vars);
    numerical.linkWithVariables(vars);
    analytic.update();
    numerical.update();
    const Eigen::Vector2d expected(fixed_start ? 0.125 : 0.1875, -evaluator->getCollisionMarginBuffer());
    EXPECT_EQ(analytic.getValues(), expected);
    EXPECT_EQ(numerical.getValues(), expected);
    const auto jac = analytic.getJacobian();
    EXPECT_TRUE(jac.toDense().row(1).isZero(0));
    EXPECT_TRUE(numerical.getJacobian().toDense().isApprox(jac.toDense(), slope_roundoff));
  }
}

TEST(CollisionMaximum, FreeBlockNeedsANonzeroWeight)  // NOLINT
{
  using Type = ContinuousCollisionType;
  GradientResultsSet group;
  group.is_continuous = true;
  GradientResults at_start;
  at_start.error_with_buffer = at_start.error = 0.25;
  at_start.gradients[0].has_gradient = true;
  at_start.gradients[0].cc_type = Type::CCType_Between;
  at_start.cc_gradients[0] = at_start.gradients[0];
  at_start.cc_gradients[0].scale = 0;
  group.add(at_start);

  GradientResults at_end;
  at_end.error_with_buffer = at_end.error = 0.125;
  at_end.cc_gradients[0].has_gradient = true;
  at_end.cc_gradients[0].cc_type = Type::CCType_Time1;
  group.add(at_end);

  EXPECT_EQ(group.getMaxErrorResult(true, false), &group.results[1]);
  EXPECT_EQ(group.getMaxErrorResult(false, true), &group.results[0]);
  EXPECT_EQ(group.getMaxErrorResult(true, true), nullptr);
  EXPECT_EQ(group.getMaxErrorT1(), at_end.error);
  EXPECT_EQ(group.getMaxErrorWithBufferT1(), at_end.error_with_buffer);
}

TEST(CollisionMaximum, FixedOnlyTieAndNegativeErrors)  // NOLINT
{
  GradientResultsSet set;
  GradientResults g;
  g.error = -0.125;
  g.gradients[1].has_gradient = true;
  g.gradients[1].cc_type = ContinuousCollisionType::CCType_Time1;
  set.add(g);
  EXPECT_EQ(set.getMaxErrorResult(false, true), nullptr);
  g.gradients[1].cc_type = ContinuousCollisionType::CCType_None;
  set.add(g);
  g.error = -0.25;
  set.add(g);
  EXPECT_EQ(set.getMaxErrorResult(false, true), &set.results[1]);
  EXPECT_EQ(set.getMaxErrorResult(false, false), &set.results[0]);
}

TEST(CollisionWitness, WristRollAtCastEnd)  // NOLINT
{
  Environment env;
  const std::filesystem::path data(TRAJOPT_DATA_DIR);
  ASSERT_TRUE(env.init(data / "arm_around_table.urdf", data / "pr2.srdf", std::make_shared<GeneralResourceLocator>()));
  const auto group = env.getJointGroup("right_arm");
  ASSERT_EQ(group->getJointIds().back(), JointId("r_wrist_roll_joint"));
  const Eigen::VectorXd q0 = Eigen::VectorXd::Zero(group->numJoints());
  Eigen::VectorXd q1 = q0;
  const Eigen::Index roll = q1.size() - 1;
  q1[roll] = 1.0;
  ContactResult c;
  c.distance = 0;
  const LinkId wrist("r_wrist_roll_link");
  c.link_ids[0] = env.getRootLinkId();
  c.link_ids[1] = wrist;
  c.transform[1] = group->calcFwdKin(q0).at(wrist);
  c.cc_transform[1] = group->calcFwdKin(q1).at(wrist);
  c.cc_type[1] = ContinuousCollisionType::CCType_Time1;
  c.cc_time[1] = 1;
  // Roll is about local X. A witness 1 m along Y moves along Z at 1 m/rad.
  c.normal = c.cc_transform[1].linear().col(2);
  c.nearest_points[1] = c.cc_transform[1] * Eigen::Vector3d::UnitY();
  c.nearest_points_local[1] = c.transform[1].inverse() * c.nearest_points[1];
  GradientResults g;
  getGradient(g, q0, q1, c, 0, 0, *group, 1);
  ASSERT_TRUE(g.cc_gradients[1].has_gradient);
  EXPECT_EQ(g.gradients[1].scale, 0);
  EXPECT_DOUBLE_EQ(g.cc_gradients[1].scale * g.cc_gradients[1].gradient[roll], 1.0);
}

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);

  return RUN_ALL_TESTS();
}

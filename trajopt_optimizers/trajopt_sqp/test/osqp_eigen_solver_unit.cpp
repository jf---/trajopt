/**
 * @file osqp_eigen_solver_unit.cpp
 * @brief Tests the status handling of OSQPEigenSolver
 *
 * @author Roelof Oomen
 * @date September 24, 2026
 *
 * @copyright Copyright (c) 2026, Roelof Oomen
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
#include <gtest/gtest.h>
#include <limits>
#include <vector>
#include <OsqpEigen/OsqpEigen.h>
TRAJOPT_IGNORE_WARNINGS_POP

#include <trajopt_ifopt/core/eigen_types.h>
#include <trajopt_sqp/osqp_eigen_solver.h>

#include "qp_solver_size_tests.h"

using trajopt_sqp::OSQPEigenSolver;
using trajopt_sqp::QPSolverStatus;

TEST(OSQPEigenSolverUnit, SuccessfulSolveClearsFailure)  // NOLINT
{
  // Minimize x'x subject to x0 + x1 >= 3 and x0 + x1 <= 1: infeasible until the lower bound is dropped
  constexpr double inf = std::numeric_limits<double>::infinity();
  const std::vector<Eigen::Triplet<double>> triplets{ { 0, 0, 1.0 }, { 0, 1, 1.0 }, { 1, 0, 1.0 }, { 1, 1, 1.0 } };
  trajopt_ifopt::Jacobian A(2, 2);
  A.setFromTriplets(triplets.begin(), triplets.end());
  trajopt_ifopt::Jacobian hessian(2, 2);
  hessian.setIdentity();

  OSQPEigenSolver solver;
  solver.init(2, 2);
  solver.updateHessianMatrix(hessian);
  solver.updateGradient(Eigen::Vector2d::Zero());
  solver.updateLinearConstraintsMatrix(A);
  solver.updateBounds(Eigen::Vector2d(3.0, -inf), Eigen::Vector2d(inf, 1.0));
  EXPECT_FALSE(solver.solve());
  EXPECT_EQ(solver.getSolverStatus(), QPSolverStatus::kFailed);

  solver.updateBounds(Eigen::Vector2d(-inf, -inf), Eigen::Vector2d(inf, 1.0));
  ASSERT_TRUE(solver.solve());
  EXPECT_EQ(solver.getSolverStatus(), QPSolverStatus::kInitialized);
}

TEST(OSQPEigenSolverUnit, RejectsInaccurateBoundViolation)  // NOLINT
{
  const auto identity = trajopt_sqp::test::makeIdentityLike(1, 1);
  OSQPEigenSolver solver;
  solver.solver_->settings()->setMaxIteration(1);
  const double tolerance = solver.solver_->settings()->getSettings()->eps_abs;
  ASSERT_TRUE(solver.init(1, 1));
  ASSERT_TRUE(solver.updateHessianMatrix(identity));
  ASSERT_TRUE(solver.updateGradient(Eigen::VectorXd::Zero(1)));
  ASSERT_TRUE(solver.updateLinearConstraintsMatrix(identity));
  // The initial iterate satisfies only the relaxed stopping criterion.
  ASSERT_TRUE(solver.updateBounds(Eigen::VectorXd::Constant(1, 2 * tolerance), Eigen::VectorXd::Ones(1)));
  EXPECT_FALSE(solver.solve());
  EXPECT_EQ(solver.getSolverStatus(), QPSolverStatus::kFailed);
  ASSERT_TRUE(solver.updateLowerBound(Eigen::VectorXd::Zero(1)));
  EXPECT_TRUE(solver.solve());
}

TEST(OSQPEigenSolverUnit, RejectedUpdatesKeepTheProblem)  // NOLINT
{
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  const auto identity = trajopt_sqp::test::makeIdentityLike(2, 2);
  OSQPEigenSolver solver;
  const double tol = solver.solver_->settings()->getSettings()->eps_abs;
  ASSERT_TRUE(solver.init(2, 2));
  ASSERT_TRUE(solver.updateHessianMatrix(identity));
  ASSERT_TRUE(solver.updateGradient(Eigen::Vector2d(-4.0, 4.0)));
  ASSERT_TRUE(solver.updateLinearConstraintsMatrix(identity));
  ASSERT_TRUE(solver.updateBounds(Eigen::Vector2d(-inf, -1.0), Eigen::Vector2d(1.0, inf)));

  // Before setup, OSQP points into the wrapper's bound vectors.
  const Eigen::Vector2d bad(0.0, kNaN);
  EXPECT_FALSE(solver.updateBounds(Eigen::Vector2d::Zero(), bad));
  ASSERT_TRUE(solver.solve());
  EXPECT_TRUE(solver.getSolution().isApprox(Eigen::Vector2d(1.0, -1.0), tol));

  EXPECT_FALSE(solver.updateBounds(bad, Eigen::Vector2d::Zero()));
  EXPECT_FALSE(solver.updateUpperBound(bad));
  EXPECT_FALSE(solver.updateLowerBound(bad));
  for (double value : { kNaN, inf, -inf })
  {
    trajopt_ifopt::Jacobian invalid(2, 2);
    invalid.reserve(Eigen::Vector2i::Constant(2));
    invalid.insert(0, 0) = 1.0;
    invalid.insert(1, 1) = value;
    ASSERT_FALSE(solver.updateGradient(Eigen::Vector2d(0.0, value)));
    ASSERT_FALSE(solver.updateHessianMatrix(invalid));
    ASSERT_FALSE(solver.updateLinearConstraintsMatrix(invalid));
  }
  auto overflow = identity;
  overflow.coeffRef(1, 1) = std::numeric_limits<double>::max();
  ASSERT_FALSE(solver.updateHessianMatrix(overflow));
  ASSERT_TRUE(solver.solve());
  EXPECT_TRUE(solver.getSolution().isApprox(Eigen::Vector2d(1.0, -1.0), tol));

  ASSERT_TRUE(solver.updateLowerBound(Eigen::Vector2d(-inf, -0.5)));
  ASSERT_TRUE(solver.updateUpperBound(Eigen::Vector2d(0.5, inf)));
  ASSERT_TRUE(solver.solve());
  EXPECT_TRUE(solver.getSolution().isApprox(Eigen::Vector2d(0.5, -0.5), tol));
}

TEST(OSQPEigenSolverUnit, SmallGradientEntriesReachTheSolver)  // NOLINT
{
  // The solver takes the QP as given: a gradient entry of 5e-8 is not dropped
  OSQPEigenSolver solver;
  trajopt_ifopt::Jacobian A(1, 1);
  A.insert(0, 0) = 1.0;
  trajopt_ifopt::Jacobian hessian(1, 1);
  hessian.insert(0, 0) = 1.0;
  solver.init(1, 1);
  solver.updateHessianMatrix(hessian);
  solver.updateGradient(Eigen::VectorXd::Constant(1, 5e-8));
  solver.updateLinearConstraintsMatrix(A);
  solver.updateBounds(Eigen::VectorXd::Constant(1, -1.0), Eigen::VectorXd::Constant(1, 1.0));
  EXPECT_DOUBLE_EQ(solver.solver_->data()->getData()->q[0], 5e-8);
}

namespace trajopt_sqp::test
{
INSTANTIATE_TYPED_TEST_SUITE_P(OSQPEigenSolverUnit, QPSolverSizeTest, OSQPEigenSolver);  // NOLINT
}  // namespace trajopt_sqp::test

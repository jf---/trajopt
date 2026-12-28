#pragma once

#include <trajopt_ifopt/core/eigen_types.h>
#include <trajopt_sqp/qp_problem.h>
#include <trajopt_sqp/qp_solver.h>
#include <cmath>

namespace trajopt_sqp::detail
{
// clear() and setup() can both report zero QP dimensions while the
// unconvexified problem still owns physical variables.
inline bool matchesWarmStart(const QPSolver& solver, const QPProblem& problem)
{
  return solver.getSolverStatus() != QPSolverStatus::kUninitialized && solver.getNumVars() > 0 &&
         problem.getNumNLPVars() >= 0 && problem.getNumNLPVars() <= solver.getNumVars() &&
         problem.getNumQPVars() == solver.getNumVars() && problem.getNumQPConstraints() == solver.getNumConstraints();
}

// InnerIterator also visits the stored entries of uncompressed matrices.
inline bool hasFiniteCoefficients(const trajopt_ifopt::Jacobian& matrix, double scale = 1.0)
{
  for (Eigen::Index row = 0; row < matrix.outerSize(); ++row)
    for (trajopt_ifopt::Jacobian::InnerIterator it(matrix, row); it; ++it)
      if (!std::isfinite(scale * it.value()))
        return false;
  return true;
}
}  // namespace trajopt_sqp::detail

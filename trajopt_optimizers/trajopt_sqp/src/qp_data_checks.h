#pragma once

#include <trajopt_ifopt/core/eigen_types.h>
#include <cmath>

namespace trajopt_sqp::detail
{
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

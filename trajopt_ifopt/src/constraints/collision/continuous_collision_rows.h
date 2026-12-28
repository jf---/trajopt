#pragma once

#include <trajopt_common/collision_types.h>
#include <algorithm>
#include <cstddef>
#include <vector>

namespace trajopt_ifopt::detail
{
// Analytic and numerical rows represent the same maximum. If the only
// witnesses belong to a fixed endpoint, the slot stays outside the buffer.
inline double collisionError(const trajopt_common::GradientResultsSet& group, bool fixed0, bool fixed1, double buffer)
{
  const auto* maximum = group.getMaxErrorResult(fixed0, fixed1);
  return maximum != nullptr ? maximum->error : -buffer;
}

inline Eigen::VectorXd collisionValues(const std::vector<trajopt_common::GradientResultsSet>& groups,
                                       std::size_t capacity,
                                       bool fixed0,
                                       bool fixed1,
                                       double buffer)
{
  Eigen::VectorXd values = Eigen::VectorXd::Constant(static_cast<Eigen::Index>(capacity), -buffer);
  for (std::size_t i = 0; i < std::min(capacity, groups.size()); ++i)
    values[static_cast<Eigen::Index>(i)] = collisionError(groups[i], fixed0, fixed1, buffer);
  return values;
}
}  // namespace trajopt_ifopt::detail

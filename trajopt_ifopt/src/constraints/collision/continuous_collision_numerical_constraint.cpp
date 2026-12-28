/**
 * @file continuous_collision_numerical_constraint.cpp
 * @brief The continuous collision numerical constraint
 *
 * @author Levi Armstrong
 * @author Matthew Powelson
 * @date May 18, 2020
 *
 * @copyright Copyright (c) 2020, Southwest Research Institute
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
#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tesseract/kinematics/joint_group.h>
#include <trajopt_common/collision_types.h>
#include <trajopt_common/collision_utils.h>
TRAJOPT_IGNORE_WARNINGS_POP

#include <trajopt_ifopt/constraints/collision/continuous_collision_numerical_constraint.h>
#include <trajopt_ifopt/constraints/collision/continuous_collision_evaluators.h>
#include <trajopt_ifopt/variable_sets/nodes_variables.h>
#include <trajopt_ifopt/variable_sets/node.h>
#include <trajopt_ifopt/variable_sets/var.h>

#include "continuous_collision_rows.h"

namespace trajopt_ifopt
{
ContinuousCollisionNumericalConstraint::ContinuousCollisionNumericalConstraint(
    std::shared_ptr<ContinuousCollisionEvaluator> collision_evaluator,
    std::array<std::shared_ptr<const Var>, 2> position_vars,
    bool vars0_fixed,
    bool vars1_fixed,
    int max_num_cnt,
    bool fixed_sparsity,
    std::string name)
  : ConstraintSet(std::move(name), max_num_cnt)
  , position_vars_(std::move(position_vars))
  , vars0_fixed_(vars0_fixed)
  , vars1_fixed_(vars1_fixed)
  , collision_evaluator_(std::move(collision_evaluator))
{
  if (!collision_evaluator_)
    throw std::invalid_argument("Continuous collision requires an evaluator");
  if (!position_vars_[0] || !position_vars_[1])
    throw std::invalid_argument("Continuous collision requires both endpoint variables");

  // Set n_dof_ for convenience
  n_dof_ = position_vars_[0]->size();
  if (!(n_dof_ > 0))
    throw std::runtime_error("position_vars[0] is empty!");

  if (position_vars_[0]->size() != position_vars_[1]->size())
    throw std::runtime_error("position_vars are not the same size!");

  if (vars0_fixed_ && vars1_fixed_)
    throw std::runtime_error("position_vars are both fixed!");

  if (max_num_cnt < 1)
    throw std::runtime_error("max_num_cnt must be greater than zero!");

  coeffs_ = Eigen::VectorXd::Constant(rows_, 1);
  bounds_ = std::vector<Bounds>(static_cast<std::size_t>(max_num_cnt), BoundSmallerZero);

  if (fixed_sparsity)
  {
    // Setting to zeros because snopt sparsity cannot change
    triplet_list_.reserve(static_cast<std::size_t>(bounds_.size()) *
                          static_cast<std::size_t>(position_vars_[0]->size()));

    for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(bounds_.size()); i++)  // NOLINT
      for (Eigen::Index j = 0; j < n_dof_; j++)
      {
        triplet_list_.emplace_back(i, position_vars_[0]->getIndex() + j, 0);
        triplet_list_.emplace_back(i, position_vars_[1]->getIndex() + j, 0);
      }
  }
}

int ContinuousCollisionNumericalConstraint::update()
{
  std::size_t variable_hash = position_vars_[0]->getParent()->getParent()->getHash();
  auto cache_data = collision_data_cache_.getOrAcquire(variable_hash);

  collision_data_ = cache_data.first;
  if (!cache_data.second)
  {
    collision_data_->contact_results_map.clear();
    collision_data_->gradient_results_sets.clear();
    collision_evaluator_->calcCollisionData(*collision_data_,
                                            position_vars_[0]->value(),
                                            position_vars_[1]->value(),
                                            vars0_fixed_,
                                            vars1_fixed_,
                                            bounds_.size());
    collision_data_cache_.put(variable_hash, collision_data_);
  }

  const auto cnt = std::min<std::size_t>(bounds_.size(), collision_data_->gradient_results_sets.size());
  for (std::size_t i = 0; i < cnt; ++i)
    coeffs_(static_cast<Eigen::Index>(i)) = collision_data_->gradient_results_sets[i].coeff;

  non_zeros_ = 2 * static_cast<Eigen::Index>(rows_) * n_dof_;
  return rows_;
}

Eigen::VectorXd ContinuousCollisionNumericalConstraint::getValues() const
{
  if (collision_data_ == nullptr)
    throw std::runtime_error(getName() + ": collision data not computed, call update() first");
  return detail::collisionValues(collision_data_->gradient_results_sets,
                                 bounds_.size(),
                                 vars0_fixed_,
                                 vars1_fixed_,
                                 collision_evaluator_->getCollisionMarginBuffer());
}

// Set the limits on the constraint values
std::vector<Bounds> ContinuousCollisionNumericalConstraint::getBounds() const { return bounds_; }

Jacobian ContinuousCollisionNumericalConstraint::getJacobian() const
{
  if (collision_data_ == nullptr)
    throw std::runtime_error(getName() + ": collision data not computed, call update() first");

  Jacobian jac(rows_, variables_->getRows());
  jac.reserve(non_zeros_);

  // Setting to zeros because snopt sparsity cannot change
  if (!triplet_list_.empty())                                         // NOLINT
    jac.setFromTriplets(triplet_list_.begin(), triplet_list_.end());  // NOLINT

  if (collision_data_->gradient_results_sets.empty())
    return jac;

  using Type = tesseract::collision::ContinuousCollisionType;
  const auto& manip = collision_evaluator_->getJointGroup();
  const auto& q0 = position_vars_[0]->value();
  const auto& q1 = position_vars_[1]->value();
  const auto col0 = position_vars_[0]->getIndex();
  const auto col1 = position_vars_[1]->getIndex();
  const long casts = collision_evaluator_->getCastCount(q0, q1);
  tesseract::common::LinkIdTransformMap poses;
  const auto& groups = collision_data_->gradient_results_sets;
  for (std::size_t i = 0; i < std::min(bounds_.size(), groups.size()); ++i)
  {
    const auto row = static_cast<Eigen::Index>(i);
    const auto& group = groups[i];
    const auto* best = group.getMaxErrorResult(vars0_fixed_, vars1_fixed_);
    if (best == nullptr)
      continue;

    // All columns differentiate the same contact on the same subdivision.
    const auto& c = collision_data_->contact_results_map.at(group.key).at(best->contact_index);
    if (trajopt_common::getShapePairKey(c) != group.shape_key)
      throw std::logic_error("Continuous collision witness does not match the selected shape pair");
    for (std::size_t k = 0; k < 2; ++k)
    {
      const auto type = c.cc_type[k];
      const bool use0 = !vars0_fixed_ && best->gradients[k].has_gradient && type != Type::CCType_Time1;
      const bool use1 = !vars1_fixed_ && best->cc_gradients[k].has_gradient && type != Type::CCType_Time0;
      if (!use0 && !use1)
        continue;

      // Differentiate the carried point once per interval end. A shared column
      // moves both endpoints, so its interpolation weights add before differencing.
      auto add = [&](double s, double w0, double w1, bool on_link, Eigen::Vector3d local) {
        if (!use0)
          w0 = 0;
        if (!use1)
          w1 = 0;
        if (col0 == col1)
        {
          w0 += w1;
          w1 = 0;
        }
        if (w0 == 0 && w1 == 0)
          return;

        Eigen::VectorXd q = trajopt_common::intervalState(c, k, q0, q1, s);
        auto pose = [&]() -> const Eigen::Isometry3d& {
          manip.calcFwdKin(poses, q);
          return poses.at(c.link_ids[k]);
        };
        if (on_link)
          local = pose().inverse() * c.nearest_points[k];

        // Balance central-difference truncation O(h²) and subtraction error O(eps/h).
        // Scale each coordinate in its own joint units (rad or m).
        const double relative_step = std::cbrt(std::numeric_limits<double>::epsilon());
        for (Eigen::Index j = 0; j < n_dof_; ++j)
        {
          const double x = q[j];
          const double h = relative_step * std::max(1.0, std::abs(x));
          q[j] = x + h;
          const Eigen::Vector3d plus = pose() * local;
          q[j] = x - h;
          const Eigen::Vector3d minus = pose() * local;
          q[j] = x;
          const double slope = (k == 0 ? 1 : -1) * c.normal.dot(plus - minus) / ((x + h) - (x - h));
          if (w0 != 0)
            jac.coeffRef(row, col0 + j) += w0 * slope;
          if (w1 != 0)
            jac.coeffRef(row, col1 + j) += w1 * slope;
        }
      };

      const double t = c.cc_time[k];
      if (t < 0)
      {
        // Untimed links use the start pose for both blocks, as in getGradient.
        add(0, 1, 1, false, c.nearest_points_local[k]);
        continue;
      }
      const auto interval = trajopt_common::contactInterval(c, k, casts);
      const auto w = trajopt_common::intervalWeights(t, interval);
      const auto& supports = c.cc_supports[k];
      const auto& local = c.nearest_points_local[k];
      add(interval.start, w.start_a, w.end_a, w.start_at_contact, supports ? supports->start_local : local);
      add(interval.end, w.start_b, w.end_b, w.end_at_contact, supports ? supports->end_local : local);
    }
  }
  return jac;
}

Eigen::VectorXd ContinuousCollisionNumericalConstraint::getCoefficients() const { return coeffs_; }

void ContinuousCollisionNumericalConstraint::setBounds(const std::vector<Bounds>& bounds)
{
  assert(bounds.size() == 1);
  bounds_ = bounds;
}

std::shared_ptr<ContinuousCollisionEvaluator> ContinuousCollisionNumericalConstraint::getCollisionEvaluator() const
{
  return collision_evaluator_;
}

}  // namespace trajopt_ifopt

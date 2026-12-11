#pragma once

#include "task_priority_kinematic_control/core/common.hpp"

#include <Eigen/Core>

#include <vector>
#include <limits>
#include <string>

namespace task_priority_kinematic_control
{

class HierarchySolver
{
public:
  void configure(size_t dofs);
  void set_method(SolverMethod method);
  void set_damping(double damping);
  void set_weights(const Eigen::VectorXd & weights);
  void set_velocity_limits(const Eigen::VectorXd & limits);

  struct Diagnostic
  {
    bool valid = true;
    std::string message;
    size_t failing_task = std::numeric_limits<size_t>::max();
    // Per priority: projected, weighted Jacobian, with structural zero rows removed.
    std::vector<double> minimum_singular_values;
    std::vector<bool> rank_deficient;
  };
  // Capture the exact strict projector of the existing traversal before this task.
  // An empty scales vector requests the physical projector directly. Otherwise
  // columns of basis are orthonormal after division by scales.
  struct Prefix
  {
    size_t before_task = 0;
    size_t locked_leading_dofs = 0;
    Eigen::VectorXd scales, particular;
    Eigen::MatrixXd basis, projector;
    size_t rank = 0;
  };
  WholeBodyCommand solve(const std::vector<TaskComputation> & tasks,
    Diagnostic * diagnostic = nullptr, double singular_value_tolerance = 1e-6,
    Prefix * prefix = nullptr) const;
  SolverMethod method() const {return method_;}
  const Eigen::VectorXd & velocity_limits() const {return velocity_limits_;}
  std::string configuration_key() const;
  double last_condition_estimate() const;

private:
  Eigen::MatrixXd weighted_inverse(const Eigen::MatrixXd & jacobian) const;
  Eigen::MatrixXd strict_pseudo_inverse(const Eigen::MatrixXd & matrix, double reference_norm) const;
  Eigen::VectorXd apply_velocity_limits(const Eigen::VectorXd & command) const;

  size_t dofs_ = 0;
  SolverMethod method_ = SolverMethod::kDls;
  double damping_ = 0.05;
  Eigen::VectorXd weights_;
  Eigen::VectorXd velocity_limits_;
  mutable double last_condition_estimate_ = 0.0;
};

}  // namespace task_priority_kinematic_control

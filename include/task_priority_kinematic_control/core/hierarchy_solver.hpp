#pragma once

#include "task_priority_kinematic_control/core/common.hpp"

#include <Eigen/Core>

#include <array>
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
  void set_null_space_method(NullSpaceMethod method) {null_space_method_ = method;}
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
  // Same result, reusing the storage of command: no memory is requested once it is sized
  // (up to kStackSize DoFs and task rows, with the dls method).
  void solve_into(const std::vector<TaskComputation> & tasks, WholeBodyCommand & command,
    Diagnostic * diagnostic = nullptr, double singular_value_tolerance = 1e-6,
    Prefix * prefix = nullptr) const;
  SolverMethod method() const {return method_;}
  NullSpaceMethod null_space_method() const {return null_space_method_;}
  const Eigen::VectorXd & velocity_limits() const {return velocity_limits_;}
  std::string configuration_key() const;
  double last_condition_estimate() const;

  static constexpr int kStackSize = 32;

private:
  // Size is the capacity of the stack workspace, or Eigen::Dynamic for larger problems.
  template<int Size>
  void solve_sized(const std::vector<TaskComputation> & tasks, WholeBodyCommand & out,
    Diagnostic * diagnostic, double singular_value_tolerance, Prefix * prefix) const;
  void diagnose(const TaskComputation & task, const Eigen::MatrixXd & augmented, size_t index,
    double singular_value_tolerance, Diagnostic & diagnostic) const;
  void remember_metric(const Eigen::Ref<const Eigen::MatrixXd> & metric, bool singular) const;
  void evaluate_condition(const Eigen::Ref<const Eigen::MatrixXd> & metric) const;
  // Weighted inverse of the pinv and svd methods; dls solves its system directly.
  Eigen::MatrixXd weighted_inverse(const Eigen::MatrixXd & jacobian) const;

  size_t dofs_ = 0;
  SolverMethod method_ = SolverMethod::kDls;
  NullSpaceMethod null_space_method_ = NullSpaceMethod::kGramSchmidt;
  double damping_ = 0.05;
  Eigen::VectorXd weights_;
  Eigen::VectorXd velocity_limits_;
  // Metric of the last solved task. Its condition is only evaluated when somebody asks.
  mutable std::array<double, kStackSize * kStackSize> last_metric_{};
  mutable Eigen::Index last_metric_size_ = 0;
  mutable bool last_metric_singular_ = false;
  mutable double last_condition_estimate_ = 0.0;
};

// gram_schmidt, qr, svd or basis. Returns false and keeps method if the name is unknown.
bool parse_null_space_method(const std::string & name, NullSpaceMethod & method);
// Same, for a start-up parameter: throws std::invalid_argument if the name is unknown.
NullSpaceMethod checked_null_space_method(const std::string & name);
const char * null_space_method_name(NullSpaceMethod method);

}  // namespace task_priority_kinematic_control

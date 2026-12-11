#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <Eigen/QR>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <iomanip>

namespace task_priority_kinematic_control
{

void HierarchySolver::configure(size_t dofs)
{
  dofs_ = dofs;
  weights_ = Eigen::VectorXd::Ones(dofs_);
  velocity_limits_ = Eigen::VectorXd::Constant(dofs_, 1.0);
}

void HierarchySolver::set_method(SolverMethod method) { method_ = method; }
void HierarchySolver::set_damping(double damping) { damping_ = std::max(1e-6, damping); }
void HierarchySolver::set_weights(const Eigen::VectorXd & weights) { weights_ = weights; }
void HierarchySolver::set_velocity_limits(const Eigen::VectorXd & limits) { velocity_limits_ = limits; }
double HierarchySolver::last_condition_estimate() const { return last_condition_estimate_; }

std::string HierarchySolver::configuration_key() const
{
  std::ostringstream out;
  out << std::setprecision(17) << dofs_ << ':' << static_cast<int>(method_) << ':' << damping_
      << ':' << weights_.transpose() << ':' << velocity_limits_.transpose();
  return out.str();
}

WholeBodyCommand HierarchySolver::solve(const std::vector<TaskComputation> & tasks,
  Diagnostic * diagnostic, double singular_value_tolerance, Prefix * prefix) const
{
  WholeBodyCommand out;
  out.generalized_velocity = Eigen::VectorXd::Zero(dofs_);
  Eigen::MatrixXd projector = Eigen::MatrixXd::Identity(dofs_, dofs_);

  if (prefix && prefix->locked_leading_dofs) {
    if (prefix->locked_leading_dofs > dofs_) {throw std::invalid_argument("Invalid locked DOFs");}
    projector.diagonal().head(prefix->locked_leading_dofs).setZero();
  }

  Eigen::MatrixXd projector_update(dofs_, dofs_);
  if (diagnostic) {
    *diagnostic = Diagnostic{};
    diagnostic->minimum_singular_values.assign(tasks.size(), std::numeric_limits<double>::infinity());
    diagnostic->rank_deficient.assign(tasks.size(), false);
  }
  const auto capture_prefix = [&] {
      prefix->particular = out.generalized_velocity;
      if (!prefix->scales.size()) {prefix->projector = projector; return;}
      if (prefix->scales.size() != projector.rows() || !prefix->scales.allFinite() ||
        (prefix->scales.array() <= 0).any()) {throw std::invalid_argument("Invalid tangent coordinate scales");}
      Eigen::JacobiSVD<Eigen::MatrixXd> svd(projector, Eigen::ComputeFullU);
      const Eigen::Index free = (svd.singularValues().array() > 0.5).count();
      prefix->rank = dofs_ - prefix->locked_leading_dofs - free;
      const Eigen::MatrixXd scaled = prefix->scales.cwiseInverse().asDiagonal() * svd.matrixU().leftCols(free);
      prefix->basis.resize(projector.rows(), free);
      if (free) {
        prefix->basis = scaled.householderQr().householderQ() * Eigen::MatrixXd::Identity(projector.rows(), free);
      }
    };
  size_t task_index = 0;
  for (const auto & task : tasks) {
    const size_t index = task_index++;
    if (prefix && index == prefix->before_task) {capture_prefix();}
    if (!task.active || task.jacobian.cols() != static_cast<Eigen::Index>(dofs_) ||
        task.desired_velocity.size() != task.jacobian.rows() || !task.jacobian.allFinite() ||
        !task.desired_velocity.allFinite())
    {
      if (diagnostic && task.active) {
        diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Invalid active task computation";
      }
      continue;
    }
    const Eigen::MatrixXd augmented = task.jacobian * projector;
    if (augmented.rows() == 0 || augmented.cols() == 0 || !augmented.allFinite()) {
      if (diagnostic && !augmented.allFinite()) {
        diagnostic->valid = false; diagnostic->failing_task = index;
        diagnostic->message = "Nonfinite projected Jacobian";
      }
      continue;
    }
    if (diagnostic) {
      std::vector<Eigen::Index> rows;
      for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
        if (!task.structural_zero_rows || task.jacobian.row(row).norm() > singular_value_tolerance) {
          rows.push_back(row);
        }
      }
      if (!rows.empty()) {
        Eigen::MatrixXd required(rows.size(), augmented.cols());
        for (size_t row = 0; row < rows.size(); ++row) {required.row(row) = augmented.row(rows[row]);}
        if (weights_.size() == required.cols()) {
          required = required * weights_.cwiseMax(1e-6).cwiseSqrt().cwiseInverse().asDiagonal();
        }
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(required);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) {
          diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Projected Jacobian SVD failed";
        } else {
          const double minimum = svd.singularValues().minCoeff();
          diagnostic->minimum_singular_values[index] = minimum;
          diagnostic->rank_deficient[index] = minimum < singular_value_tolerance ||
            required.rows() > required.cols();
        }
      }
    }
    const Eigen::MatrixXd inverse = weighted_inverse(augmented);
    if (inverse.rows() != static_cast<Eigen::Index>(dofs_) || inverse.cols() != augmented.rows() ||
        !inverse.allFinite())
    {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Task inverse failed";}
      continue;
    }
    const Eigen::VectorXd residual = task.desired_velocity - task.jacobian * out.generalized_velocity;
    const Eigen::VectorXd delta = projector * (inverse * residual);
    if (!delta.allFinite()) {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Nonfinite solver increment";}
      continue;
    }
    out.generalized_velocity += delta;
    if (!out.generalized_velocity.allFinite()) {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Nonfinite solution";}
      out.generalized_velocity.setZero();
      projector.setIdentity();
      continue;
    }
    const Eigen::MatrixXd strict_inverse = strict_pseudo_inverse(augmented, task.jacobian.norm());
    if (strict_inverse.rows() != static_cast<Eigen::Index>(dofs_) ||
        strict_inverse.cols() != augmented.rows() || !strict_inverse.allFinite())
    {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Nullspace inverse failed";}
      continue;
    }
    projector_update.noalias() = (projector * strict_inverse) * augmented;
    projector -= projector_update;
    if (!projector.allFinite()) {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = "Nonfinite nullspace";}
      projector.setIdentity();
    }
  }

  if (prefix && prefix->before_task == tasks.size()) {capture_prefix();}
  out.generalized_velocity = apply_velocity_limits(out.generalized_velocity);
  return out;
}

Eigen::MatrixXd HierarchySolver::weighted_inverse(const Eigen::MatrixXd & jacobian) const
{
  if (jacobian.rows() == 0 || jacobian.cols() == 0 || !jacobian.allFinite()) {
    last_condition_estimate_ = 0.0;
    return Eigen::MatrixXd::Zero(jacobian.cols(), jacobian.rows());
  }

  Eigen::VectorXd safe_weights = Eigen::VectorXd::Ones(jacobian.cols());
  if (weights_.size() == jacobian.cols()) {
    safe_weights = weights_.cwiseMax(1e-6);
  }
  const Eigen::MatrixXd inv_w = safe_weights.cwiseInverse().asDiagonal();
  const Eigen::MatrixXd metric = jacobian * inv_w * jacobian.transpose();
  if (!metric.allFinite()) {
    last_condition_estimate_ = 0.0;
    return Eigen::MatrixXd::Zero(jacobian.cols(), jacobian.rows());
  }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(metric);
  if (eigensolver.info() == Eigen::Success && eigensolver.eigenvalues().allFinite()) {
    const Eigen::VectorXd eigenvalues = eigensolver.eigenvalues().cwiseAbs();
    const double smax = eigenvalues.maxCoeff();
    const double smin = std::max(1e-9, eigenvalues.minCoeff());
    last_condition_estimate_ = std::isfinite(smax) ? smax / smin : 0.0;
  } else {
    last_condition_estimate_ = 0.0;
  }

  switch (method_) {
    case SolverMethod::kPinv:
      return inv_w * jacobian.transpose() * metric.completeOrthogonalDecomposition().pseudoInverse();
    case SolverMethod::kSvd: {
      Eigen::JacobiSVD<Eigen::MatrixXd> jacobian_svd(
        jacobian * inv_w.cwiseSqrt(), Eigen::ComputeThinU | Eigen::ComputeThinV);
      Eigen::VectorXd inv_sigma = jacobian_svd.singularValues();
      for (Eigen::Index i = 0; i < inv_sigma.size(); ++i) {
        inv_sigma(i) = inv_sigma(i) > 1e-6 ? 1.0 / inv_sigma(i) : 0.0;
      }
      return inv_w.cwiseSqrt() * jacobian_svd.matrixV() * inv_sigma.asDiagonal() *
             jacobian_svd.matrixU().transpose();
    }
    case SolverMethod::kDls:
    default: {
      const double damping_squared = damping_ * damping_;
      return inv_w * jacobian.transpose() *
             (metric + damping_squared * Eigen::MatrixXd::Identity(metric.rows(), metric.cols())).inverse();
    }
  }
}

Eigen::MatrixXd HierarchySolver::strict_pseudo_inverse(const Eigen::MatrixXd & matrix, double reference_norm) const
{
  if (matrix.rows() == 0 || matrix.cols() == 0 || !matrix.allFinite()) {
    return Eigen::MatrixXd::Zero(matrix.cols(), matrix.rows());
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd(matrix, Eigen::ComputeThinU | Eigen::ComputeThinV);
  if (svd.singularValues().size() == 0 || !svd.singularValues().allFinite()) {
    return Eigen::MatrixXd::Zero(matrix.cols(), matrix.rows());
  }

  const double tolerance =
    std::max(matrix.rows(), matrix.cols()) * std::numeric_limits<double>::epsilon() * reference_norm;
  Eigen::VectorXd inv_sigma = svd.singularValues();
  for (Eigen::Index i = 0; i < inv_sigma.size(); ++i) {
    inv_sigma(i) = inv_sigma(i) > tolerance ? 1.0 / inv_sigma(i) : 0.0;
  }

  return svd.matrixV() * inv_sigma.asDiagonal() * svd.matrixU().transpose();
}

Eigen::VectorXd HierarchySolver::apply_velocity_limits(const Eigen::VectorXd & command) const
{
  Eigen::VectorXd limited = command;
  for (Eigen::Index i = 0; i < limited.size() && i < velocity_limits_.size(); ++i) {
    const double limit = std::max(1e-9, velocity_limits_(i));
    limited(i) = std::clamp(limited(i), -limit, limit);
  }
  return limited;
}

}  // namespace task_priority_kinematic_control

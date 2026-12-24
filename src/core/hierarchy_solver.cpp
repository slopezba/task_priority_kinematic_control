#include "task_priority_kinematic_control/core/hierarchy_solver.hpp"

#include <Eigen/Cholesky>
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

namespace
{

// Replaces the columns of matrix by an orthonormal basis of their span and returns its size.
// Gram-Schmidt taking the largest remaining column first, which reveals the rank as an SVD
// does at a fraction of its cost. A second pass keeps the basis orthogonal to rounding.
template<class Matrix>
Eigen::Index orthonormalize(Matrix & matrix, double tolerance)
{
  const Eigen::Index limit = std::min(matrix.rows(), matrix.cols());
  for (Eigen::Index k = 0; k < limit; ++k) {
    Eigen::Index pivot = k;
    double largest = -1.0;
    for (Eigen::Index col = k; col < matrix.cols(); ++col) {
      const double norm = matrix.col(col).squaredNorm();
      if (norm > largest) {largest = norm; pivot = col;}
    }
    if (!(std::sqrt(largest) > tolerance)) {return k;}
    if (pivot != k) {matrix.col(k).swap(matrix.col(pivot));}
    for (Eigen::Index previous = 0; previous < k; ++previous) {
      matrix.col(k) -= matrix.col(previous).dot(matrix.col(k)) * matrix.col(previous);
    }
    const double norm = matrix.col(k).norm();
    if (!(norm > tolerance)) {return k;}
    matrix.col(k) /= norm;
    for (Eigen::Index col = k + 1; col < matrix.cols(); ++col) {
      matrix.col(col) -= matrix.col(k).dot(matrix.col(col)) * matrix.col(k);
    }
  }
  return limit;
}

// Same result as orthonormalize() with other decompositions of the same matrix.
template<class Matrix>
Eigen::Index orthonormalize_qr(Matrix & matrix, double tolerance)
{
  const Eigen::ColPivHouseholderQR<Matrix> qr(matrix);
  const Eigen::Index limit = std::min(matrix.rows(), matrix.cols());
  Eigen::Index rank = 0;
  while (rank < limit && std::abs(qr.matrixQR()(rank, rank)) > tolerance) {++rank;}
  matrix.setIdentity(matrix.rows(), rank);
  matrix.applyOnTheLeft(qr.householderQ().setLength(rank));
  return rank;
}

template<class Matrix>
Eigen::Index orthonormalize_svd(Matrix & matrix, double tolerance)
{
  const Eigen::JacobiSVD<Matrix> svd(matrix, Eigen::ComputeThinU);
  const Eigen::Index rank = (svd.singularValues().array() > tolerance).count();
  matrix = svd.matrixU().leftCols(rank);
  return rank;
}

// Removes from an orthonormal basis, one direction per row, those that a task uses. reduced is
// the transposed task Jacobian in that basis and is overwritten. A pivoted Householder QR of it,
// applied to the basis at the same time, moves the used directions to the first rows.
template<class Matrix>
void shrink_basis(Matrix & basis_t, Matrix & reduced, double tolerance)
{
  const Eigen::Index free = basis_t.rows();
  const Eigen::Index limit = std::min(free, reduced.cols());
  Eigen::Index rank = 0;
  for (; rank < limit; ++rank) {
    const Eigen::Index left = free - rank;
    Eigen::Index pivot = 0;
    const double largest =
      reduced.bottomRightCorner(left, reduced.cols() - rank).colwise().squaredNorm().maxCoeff(&pivot);
    if (!(std::sqrt(largest) > tolerance)) {break;}
    if (pivot) {reduced.col(rank).swap(reduced.col(rank + pivot));}
    auto reflector = reduced.col(rank).tail(left);
    double tau, beta;
    reflector.makeHouseholderInPlace(tau, beta);
    reflector(0) = 1.0;
    const auto reflect = [&](auto && column) {column -= tau * reflector.dot(column) * reflector;};
    for (Eigen::Index col = rank + 1; col < reduced.cols(); ++col) {reflect(reduced.col(col).tail(left));}
    for (Eigen::Index dof = 0; dof < basis_t.cols(); ++dof) {reflect(basis_t.col(dof).tail(left));}
  }
  if (rank) {basis_t = basis_t.bottomRows(free - rank).eval();}
}

}  // namespace

bool parse_null_space_method(const std::string & name, NullSpaceMethod & method)
{
  for (const auto known : {NullSpaceMethod::kGramSchmidt, NullSpaceMethod::kQr,
      NullSpaceMethod::kSvd, NullSpaceMethod::kBasis})
  {
    if (name == null_space_method_name(known)) {method = known; return true;}
  }
  return false;
}

NullSpaceMethod checked_null_space_method(const std::string & name)
{
  NullSpaceMethod method;
  if (!parse_null_space_method(name, method)) {
    throw std::invalid_argument("null_space_method must be gram_schmidt, qr, svd or basis");
  }
  return method;
}

const char * null_space_method_name(NullSpaceMethod method)
{
  switch (method) {
    case NullSpaceMethod::kQr: return "qr";
    case NullSpaceMethod::kSvd: return "svd";
    case NullSpaceMethod::kBasis: return "basis";
    default: return "gram_schmidt";
  }
}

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

std::string HierarchySolver::configuration_key() const
{
  std::ostringstream out;
  out << std::setprecision(17) << dofs_ << ':' << static_cast<int>(method_) << ':' << damping_
      << ':' << weights_.transpose() << ':' << velocity_limits_.transpose()
      << ':' << null_space_method_name(null_space_method_);
  return out.str();
}

WholeBodyCommand HierarchySolver::solve(const std::vector<TaskComputation> & tasks,
  Diagnostic * diagnostic, double singular_value_tolerance, Prefix * prefix) const
{
  WholeBodyCommand out;
  solve_into(tasks, out, diagnostic, singular_value_tolerance, prefix);
  return out;
}

void HierarchySolver::solve_into(const std::vector<TaskComputation> & tasks, WholeBodyCommand & out,
  Diagnostic * diagnostic, double singular_value_tolerance, Prefix * prefix) const
{
  Eigen::Index largest = static_cast<Eigen::Index>(dofs_);
  for (const auto & task : tasks) {largest = std::max(largest, task.jacobian.rows());}
  if (largest <= kStackSize) {
    solve_sized<kStackSize>(tasks, out, diagnostic, singular_value_tolerance, prefix);
  } else {
    solve_sized<Eigen::Dynamic>(tasks, out, diagnostic, singular_value_tolerance, prefix);
  }
}

// Classic projected hierarchy: for each task, with the projector N of the previous ones,
//   J_N = J N,  dq += N J_N^# (v - J dq),  N -= N J_N^+ J_N
// Everything works on the transpose of J_N, one column per task row, so that every product
// runs over contiguous memory and the zeros of the task Jacobians cost nothing.
// N is kept transposed for the same reason. It must not be read as if it were symmetric:
// close to a singularity it is so only to about 1e-12, enough for a later task to take that
// difference for a direction it can use.
// With an orthonormal basis Z of the null space, N = Z Z^T, and projector_t holds Z^T instead:
// fewer rows after every task, and none when no freedom is left.
template<int Size>
void HierarchySolver::solve_sized(const std::vector<TaskComputation> & tasks, WholeBodyCommand & out,
  Diagnostic * diagnostic, double singular_value_tolerance, Prefix * prefix) const
{
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, Size, Size>;
  using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, Eigen::ColMajor, Size, 1>;
  const auto dofs = static_cast<Eigen::Index>(dofs_);
  auto & velocity = out.generalized_velocity;
  velocity.setZero(dofs);
  const bool basis = null_space_method_ == NullSpaceMethod::kBasis;
  Matrix projector_t = Matrix::Identity(dofs, dofs);
  const auto full_projector = [&]() -> Eigen::MatrixXd {
      if (basis) {return projector_t.transpose() * projector_t;}
      return projector_t.transpose();
    };

  if (prefix && prefix->locked_leading_dofs) {
    if (prefix->locked_leading_dofs > dofs_) {throw std::invalid_argument("Invalid locked DOFs");}
    if (basis) {
      projector_t = projector_t.bottomRows(dofs - prefix->locked_leading_dofs).eval();
    } else {
      projector_t.diagonal().head(prefix->locked_leading_dofs).setZero();
    }
  }
  if (diagnostic) {
    *diagnostic = Diagnostic{};
    diagnostic->minimum_singular_values.assign(tasks.size(), std::numeric_limits<double>::infinity());
    diagnostic->rank_deficient.assign(tasks.size(), false);
  }
  const auto fail = [diagnostic](size_t index, const char * message) {
      if (diagnostic) {diagnostic->valid = false; diagnostic->failing_task = index; diagnostic->message = message;}
    };
  const auto capture_prefix = [&] {
      prefix->particular = velocity;
      if (!prefix->scales.size()) {prefix->projector = full_projector(); return;}
      if (prefix->scales.size() != dofs || !prefix->scales.allFinite() ||
        (prefix->scales.array() <= 0).any()) {throw std::invalid_argument("Invalid tangent coordinate scales");}
      Eigen::JacobiSVD<Eigen::MatrixXd> svd(full_projector(), Eigen::ComputeFullU);
      const Eigen::Index free = (svd.singularValues().array() > 0.5).count();
      prefix->rank = dofs_ - prefix->locked_leading_dofs - free;
      const Eigen::MatrixXd scaled = prefix->scales.cwiseInverse().asDiagonal() * svd.matrixU().leftCols(free);
      prefix->basis.resize(dofs, free);
      if (free) {
        prefix->basis = scaled.householderQr().householderQ() * Eigen::MatrixXd::Identity(dofs, free);
      }
    };

  const bool damped = method_ == SolverMethod::kDls;
  Vector inverse_weights = Vector::Ones(dofs);
  if (weights_.size() == dofs) {inverse_weights = weights_.cwiseMax(1e-6).cwiseInverse();}
  Matrix projected(dofs, 0), weighted(dofs, 0), metric, image, reduced;
  Vector residual, delta(dofs);
  // True once the previous tasks use every degree of freedom.
  bool exhausted = false;

  for (size_t index = 0; index < tasks.size(); ++index) {
    const auto & task = tasks[index];
    if (prefix && index == prefix->before_task) {capture_prefix();}
    const Eigen::Index rows = task.jacobian.rows();
    if (!task.active || task.jacobian.cols() != dofs || task.desired_velocity.size() != rows ||
      !task.jacobian.allFinite() || !task.desired_velocity.allFinite())
    {
      if (task.active) {fail(index, "Invalid active task computation");}
      continue;
    }
    if (rows == 0 || dofs == 0) {continue;}
    if (diagnostic) {
      const Eigen::MatrixXd augmented = task.jacobian * full_projector();
      if (!augmented.allFinite()) {fail(index, "Nonfinite projected Jacobian"); continue;}
      diagnose(task, augmented, index, singular_value_tolerance, *diagnostic);
    } else if (exhausted && damped) {
      // The projector is zero up to rounding, so the damped increment is zero as well.
      last_metric_size_ = 0;
      last_condition_estimate_ = 0.0;
      continue;
    }

    // Rows without any entry (inactive set-based constraints) neither move nor restrict the robot.
    Eigen::Index count = 0;
    projected.resize(projector_t.rows(), rows);
    residual.resize(rows);
    for (Eigen::Index row = 0; row < rows; ++row) {
      auto column = projected.col(count);
      double moved = 0.0;
      bool empty = true;
      for (Eigen::Index dof = 0; dof < dofs; ++dof) {
        const double entry = task.jacobian(row, dof);
        if (entry == 0.0) {continue;}
        moved += entry * velocity(dof);
        if (empty) {column = entry * projector_t.col(dof);} else {column += entry * projector_t.col(dof);}
        empty = false;
      }
      if (empty && damped) {continue;}
      if (empty) {column.setZero();}
      residual(count++) = task.desired_velocity(row) - moved;
    }
    if (count == 0) {
      last_metric_size_ = 0;
      last_condition_estimate_ = 0.0;
      continue;
    }
    projected.conservativeResize(Eigen::NoChange, count);
    residual.conservativeResize(count);
    if (basis) {
      reduced = projected;
      projected = projector_t.transpose().lazyProduct(reduced);
    }

    if (damped) {
      weighted.resize(dofs, count);
      for (Eigen::Index row = 0; row < count; ++row) {
        weighted.col(row) = inverse_weights.cwiseProduct(projected.col(row));
      }
      metric.resize(count, count);
      for (Eigen::Index col = 0; col < count; ++col) {
        for (Eigen::Index row = col; row < count; ++row) {
          metric(row, col) = projected.col(row).dot(weighted.col(col));
        }
      }
      remember_metric(metric, count < rows);
      metric.diagonal().array() += damping_ * damping_;
      const Eigen::LLT<Eigen::Ref<Matrix>> factor(metric);
      if (factor.info() != Eigen::Success) {fail(index, "Task inverse failed"); continue;}
      factor.solveInPlace(residual);
      delta.setZero();
      for (Eigen::Index row = 0; row < count; ++row) {delta += residual(row) * weighted.col(row);}
    } else {
      const Eigen::MatrixXd inverse = weighted_inverse(projected.transpose());
      if (!inverse.allFinite()) {fail(index, "Task inverse failed"); continue;}
      delta = inverse * residual;
    }
    if (basis) {delta = projector_t.lazyProduct(delta).eval();}
    delta = projector_t.transpose().lazyProduct(delta).eval();
    if (!delta.allFinite()) {fail(index, "Nonfinite solver increment"); continue;}
    velocity += delta;
    if (!velocity.allFinite()) {
      fail(index, "Nonfinite solution");
      velocity.setZero();
      projector_t.setIdentity(dofs, dofs);
      exhausted = false;
      continue;
    }

    const double tolerance = static_cast<double>(std::max(rows, dofs)) *
      std::numeric_limits<double>::epsilon() * task.jacobian.norm();
    if (basis) {
      shrink_basis(projector_t, reduced, tolerance);
    } else {
      const Eigen::Index rank =
        null_space_method_ == NullSpaceMethod::kQr ? orthonormalize_qr(projected, tolerance) :
        null_space_method_ == NullSpaceMethod::kSvd ? orthonormalize_svd(projected, tolerance) :
        orthonormalize(projected, tolerance);
      image.noalias() = projector_t.transpose().lazyProduct(projected.leftCols(rank));
      for (Eigen::Index col = 0; col < rank; ++col) {
        for (Eigen::Index dof = 0; dof < dofs; ++dof) {
          projector_t.col(dof) -= image(dof, col) * projected.col(col);
        }
      }
    }
    if (!projector_t.allFinite()) {
      fail(index, "Nonfinite nullspace");
      projector_t.setIdentity(dofs, dofs);
    }
    exhausted = projector_t.rows() == 0 || projector_t.cwiseAbs().maxCoeff() < 1e-10;
  }

  if (prefix && prefix->before_task == tasks.size()) {capture_prefix();}
  for (Eigen::Index i = 0; i < velocity.size() && i < velocity_limits_.size(); ++i) {
    const double limit = std::max(1e-9, velocity_limits_(i));
    velocity(i) = std::clamp(velocity(i), -limit, limit);
  }
}

void HierarchySolver::diagnose(const TaskComputation & task, const Eigen::MatrixXd & augmented,
  size_t index, double singular_value_tolerance, Diagnostic & diagnostic) const
{
  std::vector<Eigen::Index> rows;
  for (Eigen::Index row = 0; row < task.jacobian.rows(); ++row) {
    if (!task.structural_zero_rows || task.jacobian.row(row).norm() > singular_value_tolerance) {
      rows.push_back(row);
    }
  }
  if (rows.empty()) {return;}
  Eigen::MatrixXd required(rows.size(), augmented.cols());
  for (size_t row = 0; row < rows.size(); ++row) {required.row(row) = augmented.row(rows[row]);}
  if (weights_.size() == required.cols()) {
    required = required * weights_.cwiseMax(1e-6).cwiseSqrt().cwiseInverse().asDiagonal();
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(required);
  if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) {
    diagnostic.valid = false; diagnostic.failing_task = index; diagnostic.message = "Projected Jacobian SVD failed";
    return;
  }
  const double minimum = svd.singularValues().minCoeff();
  diagnostic.minimum_singular_values[index] = minimum;
  diagnostic.rank_deficient[index] = minimum < singular_value_tolerance || required.rows() > required.cols();
}

void HierarchySolver::remember_metric(
  const Eigen::Ref<const Eigen::MatrixXd> & metric, bool singular) const
{
  last_metric_singular_ = singular;
  last_metric_size_ = metric.rows();
  if (metric.rows() <= kStackSize) {
    Eigen::Map<Eigen::MatrixXd>(last_metric_.data(), metric.rows(), metric.cols()) = metric;
  } else {
    evaluate_condition(metric);
  }
}

void HierarchySolver::evaluate_condition(const Eigen::Ref<const Eigen::MatrixXd> & metric) const
{
  last_metric_size_ = 0;
  last_condition_estimate_ = 0.0;
  if (!metric.allFinite()) {return;}
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigensolver(metric, Eigen::EigenvaluesOnly);
  if (eigensolver.info() != Eigen::Success || !eigensolver.eigenvalues().allFinite()) {return;}
  const Eigen::VectorXd eigenvalues = eigensolver.eigenvalues().cwiseAbs();
  const double smin = last_metric_singular_ ? 1e-9 : std::max(1e-9, eigenvalues.minCoeff());
  last_condition_estimate_ = eigenvalues.maxCoeff() / smin;
}

double HierarchySolver::last_condition_estimate() const
{
  if (last_metric_size_ > 0) {
    evaluate_condition(Eigen::Map<const Eigen::MatrixXd>(
        last_metric_.data(), last_metric_size_, last_metric_size_));
  }
  return last_condition_estimate_;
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

  last_metric_singular_ = false;
  evaluate_condition(metric);

  if (method_ == SolverMethod::kPinv) {
    return inv_w * jacobian.transpose() * metric.completeOrthogonalDecomposition().pseudoInverse();
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> jacobian_svd(
    jacobian * inv_w.cwiseSqrt(), Eigen::ComputeThinU | Eigen::ComputeThinV);
  Eigen::VectorXd inv_sigma = jacobian_svd.singularValues();
  for (Eigen::Index i = 0; i < inv_sigma.size(); ++i) {
    inv_sigma(i) = inv_sigma(i) > 1e-6 ? 1.0 / inv_sigma(i) : 0.0;
  }
  return inv_w.cwiseSqrt() * jacobian_svd.matrixV() * inv_sigma.asDiagonal() *
         jacobian_svd.matrixU().transpose();
}

}  // namespace task_priority_kinematic_control

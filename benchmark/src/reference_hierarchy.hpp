// The equations of the hierarchy solver in extended precision, to know what its result should be.
// The rank decision uses the same tolerance as the solver, applied to singular values that carry
// no rounding of their own. Only for studies: it is thousands of times slower.
#pragma once

#include "task_priority_kinematic_control/core/common.hpp"

#include <boost/multiprecision/cpp_bin_float.hpp>
#include <boost/multiprecision/eigen.hpp>

#include <Eigen/Cholesky>

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace reference
{

using Quad = boost::multiprecision::number<
  boost::multiprecision::backends::cpp_bin_float<113, boost::multiprecision::backends::digit_base_2>,
  boost::multiprecision::et_off>;
template<class T> using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
template<class T> using Vector = Eigen::Matrix<T, Eigen::Dynamic, 1>;

template<class T>
struct Task
{
  Matrix<T> jacobian;
  Vector<T> velocity;
};

struct Level
{
  int rank = 0;
  // Singular values of the projected Jacobian next to the decision, divided by the tolerance.
  double smallest_kept = std::numeric_limits<double>::infinity(), largest_dropped = 0.0;
};

struct Solution
{
  Eigen::VectorXd velocity;  // Without velocity limits
  std::vector<Level> levels;
  // Largest velocity, relative to the norm of its Jacobian, that a unit motion of the lower
  // priorities can cause in a task: what the directions taken as zero let through.
  double leak = 0.0;
};

// One-sided Jacobi: the columns of a become orthogonal; their norms are the singular values,
// each with high relative accuracy.
template<class T>
void orthogonalize_columns(Matrix<T> & a)
{
  using std::abs; using std::sqrt;
  const T small = std::numeric_limits<T>::epsilon() * 8;
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool rotated = false;
    for (Eigen::Index p = 0; p < a.cols(); ++p) {
      for (Eigen::Index q = p + 1; q < a.cols(); ++q) {
        const T pp = a.col(p).squaredNorm(), qq = a.col(q).squaredNorm(), pq = a.col(p).dot(a.col(q));
        if (pq == T(0) || abs(pq) <= small * sqrt(pp * qq)) {continue;}
        rotated = true;
        const T zeta = (qq - pp) / (2 * pq);
        const T t = (zeta >= 0 ? T(1) : T(-1)) / (abs(zeta) + sqrt(1 + zeta * zeta));
        const T c = 1 / sqrt(1 + t * t), s = c * t;
        const Vector<T> old = a.col(p);
        a.col(p) = c * old - s * a.col(q);
        a.col(q) = s * old + c * a.col(q);
      }
    }
    if (!rotated) {return;}
  }
}

// weights and damping as in HierarchySolver with the dls method. relative_tolerance replaces the
// factor of the norm of the Jacobian in the rank tolerance; zero keeps that of the solver.
template<class T>
Solution solve(const std::vector<Task<T>> & tasks, const Eigen::VectorXd & weights, double damping,
  double relative_tolerance = 0.0)
{
  using std::sqrt;
  const Eigen::Index dofs = weights.size();
  Matrix<T> projector = Matrix<T>::Identity(dofs, dofs);
  Vector<T> velocity = Vector<T>::Zero(dofs);
  const Vector<T> inverse_weights = weights.cwiseMax(1e-6).cast<T>().cwiseInverse();
  Solution out;
  for (const auto & task : tasks) {
    out.levels.emplace_back();
    Level & level = out.levels.back();
    const Eigen::Index rows = task.jacobian.rows();
    if (rows == 0) {continue;}
    const Matrix<T> projected = (task.jacobian * projector).transpose();
    const Matrix<T> weighted = inverse_weights.asDiagonal() * projected;
    Matrix<T> metric = projected.transpose() * weighted;
    metric.diagonal().array() += T(damping) * T(damping);
    const Vector<T> residual = task.velocity - task.jacobian * velocity;
    const Vector<T> weighting = metric.llt().solve(residual);
    velocity += projector * (weighted * weighting);

    const T tolerance = task.jacobian.norm() * T(relative_tolerance > 0.0 ? relative_tolerance :
      static_cast<double>(std::max(rows, dofs)) * std::numeric_limits<double>::epsilon());
    Matrix<T> directions = projected;
    orthogonalize_columns(directions);
    for (Eigen::Index i = 0; i < directions.cols(); ++i) {
      const T value = directions.col(i).norm();
      if (tolerance == T(0)) {continue;}
      const double ratio = static_cast<double>(value / tolerance);
      if (!(value > tolerance)) {
        level.largest_dropped = std::max(level.largest_dropped, ratio);
        continue;
      }
      level.smallest_kept = std::min(level.smallest_kept, ratio);
      ++level.rank;
      const Vector<T> unit = directions.col(i) / value;
      const Vector<T> image = projector * unit;
      projector -= image * unit.transpose();
    }
    const T norm = task.jacobian.norm();
    if (norm > T(0)) {
      Matrix<T> through = (task.jacobian * projector).transpose();
      orthogonalize_columns(through);
      out.leak = std::max(out.leak,
        static_cast<double>(sqrt(through.colwise().squaredNorm().maxCoeff()) / norm));
    }
  }
  out.velocity = velocity.template cast<double>();
  return out;
}

// The active tasks in the precision T, in the order of the list.
template<class T>
std::vector<Task<T>> convert(const std::vector<task_priority_kinematic_control::TaskComputation> & tasks)
{
  std::vector<Task<T>> out;
  for (const auto & task : tasks) {
    if (!task.active || !task.jacobian.rows()) {continue;}
    out.push_back({task.jacobian.cast<T>(), task.desired_velocity.cast<T>()});
  }
  return out;
}

inline Eigen::VectorXd limited(Eigen::VectorXd velocity, const Eigen::VectorXd & limits)
{
  for (Eigen::Index i = 0; i < velocity.size() && i < limits.size(); ++i) {
    velocity(i) = std::clamp(velocity(i), -limits(i), limits(i));
  }
  return velocity;
}

}  // namespace reference

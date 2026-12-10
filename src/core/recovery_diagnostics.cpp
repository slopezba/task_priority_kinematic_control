#include "task_priority_kinematic_control/core/recovery_diagnostics.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <limits>

#include "task_priority_kinematic_control/core/whole_body_model.hpp"

namespace task_priority_kinematic_control
{

Eigen::VectorXd recoveryScales(const WholeBodyModel & model, const std::vector<JointMetadata> & joints,
  double position_scale, double angle_scale)
{
  Eigen::VectorXd scales = Eigen::VectorXd::Constant(model.total_dofs(), angle_scale);
  for (size_t i = 0; i < model.base_dofs(); ++i) {
    if (model.active_base_dofs()[i] < 3) {scales(i) = position_scale;}
  }
  for (size_t i = 0; i < joints.size(); ++i) {
    if (joints[i].prismatic) {scales(model.base_dofs() + i) = position_scale;}
  }
  return scales;
}

Eigen::VectorXd recoveryTangent(const Eigen::MatrixXd & basis, const Eigen::VectorXd & value)
{
  return basis * (basis.transpose() * value);
}

RecoveryDiagnostics recoveryDiagnostics(
  const Eigen::MatrixXd & jacobian, const Eigen::VectorXd & e_h,
  const Eigen::VectorXd & e_g, const Eigen::VectorXd & nominal_derivative,
  const Eigen::MatrixXd & basis)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Eigen::VectorXd e_t = recoveryTangent(basis, e_g);
  const double e_g_norm = e_g.norm();
  const double e_t_norm = e_t.norm();
  RecoveryDiagnostics out{
    e_h.norm(), e_g_norm, e_t_norm, (e_g - e_t).norm(),
    e_h.allFinite() ? 0.0 : nan, e_t.dot(nominal_derivative),
    basis.cols(), e_g_norm > 0.0 ? std::min(1.0, e_t_norm / e_g_norm) : nan, nan};

  if (!jacobian.size()) {return out;}
  const Eigen::JacobiSVD<Eigen::MatrixXd> svd(jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
  out.sigma_min = svd.singularValues().tail(1)(0);
  // Use the strict prefix rank, capped by the numerical rank of the stacked SVD.
  const Eigen::Index rank = std::min(svd.rank(), jacobian.cols() - basis.cols());
  if (rank && e_h.allFinite()) {
    const Eigen::VectorXd correction = svd.matrixV().leftCols(rank) *
      (svd.matrixU().leftCols(rank).transpose() * e_h).cwiseQuotient(
      svd.singularValues().head(rank));
    out.operational_coupling = e_g.dot(correction);
  }
  return out;
}

}  // namespace task_priority_kinematic_control

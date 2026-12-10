#pragma once

#include <Eigen/Core>

namespace task_priority_kinematic_control
{

struct RecoveryDiagnostics
{
  double e_h_norm;
  double e_g_norm;
  double e_t_norm;
  double e_n_norm;
  double operational_coupling;
  double progress_predictor;
  Eigen::Index d_rec;
  double rho;
  double sigma_min;
};

// All configuration quantities use scaled coordinates. The basis is the existing
// strict prefix null space, with any locked coordinates removed.
RecoveryDiagnostics recoveryDiagnostics(
  const Eigen::MatrixXd & jacobian, const Eigen::VectorXd & e_h,
  const Eigen::VectorXd & e_g, const Eigen::VectorXd & nominal_derivative,
  const Eigen::MatrixXd & basis);

}  // namespace task_priority_kinematic_control

#pragma once
#include "task_priority_kinematic_control/core/stpik_check.hpp"
#include "sura_manipulation_actions/action/prepare_cartesian_posture.hpp"

namespace task_priority_kinematic_control
{
using Preparation = sura_manipulation_actions::action::PrepareCartesianPosture;
using PostureSummary = sura_manipulation_actions::msg::PosturePreparationSummary;
using TaskList = std::vector<std::shared_ptr<TaskBase>>;
struct PostureOptions
{
  double budget = 30, radius = 0.15, duration = 6, settle = 4;
  double position_tolerance = 0.01, orientation_tolerance = 0.035, joint_tolerance = 0.035;
  double equality_tolerance = 0.02;
  double nullspace_tolerance = 0.005;
  double minimum_step = 0.001;
  int correction_iterations = 4;
  unsigned screening_stride = 3, max_candidates = 5;
  unsigned samples = 24, refine_best = 3, nominal_seeds = 3;
  bool move_base = false;
};
struct PosturePlan
{
  StpikSnapshot snapshot;
  Preparation::Goal request;
  WholeBodyState target;
  std::vector<WholeBodyState> path;
  struct Seed
  {
    std::vector<WholeBodyState> path;
    StpikTrace trace;
  };
  std::optional<StpikAction::Result> validation;
  StpikTrace trace;
  std::vector<Seed> sampled_seeds;
  PostureSummary summary;
  PostureOptions options;
  StpikOptions simulation;
  bool move = false;
};
std::string posture_boundary(const TaskList &, const std::string & selected);
void describe_posture(PosturePlan &);
void set_posture_path(PosturePlan &, std::vector<WholeBodyState>);

// Frozen t=0 equality rows and live set-based limits, in controller velocity coordinates.
class StartPostureSpace
{
public:
  explicit StartPostureSpace(const PosturePlan &);
  ~StartPostureSpace();
  double update(const WholeBodyState &);
  const TaskList & tasks() const;
  const KinematicsBackend & backend() const;
  const std::vector<TaskComputation> & equalities() const;
  const Eigen::MatrixXd & projector();
  bool feasible(const WholeBodyState &);
  bool project(WholeBodyState &);
  void increment(WholeBodyState &, const Eigen::VectorXd &, double step) const;
  size_t locked_base_dofs() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
// Tasks that apply the posture. With a RobotNominalTask below `selected`: robot_nominal
// first, then its sync_tasks holds below `selected`. Otherwise the legacy holds
// (base_pose, left_arm_nominal, right_arm_nominal) below `selected`.
TaskList posture_command_tasks(const TaskList &, const std::string & selected);
TaskList prepare_tasks(const TaskList &, const WholeBodyModel &, const Preparation::Goal &);
bool posture_reached(const WholeBodyState &, const WholeBodyState &, const PostureOptions &);
bool needs_posture_transition(const PosturePlan &);
bool tip_within(const Eigen::Isometry3d &, const Preparation::Goal &, const TaskBase &, double epsilon);
struct PostureReferenceWorkspace
{
  explicit PostureReferenceWorkspace(Eigen::Index joints)
  : joints(joints), joint_rates(joints) {legacy_target.reserve(joints);}
  Eigen::VectorXd joints, joint_rates;
  std::vector<double> legacy_target;
  std::string error;
};
void posture_path_reference(const TaskList &, const PosturePlan &, double time, PostureReferenceWorkspace &);
double transition_movement_cost(const PosturePlan &, const WholeBodyState * origin = nullptr);
StpikCheck::ValidateTasks validate_posture_hierarchy(
  const TaskList &, const std::string & selected, double numerical_tolerance,
  double equality_tolerance = PostureOptions{}.equality_tolerance);
PosturePlan optimize_posture(
  StpikSnapshot snapshot, const Preparation::Goal &,
  const StpikOptions &, const PostureOptions &, const StpikCheck::Canceled &,
  const std::function<void(unsigned)> & feedback, const StpikAction::Result * baseline = nullptr, StpikTrace baseline_trace = {});
// Cartesian tracking request equivalent to a posture preparation goal.
StpikAction::Goal posture_tracking_goal(const Preparation::Goal &);
// Build the check for a candidate using the measured start in plan.snapshot.
StpikAction::Goal facing_posture_check_goal(const PosturePlan &);
// Replay the transition and the exact continuation as one candidate and return the tracking diagnostic.
StpikAction::Result recheck_posture(const PosturePlan &, const StpikCheck::Canceled &,
  const WholeBodyState * cost_origin = nullptr, const StpikAction::Goal * continuation = nullptr,
  const StpikCheck::Observer & observe_continuation = {});
}

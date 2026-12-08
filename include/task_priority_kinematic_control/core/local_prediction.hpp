#pragma once
#include "task_priority_kinematic_control/core/stpik_check.hpp"

namespace task_priority_kinematic_control
{
using PredictionVisualization = std::function<StpikAction::Result(const StpikCheck::Canceled &)>;

bool project_streamed_state(WholeBodyState &, const sura_manipulation_actions::msg::LocalPrediction &,
  int64_t from_ns, double to, const std::vector<std::string> & names, std::string & error);

StpikAction::Result predict_local_segment(
  const StpikSnapshot &, const StpikAction::Goal &,
  const StpikOptions &, const StpikCheck::Canceled & canceled = {},
  PredictionVisualization * visualization = nullptr);
}

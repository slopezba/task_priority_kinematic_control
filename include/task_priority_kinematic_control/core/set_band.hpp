#pragma once

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include <rclcpp/parameter.hpp>

namespace task_priority_kinematic_control
{

// Hysteresis latch of a set-based (inequality) row on a scalar deviation v.
//
// Two-sided: it activates when |v| >= activate_at, remembers the side it entered from and
// drives v back to side * hold_at; it releases once side * v <= hold_at + eps.
// Upper only: the same with the side fixed to +1 (v <= hold_at is free).
// The row error (reference - measured, as every task) is side * hold_at - v.
class SetBand
{
public:
  enum class Sides {Two, Upper};

  SetBand() = default;
  SetBand(Sides sides, double activate_at, double hold_at, double limit = 0.0, double eps = 1e-6)
  : sides_(sides), activate_at_(activate_at), hold_at_(hold_at), limit_(limit), eps_(eps)
  {
    validate("set band");
  }

  // Reads <prefix>activate_at, <prefix>hold_at, <prefix>limit (optional, 0 = none) and eps.
  static SetBand from_parameters(
    const std::map<std::string, rclcpp::Parameter> & parameters, Sides sides,
    double default_activate, double default_hold, const std::string & context)
  {
    const auto read = [&parameters](const std::string & name, double fallback) {
        const auto it = parameters.find(name);
        if (it == parameters.end() ||
          it->second.get_type() == rclcpp::ParameterType::PARAMETER_NOT_SET)
        {
          return fallback;
        }
        if (it->second.get_type() == rclcpp::ParameterType::PARAMETER_INTEGER) {
          return static_cast<double>(it->second.as_int());
        }
        return it->second.as_double();
      };
    SetBand out;
    out.sides_ = sides;
    out.activate_at_ = read("activate_at", default_activate);
    out.hold_at_ = read("hold_at", default_hold);
    out.limit_ = read("limit", 0.0);
    out.eps_ = read("eps", 1e-6);
    // The hosts declare every parameter; zero selects the defaults.
    if (out.activate_at_ == 0.0 && out.hold_at_ == 0.0) {
      out.activate_at_ = default_activate;
      out.hold_at_ = default_hold;
    }
    if (out.eps_ <= 0.0) {out.eps_ = 1e-6;}
    out.validate(context);
    return out;
  }

  // Updates the latch with the deviation v; returns whether the row is active.
  bool update(double v)
  {
    if (!std::isfinite(v)) {
      clear();
      return false;
    }
    if (!active_) {
      if (sides_ == Sides::Upper) {
        if (v >= activate_at_) {active_ = true; side_ = 1.0;}
      } else if (std::abs(v) >= activate_at_) {
        active_ = true;
        side_ = v >= 0.0 ? 1.0 : -1.0;
      }
    } else if (side_ * v <= hold_at_ + eps_) {
      clear();
    }
    return active_;
  }

  // Error of an active row: side * hold_at - v.
  double error(double v) const {return side_ * hold_at_ - v;}

  void clear() {active_ = false; side_ = 0.0;}
  bool active() const {return active_;}
  double side() const {return side_;}
  Sides sides() const {return sides_;}
  double activate_at() const {return activate_at_;}
  double hold_at() const {return hold_at_;}
  // Hard limit (0 = none); only reported, never commanded.
  double limit() const {return limit_;}
  double eps() const {return eps_;}
  // True when the deviation is beyond the hard limit.
  bool beyond_limit(double v) const
  {
    if (!(limit_ > 0.0)) {return false;}
    return sides_ == Sides::Upper ? v > limit_ : std::abs(v) > limit_;
  }

private:
  void validate(const std::string & context) const
  {
    const bool finite = std::isfinite(activate_at_) && std::isfinite(hold_at_) &&
      std::isfinite(limit_) && std::isfinite(eps_);
    const bool two_sided_ok = sides_ == Sides::Upper || hold_at_ >= 0.0;
    if (!finite || !two_sided_ok || !(hold_at_ + eps_ < activate_at_) ||
      (limit_ > 0.0 && limit_ < activate_at_))
    {
      throw std::invalid_argument(
              context + ": set band needs finite values with hold_at + eps < activate_at"
              " <= limit (limit 0 = none) and hold_at >= 0 when two-sided");
    }
  }

  Sides sides_ = Sides::Two;
  double activate_at_ = 1.0;
  double hold_at_ = 0.5;
  double limit_ = 0.0;
  double eps_ = 1e-6;
  bool active_ = false;
  double side_ = 0.0;
};

}  // namespace task_priority_kinematic_control

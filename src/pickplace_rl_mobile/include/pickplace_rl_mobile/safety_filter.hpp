// C++ port of safety_filter.py: end-effector speed cap while the base moves, plus keep-out boxes.
// Header-only (Eigen) so a real-time node can call it without Python.
#pragma once

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <vector>

namespace pickplace_rl_mobile {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Jac = Eigen::Matrix<double, 3, 6>;

// UR3 DH chain (a, d, alpha), same constants as safety_guard.py and safety_filter.py.
inline Vec3 eeFk(const Vec6 & q)
{
  static const double dh[6][3] = {
    {0.0, 0.1519, M_PI / 2}, {-0.24365, 0.0, 0.0}, {-0.21325, 0.0, 0.0},
    {0.0, 0.11235, M_PI / 2}, {0.0, 0.08535, -M_PI / 2}, {0.0, 0.0819, 0.0}};
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  for (int i = 0; i < 6; ++i) {
    const double a = dh[i][0], d = dh[i][1], al = dh[i][2];
    const double ct = std::cos(q[i]), st = std::sin(q[i]), ca = std::cos(al), sa = std::sin(al);
    Eigen::Matrix4d A;
    A << ct, -st * ca, st * sa, a * ct,
      st, ct * ca, -ct * sa, a * st,
      0.0, sa, ca, d,
      0.0, 0.0, 0.0, 1.0;
    T = T * A;
  }
  // base_link_inertia is yawed 180 degrees, and the arm sits 0.10 m above the chassis
  return Vec3(-T(0, 3), -T(1, 3), T(2, 3) + 0.10);
}

inline Jac eeJacobian(const Vec6 & q, double eps = 1e-6)
{
  Jac J;
  for (int i = 0; i < 6; ++i) {
    Vec6 dq = Vec6::Zero();
    dq[i] = eps;
    J.col(i) = (eeFk(q + dq) - eeFk(q - dq)) / (2 * eps);
  }
  return J;
}

struct Box
{
  Vec3 lo, hi;

  // signed distance (negative inside) and outward unit normal at p
  double sdfAndNormal(const Vec3 & p, Vec3 & normal) const
  {
    const Vec3 c = (lo + hi) / 2, h = (hi - lo) / 2, local = p - c;
    const Vec3 q = local.cwiseAbs() - h;
    const Vec3 outside = q.cwiseMax(0.0);
    const double on = outside.norm();
    double maxq = q.maxCoeff();
    if (on > 1e-9) {
      for (int k = 0; k < 3; ++k) {
        normal[k] = (local[k] >= 0 ? 1.0 : -1.0) * outside[k] / on;
      }
    } else {  // inside: leave through the nearest face
      int k;
      q.maxCoeff(&k);
      normal = Vec3::Zero();
      normal[k] = local[k] >= 0 ? 1.0 : -1.0;
    }
    return on + std::min(maxq, 0.0);
  }
};

struct SafetyFilter
{
  double ee_speed_cap = 0.15;      // m/s, only while the base moves
  double base_moving_lin = 0.02;   // m/s
  double base_moving_ang = 0.05;   // rad/s
  double margin = 0.05;            // m
  std::vector<Box> boxes;
  int calls = 0, speed_clipped = 0, wall_clipped = 0;

  Vec6 filter(const Vec6 & q, Vec6 qd, double base_lin = 0.0, double base_ang = 0.0)
  {
    ++calls;
    const Jac J = eeJacobian(q);
    Vec3 v = J * qd;
    const bool base_moving = std::abs(base_lin) > base_moving_lin || std::abs(base_ang) > base_moving_ang;
    const double speed = v.norm();
    if (base_moving && speed > ee_speed_cap) {
      qd *= ee_speed_cap / speed;
      v = J * qd;
      ++speed_clipped;
    }
    const Vec3 p = eeFk(q);
    Vec3 v_safe = v;
    for (const auto & box : boxes) {
      Vec3 n;
      const double dist = box.sdfAndNormal(p, n);
      const double into = v_safe.dot(n);
      if (dist < margin && into < 0.0) {
        v_safe -= into * n;
        ++wall_clipped;
      }
    }
    if (!v_safe.isApprox(v, 1e-9)) {  // map the corrected Cartesian velocity back to joint space
      qd += J.completeOrthogonalDecomposition().pseudoInverse() * (v_safe - v);
    }
    return qd;
  }
};

}  // namespace pickplace_rl_mobile

// Same checks as test/test_safety_filter.py, plus an FK value compared with the Python version.
#include <cstdio>
#include <cstdlib>

#include "pickplace_rl_mobile/safety_filter.hpp"

using namespace pickplace_rl_mobile;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
static bool near(double a, double b, double tol) {return std::abs(a - b) <= tol;}

int main()
{
  Vec6 q;
  q << 0.0, -1.2, 1.5, -1.8, -1.57, 0.0;
  const Jac J = eeJacobian(q);

  {  // jacobian matches a finite motion
    Vec6 qd;
    qd << 0.1, -0.05, 0.08, 0.02, 0.0, 0.03;
    const double dt = 1e-4;
    const Vec3 moved = (eeFk(q + qd * dt) - eeFk(q)) / dt;
    CHECK((moved - J * qd).norm() < 1e-3);
  }
  {  // speed cap only while the base moves
    SafetyFilter f;
    f.ee_speed_cap = 0.05;
    const Vec6 qd = Vec6::Constant(0.5);
    CHECK((f.filter(q, qd, 0.0, 0.0) - qd).norm() < 1e-12);
    const Vec6 moving = f.filter(q, qd, 0.3, 0.0);
    CHECK(near((J * moving).norm(), 0.05, 1e-6) && f.speed_clipped == 1);
  }
  const Vec3 p = eeFk(q);
  const Box wall{Vec3(p[0] + 0.01, p[1] - 1, p[2] - 1), Vec3(p[0] + 1, p[1] + 1, p[2] + 1)};
  {  // slides along the wall instead of through it
    SafetyFilter f;
    f.boxes = {wall};
    const Vec6 qd = J.completeOrthogonalDecomposition().pseudoInverse() * Vec3(0.2, 0.1, 0.0);
    const Vec3 v = J * f.filter(q, qd);
    CHECK(v[0] <= 1e-6 && near(v[1], 0.1, 1e-3) && f.wall_clipped == 1);
  }
  {  // moving away is untouched
    SafetyFilter f;
    f.boxes = {wall};
    const Vec6 qd = J.completeOrthogonalDecomposition().pseudoInverse() * Vec3(-0.2, 0.0, 0.0);
    CHECK((f.filter(q, qd) - qd).norm() < 1e-9 && f.wall_clipped == 0);
  }
  {  // sdf signs
    const Box b{Vec3(0, 0, 0), Vec3(1, 1, 1)};
    Vec3 n;
    CHECK(near(b.sdfAndNormal(Vec3(2, 0.5, 0.5), n), 1.0, 1e-9));
    CHECK(b.sdfAndNormal(Vec3(0.5, 0.5, 0.9), n) < 0 && near(n[2], 1.0, 1e-9));
  }
  std::printf("fk %.6f %.6f %.6f\nall passed\n", p[0], p[1], p[2]);
  return 0;
}

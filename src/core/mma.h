// Method of Moving Asymptotes (Svanberg 1987), in the form of Svanberg's
// 2007 "MMA and GCMMA - two methods for nonlinear optimization" notes:
//
//   minimize   f0(x) + a0 z + sum_i ( c_i y_i + 0.5 d_i y_i^2 )
//   subject to f_i(x) - a_i z - y_i <= 0,   i = 1..m
//              xmin <= x <= xmax,  y >= 0,  z >= 0
//
// with a0 = 1, a_i = 0, c_i = 1000, d_i = 1 (the standard choice that makes
// the artificial variables vanish when the problem is feasible).
// The convex subproblem is solved by a primal-dual interior-point method.
// See docs/THEORY.md section 6.
#pragma once
#include <vector>

namespace topopt {

class MMA {
public:
    MMA(int n, int m);

    // One MMA iteration. x is updated in place.
    //   f0, df0dx[n]         objective value (unused by the update itself) and gradient
    //   fval[m], dfdx[m][n]  constraint values (f_i <= 0) and gradients
    //   xmin, xmax           box bounds; move = max step as a fraction of (xmax - xmin)
    void update(std::vector<double>& x, const std::vector<double>& df0dx, const std::vector<double>& fval,
                const std::vector<std::vector<double>>& dfdx, const std::vector<double>& xmin,
                const std::vector<double>& xmax, double move);

    // KKT residual of the last subproblem solve (max-norm), for tests.
    double lastSubproblemResidual() const { return lastResidual_; }
    int iteration() const { return iter_; }

    double asyInit = 0.5, asyIncr = 1.2, asyDecr = 0.7, albefa = 0.1;
    double cPenalty = 1000.0, dPenalty = 1.0, a0 = 1.0;
    double epsimin = 1e-7;       // the barrier is reduced by 10x while above this
    double residualFactor = 0.9; // each barrier is solved to max residual <= this x barrier (tests tighten it)

private:
    void subsolve(const std::vector<double>& alfa, const std::vector<double>& beta, const std::vector<double>& p0,
                  const std::vector<double>& q0, const std::vector<std::vector<double>>& P,
                  const std::vector<std::vector<double>>& Q, const std::vector<double>& b, std::vector<double>& x);

    int n_, m_, iter_ = 0;
    std::vector<double> xold1_, xold2_, low_, upp_;
    double lastResidual_ = 0;
};

} // namespace topopt

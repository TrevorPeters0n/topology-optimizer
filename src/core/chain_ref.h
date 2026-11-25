// CPU double-precision reference of the full design chain (filter ->
// projection -> SIMP -> direct FE solve -> compliance) with analytic
// sensitivities. Independent of the GPU code path; used by the validation
// tests (finite-difference gradient check, GPU-vs-reference comparison).
// Small grids only: it assembles and factorizes a global matrix.
#pragma once
#include "problem.h"
#include <vector>

namespace topopt {

struct RefEval {
    double objective = 0, volume = 0;
    std::vector<double> compliance;   // per load case
    std::vector<double> xPhys;
    std::vector<double> dc, dv;       // d objective / dx, d volume / dx (per element)
    // Stress constraint quantities (filled when settings.stressConstraint), per load case:
    // p-norm of the relaxed von Mises stress, its maximum, and d(p-norm)/dx.
    std::vector<double> stressPN, stressMax;
    std::vector<std::vector<double>> dStress;
    // Deflection limits, per load case and limit: the measure q [mm] and dq/dx.
    std::vector<std::vector<double>> dispQ;
    std::vector<std::vector<std::vector<double>>> dDisp;
    // Length-scale constraint (settings.minThickness > 0): g and dg/dx.
    double lengthG = 0;
    std::vector<double> dLength;
};

RefEval evaluateRef(const Problem& problem, const OptSettings& settings, const std::vector<double>& x,
                    double penal, double beta, bool wantGrad);

} // namespace topopt

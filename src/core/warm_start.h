// Starting designs from earlier results (docs/SPEEDUP_OPTIONS.md): a design-variable field on one
// voxel grid is resampled by position onto another (same grid for a warm start, a finer one for
// coarse-to-fine). THEORY 17.20.
#pragma once
#include "grid.h"
#include "problem.h"
#include <vector>

namespace topopt {

// Trilinear interpolation between voxel centres of (g, f) at point p [mm]. Negative values mark voxels
// outside the part: they and points beyond g are skipped and the weights renormalized over the rest
// (so the density next to the envelope is not thinned); 0 where no sample is left.
float sampleField(const Grid& g, const std::vector<float>& f, const double p[3]);

// f resampled at the voxel centres of `to`.
std::vector<float> resampleField(const Grid& from, const std::vector<float>& f, const Grid& to);

class FieldInitialDensity final : public InitialDensitySource {
public:
    FieldInitialDensity(const Grid& g, std::vector<float> f) : grid_(g), field_(std::move(f)) {}
    void fill(const Problem& problem, const OptSettings& settings, std::vector<float>& x) override;

private:
    Grid grid_;
    std::vector<float> field_;
};

} // namespace topopt

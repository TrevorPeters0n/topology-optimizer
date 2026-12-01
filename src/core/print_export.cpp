#include "print_export.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace topopt {

namespace {

const char* modeName(int m) { return m == 0 ? "in the layers" : m == 1 ? "layers pulled apart" : m == 2 ? "layer bond sheared" : ""; }

std::string describe(const BuildOrientation& o, const std::vector<std::string>& cases) {
    char buf[512];
    int n = std::snprintf(buf, sizeof buf, "up was %s, so the side facing (%.2f, %.2f, %.2f) goes on the plate; %.1f %% of the surface needs support, "
                                           "%.0f mm^2 flat on the plate, %.1f mm tall",
                          o.name.c_str(), -o.dir[0] + 0.0, -o.dir[1] + 0.0, -o.dir[2] + 0.0, 100 * o.overhangShare, o.plateArea, o.height);
    if (o.strengthSF > 0 && n > 0 && n < int(sizeof buf)) {
        n += std::snprintf(buf + n, sizeof buf - n, ".\n    Safety factor %.2f", o.strengthSF);
        if (o.strengthMode >= 0 && o.strengthCase >= 0 && o.strengthCase < int(cases.size()) && n < int(sizeof buf))
            std::snprintf(buf + n, sizeof buf - n, " (%s, load case '%s'): the material breaks at about %.2f x the design loads", modeName(o.strengthMode),
                          cases[o.strengthCase].c_str(), o.strengthSF);
    }
    return buf;
}

} // namespace

const char* failureModeName(int m) { return modeName(m); }

std::string describeFailure(const FailurePrediction& f, const std::string& in) {
    std::string t;
    char buf[640];
    auto where = [](const std::string& near, const std::array<double, 3>& at) {
        char w[200];
        if (!near.empty()) std::snprintf(w, sizeof w, "near '%s', at (%.1f, %.1f, %.1f) mm", near.c_str(), at[0], at[1], at[2]);
        else std::snprintf(w, sizeof w, "at (%.1f, %.1f, %.1f) mm", at[0], at[1], at[2]);
        return std::string(w);
    };
    auto load = [](double x, double N) {
        char w[160];
        if (N > 0) std::snprintf(w, sizeof w, "about %.0f N = %.1f kg", x * N, x * N / 9.80665);
        else w[0] = 0;
        return std::string(w);
    };
    const double L = f.limit();
    if (!(L > 0)) {
        t += in + "EXPECTED LIMIT: not known (the material has no yield strength";
        t += f.buckleChecked ? ", and it does not buckle).\n" : ").\n";
        return t;
    }
    const bool bk = f.buckles();
    const double N = bk ? f.buckleLoadN : f.breakLoadN;
    std::snprintf(buf, sizeof buf, "%sEXPECTED LIMIT: about %.2f x the design loads", in.c_str(), L);
    t += buf;
    if (N > 0) {
        std::snprintf(buf, sizeof buf, " (load case '%s': %.0f N = %.1f kg, so %s)", (bk ? f.buckleCase : f.breakCase).c_str(), N, N / 9.80665, load(L, N).c_str());
        t += buf;
    }
    t += ".\n";
    if (bk) {
        t += in + "It BUCKLES first: a squeezed member bows out sideways and folds, " + where(f.buckleNear, f.buckleAt) + ".\n";
        if (f.breakSF > 0) {
            std::snprintf(buf, sizeof buf, "%sThe material itself would only break at about %.2f x (%s), %s.\n", in.c_str(), f.breakSF,
                          f.breakMode >= 0 ? modeName(f.breakMode) : "von Mises", where(f.breakNear, f.breakAt).c_str());
            t += buf;
        }
        std::snprintf(buf, sizeof buf,
                      "%sReal prints fold somewhat earlier than this (crooked members, printing flaws), often 10-30 %%:\n"
                      "%sexpect the first folding at about %.2f-%.2f x%s%s%s.\n",
                      in.c_str(), in.c_str(), 0.7 * L, 0.9 * L, N > 0 ? " (" : "",
                      N > 0 ? (std::to_string(int(std::lround(0.7 * L * N / 9.80665))) + "-" + std::to_string(int(std::lround(0.9 * L * N / 9.80665))) + " kg").c_str() : "",
                      N > 0 ? ")" : "");
        t += buf;
    } else {
        std::snprintf(buf, sizeof buf, "%sIt BREAKS first (%s), %s.\n", in.c_str(), f.breakMode >= 0 ? modeName(f.breakMode) : "the material yields",
                      where(f.breakNear, f.breakAt).c_str());
        t += buf;
        if (f.buckleSF > 0) {
            std::snprintf(buf, sizeof buf, "%sBuckling would only come at about %.2f x, %s.\n", in.c_str(), f.buckleSF, where(f.buckleNear, f.buckleAt).c_str());
            t += buf;
        } else if (f.buckleChecked) {
            t += in + "It does not buckle under these loads.\n";
        } else {
            t += in + "Buckling was not checked.\n";
        }
        t += in + "The strength values are typical for the material, not measured for your printer and filament.\n";
    }
    return t;
}

PrintExport writePrintFiles(const std::string& exportPath, const TriMesh& mesh, const BuildOrientation& easiest, const BuildOrientation* strongest,
                            const std::vector<std::string>& loadCases, double requiredSF, bool madePrintable, const FailurePrediction* failEasiest,
                            const FailurePrediction* failStrongest) {
    PrintExport out;
    namespace fs = std::filesystem;
    const fs::path p(exportPath);
    const std::string stem = (p.parent_path() / p.stem()).string();
    const std::string base = p.stem().string();
    auto header = [](const BuildOrientation& o) {
        char h[96];
        std::snprintf(h, sizeof h, "topopt print-ready: plate at z=0, build +Z (was up %.3f %.3f %.3f)", o.dir[0] + 0.0, o.dir[1] + 0.0, o.dir[2] + 0.0);
        return std::string(h);
    };
    const std::string fe = stem + "_print_easiest.stl";
    saveSTLBinary(fe, orientForPrint(mesh, easiest.dir), header(easiest));
    out.files.push_back(fe);
    bool both = false;
    if (strongest && strongest->strengthSF > 0) {
        const double c = easiest.dir[0] * strongest->dir[0] + easiest.dir[1] * strongest->dir[1] + easiest.dir[2] * strongest->dir[2];
        both = c < std::cos(3.14159265358979323846 / 180.0);
        if (both) {
            const std::string fs2 = stem + "_print_strongest.stl";
            saveSTLBinary(fs2, orientForPrint(mesh, strongest->dir), header(*strongest));
            out.files.push_back(fs2);
        }
    }
    std::string t;
    t += "Print orientation for " + base + ".stl (Topology Optimizer)\n\n";
    if (failEasiest) {
        t += "Printed as recommended (" + base + "_print_easiest.stl):\n";
        t += describeFailure(*failEasiest, "  ") + "\n";
    }
    t += "The files below are print-ready copies of the part, already turned the right way: the side\n"
         "that goes on the build plate is at the bottom (z = 0) and the layers build up along +Z.\n"
         "Import them as they are; do not let the slicer re-orient them.\n\n";
    char req[64];
    std::snprintf(req, sizeof req, "%.2f", requiredSF);
    t += base + "_print_easiest.stl\n    ";
    t += madePrintable ? "The orientation the part was made printable for (no supports needed).\n    "
                       : std::string("Easiest to print") + (easiest.strengthSF > 0 ? " that reaches the safety factor " + std::string(req) : "") + ".\n    ";
    t += describe(easiest, loadCases) + ".\n";
    if (failEasiest) {
        char lim[200];
        std::snprintf(lim, sizeof lim, "    Limit printed this way: about %.2f x the loads, by %s.\n", failEasiest->limit(),
                      failEasiest->buckles() ? "buckling" : "breaking");
        if (failEasiest->limit() > 0) t += lim;
    }
    t += "\n";
    if (both) {
        t += base + "_print_strongest.stl\n    Strongest orientation found (material strength).\n    " + describe(*strongest, loadCases) + ".\n";
        if (failStrongest && failStrongest->limit() > 0) {
            char lim[300];
            std::snprintf(lim, sizeof lim, "    Limit printed this way: about %.2f x the loads, by %s.%s\n", failStrongest->limit(),
                          failStrongest->buckles() ? "buckling" : "breaking",
                          failStrongest->buckles() ? " Buckling does not depend on the print orientation, so this is no stronger in use." : "");
            t += lim;
        }
        t += "\n";
    } else if (strongest && strongest->strengthSF > 0) {
        t += "The easiest orientation is also the strongest found.\n\n";
    }
    t += "The safety factors assume solid material (100 % infill) and the material's strength along\n"
         "and across the layers as set in the app (typical values, not measured for your printer and\n"
         "filament). A printed test tells how close they come.\n\n"
         "OrcaSlicer\n"
         "1. Import the _print_ file (File > Import > Import 3MF/STL/STEP/SVG/OBJ/AMF...). Orca keeps\n"
         "   the file's orientation and drops the part onto the plate.\n"
         "2. Do not use Auto orient or Lay on face: both turn the part, and the strength above holds\n"
         "   only for the orientation in the file. Moving the part on the plate or turning it about\n"
         "   the vertical axis (Z) is fine.\n"
         "3. If the part rests on a point or an edge (a tilted orientation), turn on supports\n"
         "   (Support > Enable support, type tree(auto)) and a brim (Others > Brim type: Outer brim\n"
         "   only, width 5-8 mm) so it cannot tip over while printing.\n"
         "4. For a strength test, print solid: Strength > Sparse infill density 100 %. With less\n"
         "   infill the part is weaker than these numbers.\n"
         "5. Slice and check the layer preview: the layers should stack along the direction shown\n"
         "   in the app's 'Print' view.\n";
    const std::string ft = stem + "_print.txt";
    std::ofstream f(ft);
    if (!f) throw std::runtime_error("cannot write " + ft);
    f << t;
    out.files.push_back(ft);
    out.text = t;
    return out;
}

} // namespace topopt

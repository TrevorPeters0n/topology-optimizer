// Print-ready copies of an exported part (THEORY 17.27): the part rotated so the side that goes
// on the build plate is at z = 0 and the build direction is +Z, one STL per offered orientation,
// plus a text file with the orientations and how to bring them into the slicer unchanged.
#pragma once
#include "mesh.h"
#include "orientation.h"
#include <array>
#include <string>
#include <vector>

namespace topopt {

// What the part is predicted to do when the loads are raised (THEORY 17.30): break (material
// strength, for one print orientation) or buckle (a compressed member folds, THEORY 17.28),
// whichever comes first, and where.
struct FailurePrediction {
    double breakSF = 0;               // x the loads at which it breaks; 0 = unknown (no yield strength)
    int breakMode = -1;               // 0 in the layers, 1 layers pulled apart, 2 layer bond sheared; -1 isotropic
    std::array<double, 3> breakAt{0, 0, 0};
    std::string breakNear, breakCase; // nearest feature ("" if unknown), load case
    double breakLoadN = 0;            // that load case's total applied force [N]
    bool buckleChecked = false;
    double buckleSF = 0;              // x the loads at which it buckles; 0 = does not buckle
    std::array<double, 3> buckleAt{0, 0, 0};
    std::string buckleNear, buckleCase;
    double buckleLoadN = 0;
    bool buckles() const { return buckleSF > 0 && (breakSF <= 0 || buckleSF < breakSF); }
    double limit() const { return buckles() ? buckleSF : breakSF; } // 0 = unknown
};
// Plain-language summary, one line each, every line starting with `indent`:
//   EXPECTED LIMIT: about L x the design loads (case: F N = m kg -> about L F N = L m kg).
//   First: it buckles / breaks (how), near <feature> at (x, y, z) mm.
//   The other one: at about S x, near ...
//   What to expect from a real print.
std::string describeFailure(const FailurePrediction& f, const std::string& indent = "");
const char* failureModeName(int mode); // "in the layers", ... ("" for -1)

struct PrintExport {
    std::vector<std::string> files;  // written, STLs first
    std::string text;                // contents of the instructions file
};

// exportPath: the exported part ("Exports/part.stl"). Writes next to it:
//   part_print_easiest.stl, part_print_strongest.stl (when it is a different orientation, more
//   than 1 degree apart; layer-aware materials only), part_print.txt.
// loadCases: names, for the governing case. requiredSF: the target the easiest one meets.
// failEasiest / failStrongest (optional): the predicted failure printed each way; the notes then
// lead with the expected limit of the easiest orientation.
PrintExport writePrintFiles(const std::string& exportPath, const TriMesh& mesh, const BuildOrientation& easiest, const BuildOrientation* strongest,
                            const std::vector<std::string>& loadCases, double requiredSF, bool madePrintable = false,
                            const FailurePrediction* failEasiest = nullptr, const FailurePrediction* failStrongest = nullptr);

} // namespace topopt

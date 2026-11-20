#include "diagnose.h"
#include "supports.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <map>

namespace topopt {

namespace {

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

const char* axisName(int a) { return a == 0 ? "X" : a == 1 ? "Y" : "Z"; }

std::string quoted(const std::string& s) { return "'" + s + "'"; }

Issue make(Issue::Level lv, std::string title, std::string detail, std::vector<std::string> fixes, int lc = -1, std::vector<uint32_t> faces = {}) {
    Issue i;
    i.level = lv; i.title = std::move(title); i.detail = std::move(detail); i.fixes = std::move(fixes); i.loadCase = lc; i.faces = std::move(faces);
    return i;
}

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// Text between the first pair of single quotes (a load-case name in our messages).
std::string quotedName(const std::string& s) {
    const size_t a = s.find('\''), b = a == std::string::npos ? a : s.find('\'', a + 1);
    return (a == std::string::npos || b == std::string::npos) ? std::string() : s.substr(a + 1, b - a - 1);
}

// Which of the app's steps an issue belongs to (for the step headers' status marks).
void assignStep(Issue& i) {
    if (i.step) return;
    const std::string& t = i.title;
    if (contains(t, "load cases are switched off") || contains(t, "No load case") || contains(t, "deleted load case")) i.step = 3;
    else if (contains(t, "keep-solid region covers") || contains(t, "keep-void region covers") || contains(t, "faces that do not exist") ||
             contains(t, "faces too small")) i.step = 4;
    else if (i.loadCase >= 0 || contains(t, "load in") || contains(t, "is not held") || contains(t, "part is not")) i.step = 4;
    else if (contains(t, "voxel") || contains(t, "solver") || contains(t, "GPU")) i.step = 5;
    else if (contains(t, "yield strength set")) i.step = 2;
    else if (contains(t, "open edges") || contains(t, "file") || contains(t, "geometry") || contains(t, "surface could not")) i.step = 1;
    else if (contains(t, "stress limit") || contains(t, "volume fraction") || contains(t, "Lightest") || contains(t, "Keep-solid") ||
             contains(t, "keep-solid") || contains(t, "Too many") || contains(t, "nothing left")) i.step = 6;
}
void assignSteps(std::vector<Issue>& v) { for (Issue& i : v) assignStep(i); }


const std::string kActivate = "In step 3 (Load cases), click the dot in front of the load case so new supports and loads go to it.";

// "Click the dot in front of the load case" only helps when there is more than one.
void pruneActivate(std::vector<Issue>& v, const Setup& s) {
    if (s.cases.size() > 1) return;
    for (Issue& i : v) i.fixes.erase(std::remove(i.fixes.begin(), i.fixes.end(), kActivate), i.fixes.end());
}


} // namespace

bool hasErrors(const std::vector<Issue>& v) {
    for (const Issue& i : v) if (i.level == Issue::Error) return true;
    return false;
}

std::vector<Issue> quickCheck(const Setup& s, const TriMesh& mesh, size_t openEdges) {
    std::vector<Issue> out;
    if (mesh.tris.empty()) return out;
    const uint32_t nf = mesh.numFaces;

    if (openEdges > 0)
        out.push_back(make(Issue::Warning, fmt("The surface has %zu open edges (it is not watertight)", openEdges),
                           "Inside and outside are then decided by a majority vote of three ray directions, which usually works but can leave holes or "
                           "extra material where the surface has gaps.",
                           {"Re-export the part from CAD as a closed solid (STEP, or STL with 'watertight'/'solid' on).",
                            "Look at 'Preview voxels' on the right: if the voxels look right, you can ignore this."}));

    // Items that point at faces the geometry does not have any more.
    for (size_t q = 0; q < s.items.size(); ++q) {
        const SetupItem& it = s.items[q];
        bool bad = it.faces.empty();
        for (uint32_t f : it.faces) bad = bad || f >= nf;
        if (bad)
            out.push_back(make(Issue::Error, "A support, load or region refers to faces that do not exist",
                               "This happens when the geometry or the face grouping changed after the item was made.",
                               {"In 'Defined' (step 4), remove the item with x and add it again on the right faces."}));
    }

    int enabled = 0;
    for (const auto& c : s.cases) enabled += c.enabled;
    if (s.cases.empty() || enabled == 0)
        out.push_back(make(Issue::Error, "All load cases are switched off", "Nothing would be optimized for.",
                           {"In step 3 (Load cases), tick 'on' for at least one load case."}));

    for (int c = 0; c < int(s.cases.size()); ++c) {
        const LoadCaseDef& lc = s.cases[c];
        if (!lc.enabled) continue;
        const std::string name = quoted(lc.name);
        int fixedAxes = 0, nSup = 0, nLoad = 0;
        std::vector<uint32_t> supFaces, loadFaces;
        std::map<uint32_t, int> faceFix; // face -> fixed axes
        for (const SetupItem& it : s.items) {
            if (it.loadCase != c) continue;
            if (it.kind == ItemKind::Support) {
                ++nSup;
                const int bits = (it.fix[0] ? 1 : 0) | (it.fix[1] ? 2 : 0) | (it.fix[2] ? 4 : 0);
                fixedAxes |= bits;
                for (uint32_t f : it.faces) { supFaces.push_back(f); faceFix[f] |= bits; }
            } else if (it.kind == ItemKind::Force) {
                if (it.force[0] != 0 || it.force[1] != 0 || it.force[2] != 0) { ++nLoad; loadFaces.insert(loadFaces.end(), it.faces.begin(), it.faces.end()); }
            } else if (it.kind == ItemKind::Pressure) {
                if (it.pressure != 0) { ++nLoad; loadFaces.insert(loadFaces.end(), it.faces.begin(), it.faces.end()); }
            }
        }
        // Where are this case's supports / loads if they were added to another case by mistake?
        auto elsewhere = [&](bool supports) {
            for (const SetupItem& it : s.items)
                if (it.loadCase != c && it.loadCase >= 0 && it.loadCase < int(s.cases.size()) &&
                    (supports ? it.kind == ItemKind::Support : (it.kind == ItemKind::Force || it.kind == ItemKind::Pressure)))
                    return s.cases[it.loadCase].name;
            return std::string();
        };
        if (nSup == 0) {
            std::vector<std::string> fixes = {kActivate,
                                              "Click the faces where the part is held in reality (e.g. the inside of bolt holes; Ctrl+click adds more faces).",
                                              "Under 'Fixed support' keep X, Y and Z ticked and press 'Add support'."};
            const std::string other = elsewhere(true);
            if (!other.empty())
                fixes.insert(fixes.begin(), "There are supports in " + quoted(other) + ". Supports belong to one load case: add them to " + name + " as well.");
            out.push_back(make(Issue::Error, "Nothing holds the part in " + name,
                               "Every load case needs at least one support (a fixed face). Without one, the load would just push the part away and "
                               "there is no solution.",
                               fixes, c));
        } else if (fixedAxes != 7) {
            std::string missing;
            for (int a = 0; a < 3; ++a)
                if (!((fixedAxes >> a) & 1)) missing += std::string(missing.empty() ? "" : " and ") + axisName(a);
            out.push_back(make(Issue::Error, "In " + name + " the part can still slide along " + missing,
                               "No support in this load case fixes the " + missing + " direction, so nothing stops the part moving that way.",
                               {kActivate, "Select a support face again, tick " + missing + " under 'Fixed support' and press 'Add support' "
                                "(in most real parts a bolted or clamped face is fixed in all three directions)."},
                               c, supFaces));
        }
        if (nLoad == 0) {
            std::vector<std::string> fixes = {kActivate,
                                              "Click the face(s) where the load acts.",
                                              "Enter the force under 'Force' (Fx, Fy, Fz in newtons, or a magnitude with push/pull) and press 'Add force', "
                                              "or enter a pressure and press 'Add pressure'."};
            const std::string other = elsewhere(false);
            if (!other.empty())
                fixes.insert(fixes.begin(), "There are loads in " + quoted(other) + ". Each load case needs its own; switch off " + name + " if it is not needed.");
            out.push_back(make(Issue::Error, "No load acts in " + name,
                               "The optimizer makes the part as stiff as possible against the loads; without a load there is nothing to design for.",
                               fixes, c));
        } else {
            // Loads applied only to fully fixed faces do nothing.
            bool allFixed = !loadFaces.empty();
            for (uint32_t f : loadFaces) allFixed = allFixed && faceFix.count(f) && faceFix[f] == 7;
            if (allFixed)
                out.push_back(make(Issue::Error, "The load in " + name + " acts only on faces that are fixed",
                                   "A force on a fixed face goes straight into the support and never reaches the part.",
                                   {"Remove the load (x in 'Defined') and put it on the face where it really acts, away from the supports."}, c, loadFaces));
            else {
                std::vector<uint32_t> both;
                for (uint32_t f : loadFaces) if (faceFix.count(f)) both.push_back(f);
                if (!both.empty())
                    out.push_back(make(Issue::Warning, "Some loaded faces in " + name + " are also supports",
                                       "The part of the load on fixed directions goes straight into the support.",
                                       {"Check that this is intended; usually a load and a support are on different faces."}, c, both));
            }
        }
    }

    const OptSettings& o = s.settings;
    if (o.formulation == Formulation::MinVolume && !o.stressConstraint && !(o.complianceLimit > 0))
        out.push_back(make(Issue::Error, "'Lightest part within limits' needs a limit",
                           "Without a stress or stiffness limit the lightest part is no part at all.",
                           {"In step 6, tick 'stress constraint' and enter a limit (e.g. yield strength / 2), and/or tick 'compliance limit'."}));
    if (o.stressConstraint && s.material.yield > 0 && o.stressLimit > s.material.yield)
        out.push_back(make(Issue::Warning, fmt("The stress limit (%.3g MPa) is above the yield strength (%.3g MPa)", o.stressLimit, s.material.yield),
                           "A part designed to this limit is expected to yield.",
                           {fmt("Use a limit below the yield strength, e.g. %.3g MPa for a safety factor of 2.", s.material.yield / 2)}));
    if (o.formulation == Formulation::MinCompliance && o.volfrac < 0.08)
        out.push_back(make(Issue::Warning, fmt("Very low volume fraction (%.0f %%)", 100 * o.volfrac),
                           "With this little material, members get thinner than the filter radius can resolve and the result tends to be grey and "
                           "disconnected.",
                           {"Start with 0.2 - 0.4 and lower it once the design looks right."}));
    if (s.material.yield <= 0)
        out.push_back(make(Issue::Tip, "No yield strength set: safety factors will not be shown",
                           "", {"In step 2 (Material), pick a material from the list or type its yield strength in MPa."}));
    assignSteps(out);
    pruneActivate(out, s);
    return out;
}

std::vector<Issue> fullCheck(const Setup& s, const TriMesh& mesh, const VoxelizeResult& vox) {
    std::vector<Issue> out;
    Problem p;
    BuildReport rep;
    try {
        const FaceVoxelMap map(mesh, vox);
        p = buildProblem(mesh, vox, map, s, &rep);
    } catch (const std::exception& e) {
        out.push_back(explainError(e.what()));
        assignSteps(out);
        pruneActivate(out, s);
        return out;
    }
    for (size_t q = 0; q < rep.items.size() && q < s.items.size(); ++q) {
        const SetupItem& it = s.items[q];
        if ((it.kind == ItemKind::KeepSolid || it.kind == ItemKind::KeepVoid) && rep.items[q].voxels == 0)
            out.push_back(make(Issue::Warning, fmt("A keep-%s region covers no voxel", it.kind == ItemKind::KeepSolid ? "solid" : "void"),
                               fmt("Its depth (%.3g mm) is less than half a voxel (%.3g mm), so it has no effect.", it.depth, s.voxelSize),
                               {fmt("Remove it and add it again with a depth of at least %.3g mm, or use a smaller voxel size.", 1.5 * s.voxelSize)},
                               -1, it.faces));
    }
    for (const std::string& w : rep.warnings)
        if (contains(w, "could not be matched"))
            out.push_back(make(Issue::Warning, "Some of the voxel model's surface could not be matched to the part's faces",
                               w + " Supports or loads on those spots may be incomplete.",
                               {"Usually caused by gaps in the surface; check 'Preview voxels', or re-export the geometry as a closed solid."}));

    // Free rigid-body motions, grouped per load case and piece.
    const std::vector<FreeMotion> fm = findFreeMotions(p);
    std::map<std::pair<int, int>, std::vector<FreeMotion>> groups;
    for (const FreeMotion& m : fm) groups[{m.loadCase, m.component}].push_back(m);
    int pieces = 0;
    for (const auto& g : groups) pieces = std::max(pieces, g.first.second + 1);
    for (const auto& [key, ms] : groups) {
        const std::string name = quoted(p.cases[key.first].name);
        if (ms.size() == 6 && key.second > 0) {
            const FreeMotion& m = ms[0];
            out.push_back(make(Issue::Error, fmt("A separate piece of the part is not held in %s", name.c_str()),
                               fmt("The voxel model has a piece of %zu voxels around (%.3g, %.3g, %.3g) mm that does not touch the rest of the part "
                                   "through a face, and no support holds it. It can float away, and the solver cannot converge.",
                                   m.componentVoxels, m.centre[0], m.centre[1], m.centre[2]),
                               {"If it should be connected: the connection is thinner than a voxel. Use a smaller voxel size and check 'Preview voxels'.",
                                "If it really is separate: add a support on it, or remove it from the geometry."},
                               key.first));
            continue;
        }
        std::vector<std::string> what;
        bool rot = false;
        for (const FreeMotion& m : ms) {
            if (!m.rotation) what.push_back(fmt("slide along (%.2g, %.2g, %.2g)", m.axis[0], m.axis[1], m.axis[2]));
            else { rot = true; what.push_back(fmt("turn about an axis along (%.2g, %.2g, %.2g) through (%.3g, %.3g, %.3g) mm", m.axis[0], m.axis[1], m.axis[2], m.point[0], m.point[1], m.point[2])); }
        }
        std::string detail = "The supports of this load case still let the part ";
        for (size_t k = 0; k < what.size(); ++k) detail += (k ? (k + 1 == what.size() ? " and " : ", ") : "") + what[k];
        detail += ". Nothing resists that motion, so the solver cannot converge.";
        std::vector<std::string> fixes = {kActivate};
        if (rot) {
            fixes.push_back("A single small face, a single line of faces or one hole axis can act like a hinge. Add a support on a second face away "
                            "from that axis (for example a second bolt hole).");
            fixes.push_back("Or tick all of X, Y and Z on a support that covers a larger area.");
        } else {
            fixes.push_back("Add a support that fixes that direction: select a support face, tick the missing direction and press 'Add support'.");
        }
        out.push_back(make(Issue::Error, "In " + name + " the part is not fully held", detail, fixes, key.first));
    }

    // Keep-solid regions against the volume budget.
    if (s.settings.formulation == Formulation::MinCompliance) {
        double solid = 0, part = 0;
        for (size_t e = 0; e < p.cls.size(); ++e) {
            if (p.cls[e] == Outside) continue;
            part += 1;
            if (p.cls[e] == Solid) solid += 1;
        }
        const double frac = part > 0 ? solid / part : 0;
        const double vf = s.settings.volfrac;
        if (frac >= vf)
            out.push_back(make(Issue::Error, fmt("Keep-solid regions already use %.0f %% of the part, more than the %.0f %% volume fraction", 100 * frac, 100 * vf),
                               "The volume fraction is the material budget for the whole part, and keep-solid regions are always full. There is "
                               "nothing left for the optimizer to place.",
                               {fmt("Raise 'volume fraction' in step 6 to at least %.2f (better %.2f).", std::ceil(100 * frac + 1) / 100, std::min(1.0, frac + 0.15)),
                                "Or make the keep-solid regions thinner: remove them in 'Defined' and add them again with a smaller depth, or untick "
                                "'also keep these faces solid' before adding supports and loads."}));
        else if (frac > 0.75 * vf)
            out.push_back(make(Issue::Warning, fmt("Keep-solid regions use %.0f %% of the part out of a %.0f %% budget", 100 * frac, 100 * vf),
                               "Little material is left for the optimizer to design with; the result will be mostly the keep-solid regions joined by "
                               "thin members.",
                               {"Raise the volume fraction, or use thinner keep-solid regions."}));
    }
    assignSteps(out);
    pruneActivate(out, s);
    return out;
}

Issue explainErrorRaw(const std::string& m);
Issue explainError(const std::string& m) {
    Issue i = explainErrorRaw(m);
    assignStep(i);
    return i;
}
Issue explainErrorRaw(const std::string& m) {
    const std::string name = quotedName(m);
    const std::string q = name.empty() ? std::string("a load case") : quoted(name);
    if (contains(m, "no voxel centre lies inside"))
        return make(Issue::Error, "The voxel size is too large for this part",
                    "Not a single voxel centre falls inside the part, so there is nothing to optimize.",
                    {"Lower 'voxel size' in step 5; aim for at least 4 voxels across the thinnest wall."});
    if (contains(m, "more than 4096 voxels"))
        return make(Issue::Error, "The voxel size is too small for this part", "The grid would have more than 4096 voxels along one side.",
                    {"Raise 'voxel size' in step 5. The GPU memory estimate there shows what fits."});
    if (contains(m, "voxel size must be positive"))
        return make(Issue::Error, "The voxel size must be larger than zero", "", {"Enter a voxel size in millimetres in step 5."});
    if (contains(m, "is not held in all three directions"))
        return make(Issue::Error, "In " + q + " the part is not held in all three directions",
                    "Each of X, Y and Z must be fixed by some support in every load case.",
                    {kActivate, "Select a support face, tick the missing direction(s) and press 'Add support'."});
    if (contains(m, "has no force acting on a free degree"))
        return make(Issue::Error, "The load in " + q + " never reaches the part",
                    "Every load of this case sits on fixed faces (or is zero), so the part feels nothing.",
                    {"Put the load on the face where it really acts, away from the supports."});
    if (contains(m, "maps to no voxel face"))
        return make(Issue::Error, "A support or load in " + q + " is on faces too small to show up in the voxel model",
                    "At this voxel size no voxel face lies on the selected faces (typical for small fillets, chamfers or thin edges).",
                    {"Pick a larger face nearby, or lower the voxel size in step 5.",
                     "If the geometry changed since the item was made, remove it in 'Defined' and select its faces again."});
    if (contains(m, "All load cases are disabled") || contains(m, "No load case defined"))
        return make(Issue::Error, "No load case is switched on", "", {"In step 3 (Load cases), tick 'on' for at least one load case."});
    if (contains(m, "refers to a load case that does not exist"))
        return make(Issue::Error, "A support or load belongs to a deleted load case", "",
                    {"Remove it in 'Defined' (step 4) and add it again to an existing load case."});
    if (contains(m, "keep-solid regions alone exceed"))
        return make(Issue::Error, "The keep-solid regions use up the whole volume budget",
                    "Keep-solid regions are always full and count towards the volume fraction.",
                    {"Raise 'volume fraction' in step 6, or make the keep-solid regions thinner."});
    if (contains(m, "Minimum volume needs a stress limit"))
        return make(Issue::Error, "'Lightest part within limits' needs a limit", "",
                    {"In step 6, tick 'stress constraint' and enter a limit, and/or tick 'compliance limit'."});
    if (contains(m, "positive stress limit"))
        return make(Issue::Error, "The stress limit must be larger than zero", "", {"Enter a stress limit in MPa in step 6."});
    if (contains(m, "at most 16 constraints") || contains(m, "at most 15 load cases"))
        return make(Issue::Error, "Too many load cases for the stress constraint", "The optimizer handles up to 15 load cases with stress limits.",
                    {"Switch off some load cases, or untick 'compliance limit'."});
    if (contains(m, "no design voxels") || contains(m, "design space is empty"))
        return make(Issue::Error, "There is nothing left to optimize",
                    "Every voxel of the part is in a keep-solid or keep-void region.",
                    {"Remove some regions in 'Defined', or make them thinner."});
    if (contains(m, "coarsest level has"))
        return make(Issue::Error, "The voxel grid does not suit the solver",
                    "The solver needs grid dimensions it can halve several times; this part and voxel size leave a coarse problem that is too big.",
                    {"Change the voxel size slightly (for example by 5-10 %) and try again."});
    if (contains(m, "out of memory") || contains(m, "cudaErrorMemoryAllocation"))
        return make(Issue::Error, "The GPU ran out of memory", "",
                    {"Raise the voxel size in step 5 (doubling it needs about 8x less memory).", "Close other programs that use the GPU."});
    if (contains(m, "CUDA error") || contains(m, "no CUDA") || contains(m, "no GPU solver"))
        return make(Issue::Error, "The GPU could not be used", m,
                    {"Make sure the NVIDIA driver is installed and up to date, then restart the program."});
    if (contains(m, "cannot open") || contains(m, "cannot read"))
        return make(Issue::Error, "The file could not be opened", m, {"Check that the file exists and is not open in another program."});
    if (contains(m, "unsupported geometry file type"))
        return make(Issue::Error, "This file type is not supported", m, {"Export the part as STEP (.step/.stp) or STL (.stl)."});
    if (contains(m, "STL") || contains(m, "STEP"))
        return make(Issue::Error, "The geometry file could not be read", m,
                    {"Export the part again from CAD (STEP preferred; STL as binary, in millimetres)."});
    if (contains(m, "not a topopt setup file"))
        return make(Issue::Error, "This is not a project file of this program", m, {"Open a .topopt.json file saved by Save project."});
    if (contains(m, "cannot write"))
        return make(Issue::Error, "The file could not be written", m, {"Choose a folder you can write to, and close the file if another program has it open."});
    return make(Issue::Error, "Something went wrong", m,
                {"Check the setup and try again. If it keeps happening, save the project and keep this message."});
}

} // namespace topopt

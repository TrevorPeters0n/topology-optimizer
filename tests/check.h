// Minimal test helpers: every check prints what it compared, so the ctest log
// doubles as the validation record.
#pragma once
#include <cmath>
#include <cstdio>

#include <cstdlib>
#include <exception>

namespace tt {
// Unbuffered output and a readable message if a test dies with an exception.
struct CrashReporter {
    CrashReporter() {
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        std::set_terminate([] {
            try {
                if (auto e = std::current_exception()) std::rethrow_exception(e);
                std::printf("TERMINATED without an active exception\n");
            } catch (const std::exception& ex) {
                std::printf("UNCAUGHT EXCEPTION: %s\n", ex.what());
            } catch (...) {
                std::printf("UNCAUGHT EXCEPTION of unknown type\n");
            }
            std::_Exit(3);
        });
    }
};
inline CrashReporter crashReporter;

inline int& failures() { static int f = 0; return f; }
inline void checkTrue(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what);
    if (!ok) ++failures();
}
// |value - ref| <= tol * max(|ref|, floor)
inline void checkRel(double value, double ref, double tol, const char* what, double floor = 0.0) {
    const double scale = std::fmax(std::fabs(ref), floor);
    const double err = scale > 0 ? std::fabs(value - ref) / scale : std::fabs(value - ref);
    const bool ok = err <= tol && std::isfinite(value);
    std::printf("  [%s] %s: value %.9g, reference %.9g, rel.err %.3e (tol %.1e)\n", ok ? " ok " : "FAIL", what, value, ref, err, tol);
    if (!ok) ++failures();
}
inline void checkBelow(double value, double limit, const char* what) {
    const bool ok = value <= limit && std::isfinite(value);
    std::printf("  [%s] %s: %.3e (limit %.1e)\n", ok ? " ok " : "FAIL", what, value, limit);
    if (!ok) ++failures();
}
inline int finish(const char* name) {
    std::printf("%s: %s (%d failure%s)\n", name, failures() ? "FAILED" : "PASSED", failures(), failures() == 1 ? "" : "s");
    return failures() ? 1 : 0;
}
} // namespace tt

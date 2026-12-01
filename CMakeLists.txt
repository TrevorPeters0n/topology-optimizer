cmake_minimum_required(VERSION 3.24)
project(topopt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TOPOPT_DOUBLE "Build the GPU solver in double precision (debugging aid; doubles VRAM)" OFF)

# CUDA is required for the solver; without it only the CPU library and CPU-only tests are built.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  # Emit native machine code for the target GPU (86 = RTX 30 series, compute capability 8.6).
  # Without it nvcc targets an older architecture and the driver must JIT-compile the embedded
  # PTX, which fails ("PTX was compiled with an unsupported toolchain") whenever the installed
  # driver is older than the toolkit (here: toolkit 13.5, driver supporting CUDA 13.3).
  set(TOPOPT_CUDA_ARCH "86" CACHE STRING "CUDA architecture(s) to compile for, e.g. 86 or 75;86")
  # The environment variable wins (package.ps1 -Zip sets it: cmd splits a ';' list on the command line).
  if(DEFINED ENV{TOPOPT_CUDA_ARCH})
    set(TOPOPT_CUDA_ARCH "$ENV{TOPOPT_CUDA_ARCH}" CACHE STRING "CUDA architecture(s) to compile for" FORCE)
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "${TOPOPT_CUDA_ARCH}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  set(TOPOPT_HAVE_CUDA ON)
else()
  message(WARNING "CUDA compiler not found: building the CPU library and CPU-only tests only.")
  set(TOPOPT_HAVE_CUDA OFF)
endif()

find_package(Eigen3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

# STEP import needs OpenCASCADE (vcpkg feature "step"); without it only STL is supported.
find_package(OpenCASCADE CONFIG QUIET)
if(OpenCASCADE_FOUND)
  message(STATUS "OpenCASCADE ${OpenCASCADE_VERSION} found: STEP import enabled")
else()
  message(WARNING "OpenCASCADE not found: building without STEP import.")
endif()

# Viewer dependencies; the app is skipped if they are missing.
find_package(glfw3 CONFIG QUIET)
find_package(glad CONFIG QUIET)
find_package(imgui CONFIG QUIET)

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3> $<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX _USE_MATH_DEFINES)
endif()

# ---- core (CPU) ----
file(GLOB CORE_SRC CONFIGURE_DEPENDS src/core/*.cpp src/core/*.h)
add_library(topopt_core STATIC ${CORE_SRC})
target_include_directories(topopt_core PUBLIC src)
target_link_libraries(topopt_core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
if(OpenCASCADE_FOUND)
  target_compile_definitions(topopt_core PUBLIC TOPOPT_HAVE_OCCT)
  target_include_directories(topopt_core PRIVATE ${OpenCASCADE_INCLUDE_DIR})
  # The STEP toolkit was renamed from TKSTEP to TKDESTEP in OCCT 7.8.
  if(TARGET TKDESTEP)
    set(TOPOPT_OCCT_STEP TKDESTEP)
  else()
    set(TOPOPT_OCCT_STEP TKSTEP)
  endif()
  target_link_libraries(topopt_core PUBLIC ${TOPOPT_OCCT_STEP} TKXSBase TKMesh TKTopAlgo TKBRep TKGeomBase TKG3d TKG2d TKMath TKernel)
endif()

# ---- sample geometry generator (needs OpenCASCADE) ----
if(OpenCASCADE_FOUND)
  add_executable(make_samples tools/make_samples.cpp)
  target_include_directories(make_samples PRIVATE ${OpenCASCADE_INCLUDE_DIR})
  target_link_libraries(make_samples PRIVATE topopt_core TKPrim TKBO)
endif()

enable_testing()
set(CPU_TESTS test_mma test_printed_mass test_hook test_voxelize test_step test_isosurface test_fill test_supports test_fingerprint test_pressure test_diagnose test_templates test_wall_thickness test_orientation test_warm_start test_volume_search test_export_quality)

if(TOPOPT_HAVE_CUDA)
  # ---- gpu (CUDA kernels + C++ drivers) ----
  file(GLOB GPU_SRC CONFIGURE_DEPENDS src/gpu/*.cpp src/gpu/*.cu src/gpu/*.h)
  add_library(topopt_gpu STATIC ${GPU_SRC})
  target_include_directories(topopt_gpu PUBLIC src)
  target_link_libraries(topopt_gpu PUBLIC topopt_core CUDA::cudart)
  # For the start-up check's message ("built for compute capability 7.5, 8.6, ...").
  # ',' instead of ';': a ';' would split the definition into several CMake list items.
  string(REPLACE ";" "," TOPOPT_CUDA_ARCH_COMMAS "${TOPOPT_CUDA_ARCH}")
  target_compile_definitions(topopt_gpu PRIVATE TOPOPT_CUDA_ARCH_LIST="${TOPOPT_CUDA_ARCH_COMMAS}")
  if(TOPOPT_DOUBLE)
    target_compile_definitions(topopt_gpu PUBLIC TOPOPT_DOUBLE)
  endif()

  # ---- CLI ----
  add_executable(topopt_cli src/cli/main.cpp)
  target_link_libraries(topopt_cli PRIVATE topopt_gpu)
endif()

# ---- desktop app ----
if(glfw3_FOUND AND glad_FOUND AND imgui_FOUND)
  file(GLOB APP_SRC CONFIGURE_DEPENDS src/app/*.cpp src/app/*.h)
  if(WIN32)
    list(APPEND APP_SRC src/app/app.rc)
  endif()
  # topopt_app: console program (scripted runs print to the terminal).
  # TopologyOptimizer: the same app as a windowed program, without a console window;
  # this is what package.ps1 installs and the shortcuts start.
  foreach(app topopt_app TopologyOptimizer)
    if(app STREQUAL "TopologyOptimizer")
      if(NOT WIN32)
        continue()
      endif()
      add_executable(${app} WIN32 ${APP_SRC})
      target_link_options(${app} PRIVATE /ENTRY:mainCRTStartup)
    else()
      add_executable(${app} ${APP_SRC})
    endif()
    target_link_libraries(${app} PRIVATE topopt_core glfw glad::glad imgui::imgui)
    if(TOPOPT_HAVE_CUDA)
      target_link_libraries(${app} PRIVATE topopt_gpu)
      target_compile_definitions(${app} PRIVATE TOPOPT_APP_GPU)
    endif()
  endforeach()
else()
  message(WARNING "glfw3 / glad / imgui not found: the desktop app is not built.")
endif()

# ---- tests ----
file(GLOB TEST_SRC CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(src ${TEST_SRC})
  get_filename_component(name ${src} NAME_WE)
  if(name STREQUAL "test_step" AND NOT OpenCASCADE_FOUND)
    continue()
  endif()
  list(FIND CPU_TESTS ${name} is_cpu)
  if(is_cpu GREATER -1)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE topopt_core)
  elseif(TOPOPT_HAVE_CUDA)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE topopt_gpu)
    if(name STREQUAL "test_gpu_check")
      # A test kernel built only for compute capability 7.5, which an 8.x or 12.x GPU cannot run.
      target_sources(${name} PRIVATE tests/gpu_check_probe75.cu)
      set_property(TARGET ${name} PROPERTY CUDA_ARCHITECTURES 75-real)
    endif()
  else()
    continue()
  endif()
  if(name STREQUAL "test_step")
    target_include_directories(${name} PRIVATE ${OpenCASCADE_INCLUDE_DIR})
    target_link_libraries(${name} PRIVATE TKPrim TKBO)
  endif()
  target_include_directories(${name} PRIVATE tests)
  target_compile_definitions(${name} PRIVATE TOPOPT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME ${name} COMMAND ${name})
endforeach()

# Diagnostics (not registered as tests)
add_executable(diag_isosurface tests/diag_isosurface.cpp)
target_link_libraries(diag_isosurface PRIVATE topopt_core)
target_include_directories(diag_isosurface PRIVATE src)

if(TOPOPT_HAVE_CUDA)
  add_executable(diag_stress_hole tests/diag_stress_hole.cpp)
  target_link_libraries(diag_stress_hole PRIVATE topopt_gpu)
  add_executable(diag_surface_variants tests/diag_surface_variants.cpp)
  target_link_libraries(diag_surface_variants PRIVATE topopt_gpu)
  add_executable(diag_smoother tests/diag_smoother.cpp)
  target_link_libraries(diag_smoother PRIVATE topopt_gpu)
  target_compile_definitions(diag_smoother PRIVATE TOPOPT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endif()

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

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3> $<$<COMPILE_LANGUAGE:CXX>:/EHsc> $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX _USE_MATH_DEFINES)
endif()

# ---- core (CPU) ----
file(GLOB CORE_SRC CONFIGURE_DEPENDS src/core/*.cpp src/core/*.h)
add_library(topopt_core STATIC ${CORE_SRC})
target_include_directories(topopt_core PUBLIC src)
target_link_libraries(topopt_core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)

enable_testing()
set(CPU_TESTS test_mma)

if(TOPOPT_HAVE_CUDA)
  # ---- gpu (CUDA kernels + C++ drivers) ----
  file(GLOB GPU_SRC CONFIGURE_DEPENDS src/gpu/*.cpp src/gpu/*.cu src/gpu/*.h)
  add_library(topopt_gpu STATIC ${GPU_SRC})
  target_include_directories(topopt_gpu PUBLIC src)
  target_link_libraries(topopt_gpu PUBLIC topopt_core CUDA::cudart)
  if(TOPOPT_DOUBLE)
    target_compile_definitions(topopt_gpu PUBLIC TOPOPT_DOUBLE)
  endif()

  # ---- CLI ----
  add_executable(topopt_cli src/cli/main.cpp)
  target_link_libraries(topopt_cli PRIVATE topopt_gpu)
endif()

# ---- tests ----
file(GLOB TEST_SRC CONFIGURE_DEPENDS tests/test_*.cpp)
foreach(src ${TEST_SRC})
  get_filename_component(name ${src} NAME_WE)
  list(FIND CPU_TESTS ${name} is_cpu)
  if(is_cpu GREATER -1)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE topopt_core)
  elseif(TOPOPT_HAVE_CUDA)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE topopt_gpu)
  else()
    continue()
  endif()
  target_include_directories(${name} PRIVATE tests)
  target_compile_definitions(${name} PRIVATE TOPOPT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  add_test(NAME ${name} COMMAND ${name})
endforeach()

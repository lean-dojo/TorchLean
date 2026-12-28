cmake_minimum_required(VERSION 3.22)
project(TorchLeanLibTorch LANGUAGES CXX)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR "TorchLean's LibTorch CUDA backend currently requires Linux.")
endif()
if(NOT EXISTS "${TORCHLEAN_LEAN_INCLUDE}/lean/lean.h")
  message(FATAL_ERROR "TORCHLEAN_LEAN_INCLUDE must name the pinned Lean include directory.")
endif()
if(NOT EXISTS "${TORCHLEAN_LIBTORCH_HOME}/share/cmake/Torch/TorchConfig.cmake")
  message(FATAL_ERROR "TORCHLEAN_LIBTORCH_HOME must contain share/cmake/Torch/TorchConfig.cmake.")
endif()
# `-K rocm=true`: a ROCm torch, with the HIP runtime and hipRTC under the bridge's own device calls
# (gpu.h, compiler.h) in place of the CUDA driver and NVRTC. Torch's configuration then needs a ROCm
# installation for its CMake packages and headers (ROCM_PATH) and PYTORCH_ROCM_ARCH.
option(TORCHLEAN_ROCM "Build the bridge for a ROCm torch" OFF)

# Use the selected SDK exclusively. Torch's exported targets carry its ABI flags and dependencies.
set(Torch_DIR "${TORCHLEAN_LIBTORCH_HOME}/share/cmake/Torch")
set(Caffe2_DIR "${TORCHLEAN_LIBTORCH_HOME}/share/cmake/Caffe2")
list(PREPEND CMAKE_PREFIX_PATH "${TORCHLEAN_LIBTORCH_HOME}")
find_package(Torch REQUIRED CONFIG PATHS "${Torch_DIR}" NO_DEFAULT_PATH)
if(TORCHLEAN_ROCM)
  if(NOT TARGET torch_hip)
    message(FATAL_ERROR "rocm=true requires a ROCm-enabled LibTorch SDK (torch_hip is missing).")
  endif()
  find_package(hip REQUIRED CONFIG)
  find_package(hiprtc REQUIRED CONFIG)
  set(torchlean_gpu_definition USE_ROCM)
  set(torchlean_runtime_compiler hiprtc.cpp)
else()
  find_package(CUDAToolkit REQUIRED)
  if(NOT TARGET torch_cuda)
    message(FATAL_ERROR "cuda=true requires a CUDA-enabled LibTorch SDK (torch_cuda is missing).")
  endif()
  set(torchlean_gpu_definition USE_CUDA)
  set(torchlean_runtime_compiler nvrtc.cpp)
endif()

# A ROCm wheel bundles the ROCm libraries in torch/lib under unversioned names, which torch's own
# libraries need, while their sonames are versioned (libamdhip64.so is libamdhip64.so.7). A link
# records the soname, which no file of torch/lib has, and the ROCm installation's copy would be a
# second HIP runtime in the process. So the bridge links the wheel's HIP runtime and hipRTC, and
# `rocm-sonames` beside it holds a link by each soname to the wheel's file, the linker's search
# path for the libraries that the wheel's need by soname. scripts/libtorch_build.py then renames
# each dependency of the bridge that a link names to the file the link reaches, so the loader maps
# every library of the wheel from torch/lib, beside which rocBLAS, hipBLASLt and MIOpen look for
# their kernels and the libraries look for the ones they need. Some of those (hipRTC needs comgr as
# libamd_comgr.so.3) have only the soname: the bridge also needs each library that one of the
# wheel's needs by soname, so that the loader has mapped all of them, by their files' names, before
# it looks for a library's dependencies. Torch's targets name the ROCm installation's libraries,
# hipBLASLt and the rest, which can be of another ROCm release than the wheel's: every imported
# library that the wheel also bundles links the wheel's file, so that each library the link reads
# finds the symbols it needs in the libraries beside it.
set(torchlean_rocm_sonames "")
if(TORCHLEAN_ROCM AND EXISTS "${TORCHLEAN_LIBTORCH_HOME}/lib/libamdhip64.so")
  set(torchlean_rocm_sonames "${TORCHLEAN_OUTPUT_DIR}/rocm-sonames")
  file(REMOVE_RECURSE "${torchlean_rocm_sonames}")
  file(MAKE_DIRECTORY "${torchlean_rocm_sonames}")
  file(GLOB torchlean_wheel_libraries "${TORCHLEAN_LIBTORCH_HOME}/lib/lib*.so")
  set(torchlean_wheel_needs "")
  foreach(library IN LISTS torchlean_wheel_libraries)
    execute_process(COMMAND "${CMAKE_OBJDUMP}" -p "${library}" OUTPUT_VARIABLE headers
      RESULT_VARIABLE status ERROR_QUIET)
    if(NOT status EQUAL 0)
      continue()
    endif()
    string(REGEX MATCHALL "NEEDED +[^ \n]+" needs "${headers}")
    list(TRANSFORM needs REPLACE "^NEEDED +" "")
    list(APPEND torchlean_wheel_needs ${needs})
    if(headers MATCHES "SONAME +([^ \n]+)")
      set(soname "${CMAKE_MATCH_1}")
      get_filename_component(directory "${library}" DIRECTORY)
      if(NOT EXISTS "${directory}/${soname}")
        file(CREATE_LINK "${library}" "${torchlean_rocm_sonames}/${soname}" SYMBOLIC)
        set(torchlean_wheel_file_${soname} "${library}")
      endif()
    endif()
  endforeach()
  # The libraries that one of the wheel's needs by soname.
  set(torchlean_rocm_providers "")
  list(REMOVE_DUPLICATES torchlean_wheel_needs)
  foreach(soname IN LISTS torchlean_wheel_needs)
    if(DEFINED torchlean_wheel_file_${soname})
      list(APPEND torchlean_rocm_providers "${torchlean_wheel_file_${soname}}")
    endif()
  endforeach()
  get_property(torchlean_imported_targets DIRECTORY PROPERTY IMPORTED_TARGETS)
  foreach(target IN LISTS torchlean_imported_targets)
    get_target_property(type ${target} TYPE)
    if(NOT type MATCHES "^(SHARED|UNKNOWN)_LIBRARY$")
      continue()
    endif()
    set(properties IMPORTED_LOCATION)
    get_target_property(configurations ${target} IMPORTED_CONFIGURATIONS)
    foreach(configuration IN LISTS configurations)
      list(APPEND properties IMPORTED_LOCATION_${configuration})
    endforeach()
    foreach(property IN LISTS properties)
      get_target_property(location ${target} ${property})
      if(location)
        get_filename_component(name "${location}" NAME)
        string(REGEX REPLACE "\\.so(\\.[0-9.]+)?$" ".so" name "${name}")
        if(EXISTS "${TORCHLEAN_LIBTORCH_HOME}/lib/${name}")
          set_target_properties(${target} PROPERTIES ${property}
            "${TORCHLEAN_LIBTORCH_HOME}/lib/${name}")
        endif()
      endif()
    endforeach()
  endforeach()
endif()

get_target_property(torch_cxx_standard torch CXX_STANDARD)
# Require C++20 or a stricter standard advertised by the selected SDK.
if(NOT torch_cxx_standard OR torch_cxx_standard LESS 20)
  set(torch_cxx_standard 20)
endif()
get_target_property(torch_compile_features torch INTERFACE_COMPILE_FEATURES)
get_target_property(torch_compile_options torch INTERFACE_COMPILE_OPTIONS)
get_target_property(torch_compile_definitions torch INTERFACE_COMPILE_DEFINITIONS)
foreach(feature IN LISTS torch_compile_features)
  if(feature MATCHES "^cxx_std_([0-9]+)$" AND CMAKE_MATCH_1 GREATER torch_cxx_standard)
    set(torch_cxx_standard "${CMAKE_MATCH_1}")
  endif()
endforeach()
set(CMAKE_CXX_STANDARD "${torch_cxx_standard}")
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(torch_sdk_version "${Torch_VERSION}")
foreach(include_dir IN LISTS TORCH_INCLUDE_DIRS)
  if(EXISTS "${include_dir}/torch/version.h")
    file(STRINGS "${include_dir}/torch/version.h" version_line
      REGEX "^#define TORCH_VERSION \"")
    if(version_line)
      string(REGEX REPLACE "^#define TORCH_VERSION \"([^\"]+)\".*" "\\1"
        torch_sdk_version "${version_line}")
    endif()
  endif()
endforeach()
# Every source but unstable.cpp (torchlean_stable_sources below) calls torch only through the
# LibTorch Stable ABI of torch 2.13 (TORCH_TARGET_VERSION is TORCH_VERSION_2_13_0), so their calls
# also run with later releases. unstable.cpp holds what that ABI cannot express, and docs/TRUST_BOUNDARIES.md
# lists both.
if(torch_sdk_version VERSION_LESS 2.13)
  message(FATAL_ERROR "The LibTorch bridge needs torch 2.13 or later, not ${torch_sdk_version}.")
endif()

# Keep the compile/link probe in this project. A try_compile scratch project cannot reliably
# re-export SDK alias targets (the NVIDIA SDK's torch_cpu_library uses protobuf::libprotobuf).
# This executable is built as a dependency of the backend and is never run.
set(torchlean_sdk_link_check [=[
  #include <ATen/ATen.h>
  #include <c10/cuda/CUDAFunctions.h>
  #include <torch/version.h>
  #include <string>
  int main() {
    const c10::Device device(std::string("cpu"));
    auto tensor = at::zeros({1}, at::TensorOptions().device(device));
    return tensor.numel() == 1 && c10::cuda::device_count() >= 0 ? 0 : 1;
  }
]=])
if(TORCHLEAN_ROCM)
  # A ROCm torch keeps the names of `c10::cuda` in its HIP headers.
  string(REPLACE "c10/cuda/CUDAFunctions.h" "c10/hip/HIPFunctions.h" torchlean_sdk_link_check
    "${torchlean_sdk_link_check}")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sdk_link_check.cpp" "${torchlean_sdk_link_check}")
add_executable(torchlean_sdk_link_check EXCLUDE_FROM_ALL
  "${CMAKE_CURRENT_BINARY_DIR}/sdk_link_check.cpp")
target_link_libraries(torchlean_sdk_link_check PRIVATE ${TORCH_LIBRARIES})
separate_arguments(torch_sdk_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(torchlean_sdk_link_check PRIVATE ${torch_sdk_cxx_flags})
target_link_options(torchlean_sdk_link_check PRIVATE "LINKER:--disable-new-dtags")
if(torchlean_rocm_sonames)
  target_link_options(torchlean_sdk_link_check PRIVATE
    "LINKER:-rpath-link,${torchlean_rocm_sonames}")
endif()

set(torchlean_stable_sources
  buffer.cpp
  controls.cpp
  kernels.cpp
  torchlean.cpp
  matmul.cpp
  exact.cpp
  losses.cpp
  mx.cpp
  conv_pool.cpp
  tree.cpp
  replay.cpp
  replay_capture.cpp
  replay_launch.cpp
  ${torchlean_runtime_compiler}
)
add_library(torchlean_libtorch SHARED
  ${torchlean_stable_sources}
  unstable.cpp
)
# USE_CUDA declares the CUDA shims (device guards and streams), and USE_ROCM the same shims in a
# ROCm torch.
set_source_files_properties(${torchlean_stable_sources} PROPERTIES
  COMPILE_DEFINITIONS "TORCH_TARGET_VERSION=0x020d000000000000;${torchlean_gpu_definition}")
add_dependencies(torchlean_libtorch torchlean_sdk_link_check)
target_compile_definitions(torchlean_libtorch PRIVATE TORCHLEAN_LIBTORCH)
if(TORCHLEAN_ROCM)
  target_compile_definitions(torchlean_libtorch PRIVATE TORCHLEAN_ROCM)
endif()
target_compile_options(torchlean_libtorch PRIVATE ${torch_sdk_cxx_flags})
target_include_directories(torchlean_libtorch PRIVATE
  "${TORCHLEAN_LEAN_INCLUDE}"
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
if(TORCHLEAN_ROCM)
  target_link_libraries(torchlean_libtorch PRIVATE hip::amdhip64 hiprtc::hiprtc ${TORCH_LIBRARIES})
  if(torchlean_rocm_providers)
    # Needed whether or not the bridge calls them, past --as-needed.
    set(CMAKE_LINK_LIBRARY_USING_torchlean_needed
      "LINKER:--push-state,--no-as-needed" "<LINK_ITEM>" "LINKER:--pop-state")
    set(CMAKE_LINK_LIBRARY_USING_torchlean_needed_SUPPORTED TRUE)
    target_link_libraries(torchlean_libtorch PRIVATE
      "$<LINK_LIBRARY:torchlean_needed,${torchlean_rocm_providers}>")
  endif()
else()
  target_link_libraries(torchlean_libtorch PRIVATE ${TORCH_LIBRARIES}
    CUDA::nvrtc CUDA::cuda_driver)
endif()
set_target_properties(torchlean_libtorch PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  LIBRARY_OUTPUT_DIRECTORY "${TORCHLEAN_OUTPUT_DIR}"
  # Lake links this private library by absolute path. Omitting SONAME retains that path in
  # the executable, including for downstream packages whose build directory differs.
  NO_SONAME ON
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH_USE_LINK_PATH ON
)
if(torchlean_rocm_sonames)
  target_link_options(torchlean_libtorch PRIVATE "LINKER:-rpath-link,${torchlean_rocm_sonames}")
endif()
# RUNPATH, not RPATH, so LD_LIBRARY_PATH can select another torch runtime for the built library.
# A RUNPATH serves only the bridge's own dependencies, so each SDK library must find its own,
# libc10 among them, through its own search path, as pip torch's do with `$ORIGIN`, or through
# LD_LIBRARY_PATH or ldconfig (scripts/README.md). The bridge calls no CUDA runtime function, and
# --as-needed keeps libcudart, which torch's targets add, out of its dependencies: the torch runtime
# loads its own. -z now binds every import at load, so a torch runtime that lacks a function of
# docs/TRUST_BOUNDARIES.md fails to load, naming the function.
target_link_options(torchlean_libtorch PRIVATE "LINKER:--enable-new-dtags" "LINKER:--as-needed"
  "LINKER:-z,now")

file(WRITE "${CMAKE_BINARY_DIR}/sdk.txt"
  "Torch_VERSION=${torch_sdk_version}
Torch_DIR=${Torch_DIR}
TORCH_CXX_FLAGS=${TORCH_CXX_FLAGS}
TORCH_COMPILE_FEATURES=${torch_compile_features}
TORCH_COMPILE_OPTIONS=${torch_compile_options}
TORCH_COMPILE_DEFINITIONS=${torch_compile_definitions}
TORCH_LIBRARIES=${TORCH_LIBRARIES}
TORCHLEAN_ROCM=${TORCHLEAN_ROCM}
CXX_STANDARD=${CMAKE_CXX_STANDARD}
CXX_COMPILER=${CMAKE_CXX_COMPILER}
CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}
CXX_COMPILER_VERSION=${CMAKE_CXX_COMPILER_VERSION}
")
message(STATUS "TorchLean: LibTorch ${torch_sdk_version}, C++${CMAKE_CXX_STANDARD}")
message(STATUS "TorchLean SDK flags: ${TORCH_CXX_FLAGS}; ${torch_compile_options}")

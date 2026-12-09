cmake_minimum_required(VERSION 3.22)
project(TorchLeanDownstreamReplay LANGUAGES CXX)

# Configure against the torch package or SDK the backend was built with and the backend's Lean
# toolchain. The library is built as a downstream package builds its native exports: from the
# bridge's public header and the Stable ABI, linked against the production backend.
foreach(required TORCHLEAN_LIBTORCH_HOME TORCHLEAN_LEAN_PREFIX TORCHLEAN_BACKEND_LIBRARY)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "${required} is required; see README.md")
  endif()
endforeach()
if(NOT EXISTS "${TORCHLEAN_BACKEND_LIBRARY}")
  message(FATAL_ERROR "Build the production backend before configuring this check.")
endif()
if(NOT EXISTS "${TORCHLEAN_LEAN_PREFIX}/include/lean/lean.h")
  message(FATAL_ERROR "TORCHLEAN_LEAN_PREFIX must contain include/lean/lean.h.")
endif()

set(Torch_DIR "${TORCHLEAN_LIBTORCH_HOME}/share/cmake/Torch")
set(Caffe2_DIR "${TORCHLEAN_LIBTORCH_HOME}/share/cmake/Caffe2")
list(PREPEND CMAKE_PREFIX_PATH "${TORCHLEAN_LIBTORCH_HOME}")
find_package(Torch REQUIRED CONFIG PATHS "${Torch_DIR}" NO_DEFAULT_PATH)
find_package(CUDAToolkit REQUIRED)
if(NOT TARGET torch_cuda)
  message(FATAL_ERROR "This check requires the CUDA-enabled SDK.")
endif()
find_library(LEAN_RUNTIME NAMES leanshared
  PATHS "${TORCHLEAN_LEAN_PREFIX}/lib/lean" NO_DEFAULT_PATH REQUIRED)

get_target_property(CMAKE_CXX_STANDARD torch CXX_STANDARD)
if(NOT CMAKE_CXX_STANDARD OR CMAKE_CXX_STANDARD LESS 20)
  set(CMAKE_CXX_STANDARD 20)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
separate_arguments(torch_sdk_cxx_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")

# The downstream library: one source, the Stable ABI of torch 2.13 as the bridge's own sources,
# and `--no-undefined`, so that a name the bridge does not export fails the link.
add_library(torchlean_downstream SHARED downstream.cpp)
target_compile_definitions(torchlean_downstream PRIVATE
  TORCHLEAN_LIBTORCH USE_CUDA TORCH_TARGET_VERSION=0x020d000000000000)
target_compile_options(torchlean_downstream PRIVATE ${torch_sdk_cxx_flags})
target_include_directories(torchlean_downstream PRIVATE
  "${TORCHLEAN_LEAN_PREFIX}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../..")
target_link_libraries(torchlean_downstream PRIVATE
  "${TORCHLEAN_BACKEND_LIBRARY}" ${TORCH_LIBRARIES} "${LEAN_RUNTIME}")
target_link_options(torchlean_downstream PRIVATE "LINKER:--no-undefined")

# The check, which drives the library's exports through the backend's replay ABI.
add_executable(torchlean_downstream_replay replay.cpp)
target_compile_definitions(torchlean_downstream_replay PRIVATE
  TORCHLEAN_LIBTORCH USE_CUDA TORCH_TARGET_VERSION=0x020d000000000000)
target_compile_options(torchlean_downstream_replay PRIVATE ${torch_sdk_cxx_flags})
target_include_directories(torchlean_downstream_replay PRIVATE
  "${TORCHLEAN_LEAN_PREFIX}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../..")
# Lean's shared runtime also exports _Unwind_* symbols. Select the host unwinder first, as the
# elementwise regression does, so exceptions reach C++ catches.
target_link_libraries(torchlean_downstream_replay PRIVATE
  "-Wl,--push-state,--no-as-needed" gcc_s "-Wl,--pop-state"
  torchlean_downstream "${TORCHLEAN_BACKEND_LIBRARY}" ${TORCH_LIBRARIES} "${LEAN_RUNTIME}")
target_link_options(torchlean_downstream_replay PRIVATE "LINKER:--disable-new-dtags")
get_filename_component(backend_directory "${TORCHLEAN_BACKEND_LIBRARY}" DIRECTORY)
set_target_properties(torchlean_downstream torchlean_downstream_replay PROPERTIES
  BUILD_RPATH
  "${backend_directory};${TORCHLEAN_LIBTORCH_HOME}/lib;${TORCHLEAN_LEAN_PREFIX}/lib/lean")

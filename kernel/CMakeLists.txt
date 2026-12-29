cmake_minimum_required(VERSION 3.18)
project(sottek_hearing_model_kernel LANGUAGES CXX)

# On 64-bit ARM, NumPy and SciPy are compiled with fused multiply-add. The kernel
# would not give the same last digits, and would not be used.
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  message(FATAL_ERROR "The kernel is only available for 64-bit x86 processors. "
                      "sottek-hearing-model works without it.")
endif()

if(MSVC)
  set(options /O2 /fp:precise)
  set(avx2 /arch:AVX2)
else()
  # The rounding must be the same as in NumPy and SciPy: no fused multiply-add
  set(options -O3 -ffp-contract=off)
  set(avx2 -mavx2)
endif()

function(add_kernel name)
  add_library(${name} MODULE src/shm_kernel.cc)
  set_target_properties(${name} PROPERTIES
    PREFIX ""
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  target_compile_options(${name} PRIVATE ${options} ${ARGN})
  install(TARGETS ${name} DESTINATION sottek_hearing_model_kernel)
endfunction()

add_kernel(shm_kernel)
# (selected at run time, if the processor supports it)
add_kernel(shm_kernel_avx2 ${avx2})

cmake_minimum_required(VERSION 3.16)
project(cdbn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Asegurar modo Release por defecto tanto en generadores single-config (Ninja/Make)
# como multi-config (Visual Studio en Windows)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
elseif(CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_CONFIGURATION_TYPES "Release" CACHE STRING "Build configurations" FORCE)
endif()

# Librería header-only principal
add_library(cdbn INTERFACE)
target_include_directories(cdbn INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    target_link_libraries(cdbn INTERFACE OpenMP::OpenMP_CXX)
endif()

if(MSVC)
    target_compile_options(cdbn INTERFACE $<$<CONFIG:Release>:/O2 /Oi /Ot /arch:AVX2>)
else()
    target_compile_options(cdbn INTERFACE $<$<CONFIG:Release>:-O3 -march=native>)
endif()

# Pruebas y benchmarks en C++ puro
enable_testing()

add_executable(test_polya_gamma tests/test_polya_gamma.cpp)
target_link_libraries(test_polya_gamma PRIVATE cdbn)

add_executable(bench_polya_gamma tests/bench_polya_gamma.cpp)
target_link_libraries(bench_polya_gamma PRIVATE cdbn)

if(MSVC)
    target_compile_options(test_polya_gamma PRIVATE /W4)
    target_compile_options(bench_polya_gamma PRIVATE /W4)
else()
    target_compile_options(test_polya_gamma PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(bench_polya_gamma PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_test(NAME PolyaGammaTest COMMAND test_polya_gamma)

# Bindings de Python
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(_core bindings/cdbn_bindings.cpp)
    target_link_libraries(_core PRIVATE cdbn)
    install(TARGETS _core DESTINATION countdynamicblocknetworks)
endif()
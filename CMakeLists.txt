cmake_minimum_required(VERSION 3.16)

project(ArchonSim
    VERSION 1.0
    DESCRIPTION "Agent-based Plan Learning Simulation"
    LANGUAGES CXX
)

# ---------- C++ Standard ----------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------- Compiler Warnings ----------
if (MSVC)
    add_compile_options(/W4 /permissive-)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -Wconversion)
endif()

# ---------- Create Executable ----------
add_executable(archon_sim
    examples/main.cpp

    # Basis
    basis/basis.cpp
    basis/polynomial_basis.cpp
    basis/fourier_basis.cpp

    # Model
    model/model.cpp
    model/model_state.cpp

    # Agent
    agent/agent.cpp
)

# ---------- Include Directories ----------
target_include_directories(archon_sim PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ---------- Optional: Enable Release Optimization ----------
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

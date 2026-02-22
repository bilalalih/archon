cmake_minimum_required(VERSION 3.16)

project(archon
    VERSION 1.0
    DESCRIPTION "Executable world agent with learnable plan selection"
    LANGUAGES CXX
)

# -----------------------------
# C++ Standard
# -----------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# -----------------------------
# Build type default
# -----------------------------
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# -----------------------------
# Compiler warnings
# -----------------------------
if (MSVC)
    add_compile_options(/W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# -----------------------------
# Collect sources
# -----------------------------
set(ARCHON_SOURCES
    basis/poly_feature_basis.cpp
    model/score_model.cpp
    model/trainer.cpp
    agent/plan_generators.cpp
    agent/agent.cpp
)

# -----------------------------
# Create executable
# -----------------------------
add_executable(archon_sim
    ${ARCHON_SOURCES}
    examples/main.cpp
)

# -----------------------------
# Include directories
# -----------------------------
target_include_directories(archon_sim
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# MSVC: apply /O2 only in Release config
if (MSVC)
  target_compile_options(archon_sim PRIVATE
    $<$<CONFIG:Release>:/O2>
  )
else()
  target_compile_options(archon_sim PRIVATE
    $<$<CONFIG:Release>:-O3>
  )
endif()

# -----------------------------
# Optional: Enable sanitizers (Debug only)
# -----------------------------
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    if (NOT MSVC)
        target_compile_options(archon_sim PRIVATE -fsanitize=address)
        target_link_options(archon_sim PRIVATE -fsanitize=address)
    endif()
endif()

# -----------------------------
# Print configuration summary
# -----------------------------
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")

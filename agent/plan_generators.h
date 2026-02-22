#pragma once
#include <vector>
#include <random>
#include "linalg/mat.h"

// Generates candidate plans near identity for N-D
struct PlanGenerators {
  // Generate a set of candidates:
  // - identity
  // - (optional) 2D rotations if dim==2
  // - random near-identity linear transforms
  static std::vector<Mat> generate(size_t dim,
                                   std::mt19937& rng,
                                   size_t num_random = 8,
                                   double eps = 0.05);
};

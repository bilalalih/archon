#include "plan_generators.h"
#include <cmath>

std::vector<Mat> PlanGenerators::generate(size_t dim,
                                         std::mt19937& rng,
                                         size_t num_random,
                                         double eps)
{
  std::vector<Mat> out;
  out.reserve(1 + num_random + 4);

  // Identity
  out.push_back(Mat::identity(dim));

  // 2D rotations (small set)
  if (dim == 2) {
    out.push_back(Mat::rotation2( 0.10));
    out.push_back(Mat::rotation2(-0.10));
    out.push_back(Mat::rotation2( 0.25));
    out.push_back(Mat::rotation2(-0.25));
  }

  std::normal_distribution<double> N(0.0, 1.0);

  // Random near-identity: P = I + eps * R
  for (size_t k = 0; k < num_random; ++k) {
    Mat P = Mat::identity(dim);
    for (size_t r = 0; r < dim; ++r) {
      for (size_t c = 0; c < dim; ++c) {
        P(r,c) += eps * N(rng);
      }
    }
    out.push_back(P);
  }

  return out;
}

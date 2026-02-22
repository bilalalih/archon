#include "plan_generators.h"
#include <cmath>
#include <random>

std::vector<Mat> PlanGenerators::generate(size_t dim,
                                         std::mt19937& rng,
                                         size_t num_random,
                                         double eps)
{
  std::vector<Mat> out;
  out.reserve(1 + 4 + num_random);

  // Identity
  out.push_back(Mat::identity(dim));

  // Small fixed 2D rotations
  if (dim == 2) {
    out.push_back(Mat::rotation2( 0.10));
    out.push_back(Mat::rotation2(-0.10));
    out.push_back(Mat::rotation2( 0.25));
    out.push_back(Mat::rotation2(-0.25));
  }

  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_int_distribution<size_t> U(0, dim - 1);

  // Optional mild scaling (set to 0.0 to disable)
  double scale_std = 0.0;
  // const double scale_std = 0.0;

  // Random norm-preserving plans via Givens rotations
  for (size_t k = 0; k < num_random; ++k) {
    Mat P = Mat::identity(dim);

    // Compose a few small plane-rotations
    const size_t num_givens = (dim <= 2) ? 1 : 3;

    for (size_t t = 0; t < num_givens; ++t) {
      size_t i = U(rng), j = U(rng);
      while (j == i) j = U(rng);

      const double theta = eps * N(rng);
      const double c = std::cos(theta);
      const double s = std::sin(theta);

      // Left-multiply rotation in (i,j) plane: update rows i and j
      for (size_t col = 0; col < dim; ++col) {
        const double Pi = P(i, col);
        const double Pj = P(j, col);
        P(i, col) = c * Pi - s * Pj;
        P(j, col) = s * Pi + c * Pj;
      }
    }

    // Tiny scaling (kept small; helps reach point goals)
    if (scale_std > 0.0) {
      const double s = 1.0 + scale_std * N(rng);
      for (size_t r = 0; r < dim; ++r)
        for (size_t c = 0; c < dim; ++c)
          P(r, c) *= s;
    }

    out.push_back(std::move(P));
  }

  return out;
}

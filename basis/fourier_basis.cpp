#include "fourier_basis.h"
#include <cmath>
#include <cassert>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

FourierBasis::FourierBasis(size_t num_terms, double period)
  : num_terms_(num_terms), period_(period) {}

size_t FourierBasis::feature_dim() const {
  return 1 + 2 * num_terms_;
}

void FourierBasis::features(double x, std::vector<double>& phi) const {
  assert(phi.size() == feature_dim());
  const double k = 2.0 * M_PI / period_;

  // ordering: [1, cos(1kx), sin(1kx), cos(2kx), sin(2kx), ...]
  phi[0] = 1.0;
  for (size_t n = 1; n <= num_terms_; ++n) {
    const double arg = k * static_cast<double>(n) * x;
    phi[2*n - 1] = std::cos(arg);
    phi[2*n]     = std::sin(arg);
  }
}

#include "polynomial_basis.h"
#include <cassert>

PolynomialBasis::PolynomialBasis(size_t degree) : degree_(degree) {}

size_t PolynomialBasis::feature_dim() const {
  return degree_ + 1;
}

void PolynomialBasis::features(double x, std::vector<double>& phi) const {
  assert(phi.size() == feature_dim());
  // phi = [1, x, x^2, ...]
  double p = 1.0;
  for (size_t i = 0; i <= degree_; ++i) {
    phi[i] = p;
    p *= x;
  }
}

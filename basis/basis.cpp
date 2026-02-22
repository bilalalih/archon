#include "basis.h"
#include <cassert>

std::vector<double> Basis::evaluate(
    const std::vector<double>& coeffs,
    const std::vector<double>& domain
) const {
  assert(coeffs.size() == feature_dim());

  std::vector<double> out;
  out.reserve(domain.size());

  std::vector<double> phi(feature_dim());

  for (double x : domain) {
    features(x, phi);
    double y = 0.0;
    for (size_t i = 0; i < coeffs.size(); ++i) y += coeffs[i] * phi[i];
    out.push_back(y);
  }
  return out;
}

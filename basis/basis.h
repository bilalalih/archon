#pragma once
#include <vector>
#include <cstddef>

class Basis {
public:
  virtual ~Basis() = default;

  // Number of features produced by this basis at a single x (scalar input)
  virtual size_t feature_dim() const = 0;

  // Fill phi with features for scalar input x. phi.size() must be feature_dim().
  virtual void features(double x, std::vector<double>& phi) const = 0;

  // Convenience: evaluate y(x) = dot(coeffs, phi(x)) for many x
  virtual std::vector<double> evaluate(
      const std::vector<double>& coeffs,
      const std::vector<double>& domain
  ) const;
};

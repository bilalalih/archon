#pragma once
#include "basis.h"

class PolynomialBasis final : public Basis {
public:
  explicit PolynomialBasis(size_t degree); // produces degree+1 features: 1, x, x^2, ...
  size_t feature_dim() const override;
  void features(double x, std::vector<double>& phi) const override;

private:
  size_t degree_;
};

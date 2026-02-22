#pragma once
#include "basis.h"

class FourierBasis final : public Basis {
public:
  // num_terms: number of (cos, sin) pairs; feature_dim = 1 + 2*num_terms
  FourierBasis(size_t num_terms, double period);

  size_t feature_dim() const override;
  void features(double x, std::vector<double>& phi) const override;

private:
  size_t num_terms_;
  double period_;
};

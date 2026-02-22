#pragma once
#include "feature_basis.h"
#include <cstddef>

class PolyFeatureBasis final : public FeatureBasis {
public:
  // text_bins: number of hashed buckets for text features
  // include_quadratic_state: adds x_i^2 terms
  PolyFeatureBasis(size_t text_bins = 64, bool include_quadratic_state = true);

  size_t feature_dim(size_t state_dim) const override;

  void features(const Vec& state,
                const Mat& plan,
                const KnowledgeTriple& K,
                std::vector<double>& phi) const override;

private:
  size_t text_bins_;
  bool quad_state_;

  void add_text_features(const std::string& s, std::vector<double>& phi, size_t offset) const;
};

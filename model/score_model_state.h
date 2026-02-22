#pragma once
#include <vector>
#include <cstddef>

struct ScoreModelState {
  size_t feat_dim = 0;
  std::vector<double> w; // length feat_dim

  ScoreModelState() = default;
  explicit ScoreModelState(size_t feat_dim_, double init = 0.0)
    : feat_dim(feat_dim_), w(feat_dim_, init) {}

  double& operator[](size_t i) { return w[i]; }
  double  operator[](size_t i) const { return w[i]; }
};

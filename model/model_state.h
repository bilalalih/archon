#pragma once
#include <vector>
#include <cstddef>

// Multi-output linear model weights:
//   y_hat[d] = dot(W[d], phi(x))
// W is stored row-major: W[d*feat_dim + k]
struct ModelState {
  size_t out_dim = 0;
  size_t feat_dim = 0;
  std::vector<double> W;

  ModelState() = default;
  ModelState(size_t out_dim_, size_t feat_dim_, double init = 0.0)
    : out_dim(out_dim_), feat_dim(feat_dim_), W(out_dim_*feat_dim_, init) {}

  double& w(size_t d, size_t k) { return W[d*feat_dim + k]; }
  double  w(size_t d, size_t k) const { return W[d*feat_dim + k]; }
};

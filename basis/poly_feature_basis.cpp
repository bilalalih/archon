#include "poly_feature_basis.h"
#include <cassert>
#include <sstream>
#include <functional>

PolyFeatureBasis::PolyFeatureBasis(size_t text_bins, bool include_quadratic_state)
  : text_bins_(text_bins), quad_state_(include_quadratic_state) {}

size_t PolyFeatureBasis::feature_dim(size_t state_dim) const {
  // Layout:
  // 1                  bias
  // state_dim          x_i
  // (quad_state ? state_dim : 0)  x_i^2
  // state_dim*state_dim plan entries (row-major)
  // text_bins_         hashed text from (past|current|future) combined
  const size_t quad = quad_state_ ? state_dim : 0;
  return 1 + state_dim + quad + (state_dim * state_dim) + text_bins_;
}

void PolyFeatureBasis::add_text_features(const std::string& s, std::vector<double>& phi, size_t offset) const {
  // simple token hashing; each token increments a bin
  std::istringstream iss(s);
  std::string tok;
  std::hash<std::string> H;
  while (iss >> tok) {
    const size_t idx = H(tok) % text_bins_;
    phi[offset + idx] += 1.0;
  }
}

void PolyFeatureBasis::features(const Vec& state,
                                const Mat& plan,
                                const KnowledgeTriple& K,
                                std::vector<double>& phi) const
{
  const size_t n = state.size();
  assert(plan.rows == n && plan.cols == n);
  assert(phi.size() == feature_dim(n));

  // zero
  for (auto& x : phi) x = 0.0;

  size_t off = 0;

  // bias
  phi[off++] = 1.0;

  // linear state
  for (size_t i = 0; i < n; ++i) phi[off++] = state[i];

  // quadratic state
  if (quad_state_) {
    for (size_t i = 0; i < n; ++i) phi[off++] = state[i] * state[i];
  }

  // plan entries
  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < n; ++c) {
      phi[off++] = plan(r,c);
    }
  }

  // text features
  const size_t text_off = off;
  if (K.past)    add_text_features(*K.past, phi, text_off);
  if (K.current) add_text_features(*K.current, phi, text_off);
  if (K.future)  add_text_features(*K.future, phi, text_off);
}

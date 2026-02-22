#include "score_model.h"
#include <cassert>

double ScoreModel::score(const Vec& s, const Mat& P, const KnowledgeTriple& K) const {
  assert(basis && state);
  const size_t fd = basis->feature_dim(s.size());
  assert(state->feat_dim == fd);

  std::vector<double> phi(fd);
  basis->features(s, P, K, phi);

  double out = 0.0;
  for (size_t i = 0; i < fd; ++i) out += state->w[i] * phi[i];
  return out;
}

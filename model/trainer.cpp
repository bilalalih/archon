#include "trainer.h"
#include <cassert>

void sgd_score_step(ScoreModelState& W,
                    const FeatureBasis& basis,
                    const Vec& s,
                    const Mat& P,
                    const KnowledgeTriple& K,
                    double target_reward,
                    double lr)
{
  const size_t fd = basis.feature_dim(s.size());
  assert(W.feat_dim == fd);

  std::vector<double> phi(fd);
  basis.features(s, P, K, phi);

  double pred = 0.0;
  for (size_t i = 0; i < fd; ++i) pred += W.w[i] * phi[i];

  const double err = (pred - target_reward); // MSE
  for (size_t i = 0; i < fd; ++i) {
    W.w[i] -= lr * 2.0 * err * phi[i];
  }
}

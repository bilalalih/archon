#pragma once
#include <memory>
#include <vector>
#include "basis/feature_basis.h"
#include "score_model_state.h"

struct ScoreModel {
  std::shared_ptr<const FeatureBasis> basis;         // sharable
  std::shared_ptr<ScoreModelState> state;            // sharable snapshot => community

  // Compute score for (state, plan, knowledge)
  double score(const Vec& s, const Mat& P, const KnowledgeTriple& K) const;
};

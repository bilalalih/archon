#pragma once
#include "score_model_state.h"
#include "basis/feature_basis.h"
#include "linalg/vec.h"
#include "linalg/mat.h"

void sgd_score_step(ScoreModelState& W,
                    const FeatureBasis& basis,
                    const Vec& s,
                    const Mat& P,
                    const KnowledgeTriple& K,
                    double target_reward,
                    double lr);

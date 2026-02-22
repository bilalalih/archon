#pragma once
#include <vector>
#include <cstddef>
#include <string>
#include "linalg/vec.h"
#include "linalg/mat.h"

struct KnowledgeTriple {
  const std::string* past = nullptr;
  const std::string* current = nullptr;
  const std::string* future = nullptr;
};

class FeatureBasis {
public:
  virtual ~FeatureBasis() = default;

  virtual size_t feature_dim(size_t state_dim) const = 0;

  // Fill phi with features for scoring: phi.size() == feature_dim(state_dim)
  virtual void features(const Vec& state,
                        const Mat& plan,
                        const KnowledgeTriple& K,
                        std::vector<double>& phi) const = 0;
};

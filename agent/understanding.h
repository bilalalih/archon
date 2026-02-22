#pragma once
#include <vector>
#include "archon/linalg/mat.h"

struct Understanding {
  // History of plans (each action appends a plan)
  std::vector<Mat> plan_history;

  void append(const Mat& P) {
    plan_history.push_back(P);
  }

  // Take last K plans (or fewer)
  std::vector<const Mat*> last_k(size_t K) const {
    std::vector<const Mat*> out;
    if (plan_history.empty()) return out;

    const size_t n = plan_history.size();
    const size_t start = (n > K) ? (n - K) : 0;
    out.reserve(n - start);
    for (size_t i = start; i < n; ++i) out.push_back(&plan_history[i]);
    return out;
  }
};

#include "agent.h"
#include <limits>
#include <cassert>

std::vector<Mat> Agent::candidates() const {
  std::vector<Mat> out;

  // history candidates
  const auto hist = understanding.last_k(history_window);
  out.reserve(hist.size() + 1 + gen_random + 4);

  for (const Mat* P : hist) out.push_back(*P);

  // generated candidates (new plans)
  // (note: generation needs rng; we generate in act() to keep const correctness)
  return out;
}

Mat Agent::select_plan(const std::vector<Mat>& cands) const {
  assert(model.basis && model.state);

  double best = -std::numeric_limits<double>::infinity();
  size_t best_i = 0;

  const KnowledgeTriple k = K();

  for (size_t i = 0; i < cands.size(); ++i) {
    const Mat& P = cands[i];
    if (P.rows != state.size() || P.cols != state.size()) continue;

    const double s = model.score(state, P, k);
    if (s > best) {
      best = s;
      best_i = i;
    }
  }

  return cands[best_i];
}

bool Agent::act() {
  pull_snapshot_if_needed();

  // Build candidates: history + freshly generated
  std::vector<Mat> cands;

// history (FILTERED)
  {
    const auto hist = understanding.last_k(history_window);
    cands.reserve(hist.size() + 1 + gen_random + 4);

    for (const Mat* P : hist) {
      Vec candidate = (*P) * state;
      const double growth = candidate.norm() / (state.norm() + 1e-12);
      if (growth < 1.02) {
        cands.push_back(*P);
      }
    }
  }

  // generators
  {
    auto gen = PlanGenerators::generate(state.size(), rng, gen_random, gen_eps);
    for (auto& P : gen) {
      Vec candidate = P * state;
      const double growth = candidate.norm() / (state.norm() + 1e-12);

      // keep only "safe" plans
      if (growth < 1.02) { // allow up to +2%
        cands.push_back(std::move(P));
      }
    }
  }

  // if empty (shouldn't happen), add identity
  if (cands.empty()) cands.push_back(Mat::identity(state.size()));

  // Select best by learned score
  Mat Pstar = select_plan(cands);

  // Execute
  Vec prev = state;
  Vec next = Pstar * state;

  // Append chosen plan to understanding
  understanding.append(Pstar);

  // Compute reward and update scorer on chosen (state, plan)
  const double r = reward(prev, next);

  // learning step
  sgd_score_step(*model.state, *model.basis, prev, Pstar, K(), r, lr);

  // Update state
  state = next;

  ++steps;
  publish_snapshot_if_needed();
  return true;
}

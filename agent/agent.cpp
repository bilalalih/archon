#include "agent.h"
#include <limits>
#include <cassert>

static double neg_sq_dist(const Vec& a, const Vec& b) {
  Vec d = a - b;
  return -d.norm2();
}

Mat Agent::choose_plan() const {
  // If no history, fall back to identity of correct dimension
  if (understanding.plan_history.empty()) {
    return Mat::identity(state.size());
  }

  // Candidate plans: last K
  const auto candidates = understanding.last_k(plan_window);

  double best_score = -std::numeric_limits<double>::infinity();
  const Mat* best = candidates.front();

  for (const Mat* P : candidates) {
    // dimension checks
    if (P->rows != state.size() || P->cols != state.size()) continue;

    Vec next = (*P) * state;

    // score: closer to goal is better
    double score = neg_sq_dist(next, goal);

    // bias can scale the score (simple use)
    score *= bias;

    if (score > best_score) {
      best_score = score;
      best = P;
    }
  }

  return *best;
}

void Agent::pull_snapshot_if_needed() {
  if (!community) return;
  if (steps % snapshot_pull_every != 0) return;
  if (!community->published_state) return;

  // Snapshot pull: replace local state with published snapshot
  model.state = community->published_state;
}

bool Agent::act() {
  if (!life) return false;

  pull_snapshot_if_needed();

  // Choose a plan from understanding history
  Mat P = choose_plan();

  // Apply: next = P * state
  Vec next = P * state;

  // Append plan to history (each action appends a Mat plan)
  understanding.append(P);

  // Record episode for learning: x_scalar from state, y is next_state
  const double x_scalar = project_state_scalar();
  xs.push_back(x_scalar);
  ys.push_back(next);

  // Commit new state
  state = next;

  ++steps;
  return true;
}

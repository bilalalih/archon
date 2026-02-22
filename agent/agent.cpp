#include "agent.h"
#include <random>
#include <cmath>
#include <limits>
#include <cassert>
#include <algorithm>

static Vec safe_normalized(const Vec& x, double eps = 1e-12) {
  return (x.norm() > eps) ? x.normalized() : x;
}

std::vector<Mat> Agent::candidates() const {
  std::vector<Mat> out;
  const auto hist = understanding.last_k(history_window);
  out.reserve(hist.size() + 1 + gen_random + 4);
  for (const Mat* P : hist) out.push_back(*P);
  return out;
}

Mat Agent::select_plan(const std::vector<Mat>& cands) {
  assert(model.basis && model.state);
  assert(!cands.empty());

  // Decaying epsilon-greedy exploration (once per selection)
  const double eps0 = 0.05;
  const double eps_min = 0.0;
  const double tau = 200.0;
  double eps = eps_min + (eps0 - eps_min) * std::exp(-static_cast<double>(steps) / tau);

  Vec n = safe_normalized(state);
  Vec g = safe_normalized(goal);
  const double cur_cos = n.dot(g);

  // Recovery mode: if pointing away, force more exploration so we can escape.
  if (cur_cos < 0.0) {
    eps = std::max(eps, 0.25); // 25% exploration until back in correct hemisphere
  }

  // Lock-in only when reasonably aligned
  if (cur_cos < 0.75) {
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    if (U01(rng) < eps) {
      std::uniform_int_distribution<size_t> Ui(0, cands.size() - 1);
      return cands[Ui(rng)];
    }
  }

  // Greedy argmax by learned score
  const KnowledgeTriple k = K();

  double best = -std::numeric_limits<double>::infinity();
  bool found = false;
  size_t best_i = 0;

  for (size_t i = 0; i < cands.size(); ++i) {
    const Mat& P = cands[i];
    if (P.rows != state.size() || P.cols != state.size()) continue;

    const double s = model.score(state, P, k);
    if (!found || s > best) {
      best = s;
      best_i = i;
      found = true;
    }
  }

  if (!found) return Mat::identity(state.size());
  return cands[best_i];
}

bool Agent::act() {
  pull_snapshot_if_needed();

  // Convergence gate: if we're already close, stop moving and stop training
  const double dist_prev = (state - goal).norm();
  if (dist_prev < 0.05) {
    ++steps;
    publish_snapshot_if_needed();
    return true;
  }

  std::vector<Mat> cands;

  // Precompute alignment at current state for directional safety filter
  Vec g = safe_normalized(goal);
  Vec nprev = safe_normalized(state);
  const double cos_prev = nprev.dot(g);

  // If we're pointing away, inject big recovery rotations (2D)
  if (state.size() == 2 && steps > 5 && cos_prev < 0.0) {
    cands.push_back(Mat::rotation2(+1.57079632679)); // +pi/2
    cands.push_back(Mat::rotation2(-1.57079632679)); // -pi/2
    cands.push_back(Mat::rotation2( 3.14159265359)); // pi
  }

  // history (FILTERED)
  {
    const auto hist = understanding.last_k(history_window);
    cands.reserve(hist.size() + 1 + gen_random + 4);

    for (const Mat* P : hist) {
      Vec candidate = (*P) * state;

      Vec ncand = safe_normalized(candidate);
      const double cos_next = ncand.dot(g);

      if (steps > 20) {
        if (cos_prev < 0.0) {
          // RECOVERY MODE: allow negative cos as long as it improves
          if (cos_next < cos_prev - 0.01) continue;
        } else {
          // NORMAL MODE
          if (cos_next < -0.1) continue;
          if (cos_next < cos_prev - 0.05) continue;
        }
      }

      const double denom = std::max(state.norm(), 1e-6);
      const double growth = candidate.norm() / denom;
      if (growth < 1.02) cands.push_back(*P);
    }
  }

  // generators (FILTERED)
  {
    auto gen = PlanGenerators::generate(state.size(), rng, gen_random, gen_eps);
    for (auto& P : gen) {
      Vec candidate = P * state;

      Vec ncand = safe_normalized(candidate);
      const double cos_next = ncand.dot(g);

      if (steps > 20) {
        if (cos_prev < 0.0) {
          // RECOVERY MODE
          if (cos_next < cos_prev - 0.01) continue;
        } else {
          // NORMAL MODE
          if (cos_next < -0.1) continue;
          if (cos_next < cos_prev - 0.05) continue;
        }
      }

      const double denom = std::max(state.norm(), 1e-6);
      const double growth = candidate.norm() / denom;
      if (growth < 1.02) cands.push_back(std::move(P));
    }
  }

  // If filters removed everything, keep at least identity
  if (cands.empty()) cands.push_back(Mat::identity(state.size()));

  // Select best plan
  Mat Pstar = select_plan(cands);

  // Execute
  Vec prev = state;
  Vec next = Pstar * state;

  // Append chosen plan
  understanding.append(Pstar);

  // Reward for chosen plan
  const double r = reward(prev, next);

  // Learning rate schedule
  double lr_t = lr;
  if (steps > 100) lr_t *= 0.3;
  if (steps > 200) lr_t *= 0.3;

  // Positive update
  sgd_score_step(*model.state, *model.basis, prev, Pstar, K(), r, lr_t);

  // Grounded contrastive update: train a different candidate on its own reward
  if (cands.size() >= 2) {
    std::uniform_int_distribution<size_t> Ui(0, cands.size() - 1);

    Mat Pneg = cands[Ui(rng)];
    for (int tries = 0; tries < 5; ++tries) {
      Vec neg_next = Pneg * prev;
      Vec pos_next = Pstar * prev;
      if ((neg_next - pos_next).norm() > 1e-12) break;
      Pneg = cands[Ui(rng)];
    }

    Vec neg_next = Pneg * prev;
    const double rneg = reward(prev, neg_next);
    sgd_score_step(*model.state, *model.basis, prev, Pneg, K(), rneg, lr_t);
  }

  // Commit state
  state = next;

  ++steps;
  publish_snapshot_if_needed();
  return true;
}

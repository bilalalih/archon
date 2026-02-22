#pragma once
#include <memory>
#include <string>
#include <vector>
#include <random>
#include "linalg/vec.h"
#include "linalg/mat.h"
#include "model/score_model.h"
#include "model/trainer.h"
#include "understanding.h"
#include "plan_generators.h"

struct Community {
  std::shared_ptr<ScoreModelState> published_state;

  void publish_snapshot(const std::shared_ptr<ScoreModelState>& snap) {
    published_state = snap;
  }
};

struct Agent {
  // knowledge
  std::string past_knowledge;
  std::string current_knowledge;
  std::string future_knowledge;

  // state
  Vec state;
  Vec goal;
  Vec awareness;

  // memory
  Understanding understanding;

  // model
  ScoreModel model;

  // community (optional)
  std::shared_ptr<Community> community;

  // selection/training parameters
  size_t history_window = 64;
  size_t gen_random = 8;
  double gen_eps = 0.05;

  double lr = 1e-2;

  // snapshot schedule
  size_t snapshot_pull_every = 32;
  size_t snapshot_publish_every = 64; // if this agent is the publisher
  size_t steps = 0;

  // rng
  std::mt19937 rng;

  Agent(Vec init_state,
        Vec init_goal,
        Vec awareness_dir,
        ScoreModel m,
        uint32_t seed = 12345)
    : state(std::move(init_state))
    , goal(std::move(init_goal))
    , awareness(std::move(awareness_dir))
    , model(std::move(m))
    , rng(seed)
  {
    awareness = awareness.normalized();
  }

  KnowledgeTriple K() const {
    KnowledgeTriple k;
    k.past = &past_knowledge;
    k.current = &current_knowledge;
    k.future = &future_knowledge;
    return k;
  }

  double reward(const Vec& prev, const Vec& next) const {
    (void)prev;
    Vec n = next.normalized();
    Vec g = goal.normalized();
    const double align = n.dot(g);          // [-1,1]

    const double d = (next - goal).norm();  // point distance
    const double point_term = -d;           // higher is better

    return 0.7 * align + 0.3 * point_term;  // tune
  }

  void pull_snapshot_if_needed() {
    if (!community) return;
    if (steps % snapshot_pull_every != 0) return;
    if (!community->published_state) return;
    model.state = community->published_state;
  }

  void publish_snapshot_if_needed() {
    if (!community) return;
    if (steps % snapshot_publish_every != 0) return;
    if (!model.state) return;
    // publish a copy (snapshot)
    auto snap = std::make_shared<ScoreModelState>(*model.state);
    community->publish_snapshot(snap);
  }

  // Build candidates (history + generators)
  std::vector<Mat> candidates() const;

  // Choose best plan by score
  Mat select_plan(const std::vector<Mat>& cands);

  // Execute one step: select plan, apply, learn score for chosen plan
  bool act();
};

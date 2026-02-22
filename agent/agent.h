#pragma once
#include <memory>
#include <string>
#include <vector>
#include "archon/linalg/vec.h"
#include "archon/linalg/mat.h"
#include "archon/model/model.h"
#include "plan.h"
#include "understanding.h"

// Snapshot-based community
struct Community {
  // Published snapshot of model state
  std::shared_ptr<ModelState> published_state;

  void publish_snapshot(const std::shared_ptr<ModelState>& snap) {
    published_state = snap;
  }
};

struct Agent {
  // Knowledge
  std::string current_knowledge;
  std::string past_knowledge;
  std::string future_knowledge;

  // Scalars
  double bias = 1.0;
  double perception_focus = 0.70;
  double perception = 0.30;
  bool life = true;

  // State
  Vec state;        // higher-dimensional
  Vec goal;         // optional target
  Vec awareness;    // direction vector (should be normalized)

  // Understanding = plan history
  Understanding understanding;

  // Model = basis + shareable state (community snapshot)
  Model model;

  // Community pointer (optional)
  std::shared_ptr<Community> community;

  // Episode buffer for learning
  std::vector<double> xs; // scalar projections
  std::vector<Vec> ys;    // next_state targets

  // configuration
  size_t plan_window = 64;      // choose from last K plans
  size_t snapshot_pull_every = 32;
  size_t steps = 0;

  Agent(Vec init_state, Vec init_goal, Vec awareness_dir, Model m)
    : state(std::move(init_state))
    , goal(std::move(init_goal))
    , awareness(std::move(awareness_dir))
    , model(std::move(m))
  {
    awareness = awareness.normalized();
  }

  double gen_perception() const { return perception_focus * perception; }

  // project high-d state to scalar for basis input
  double project_state_scalar() const {
    // dot(state, awareness) (requires same dim)
    return state.dot(awareness);
  }

  // choose a plan from understanding (history) using goal distance score
  Mat choose_plan() const;

  // apply plan, append to history, collect episode, optionally pull community snapshot
  bool act();

  // Pull community snapshot (snapshot-based sharing)
  void pull_snapshot_if_needed();
};

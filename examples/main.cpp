#include <iostream>
#include <memory>

#include "basis/poly_feature_basis.h"
#include "model/score_model.h"
#include "agent/agent.h"

int main() {
  // 2D demo
  Vec s0{1.0, 0.0};
  Vec goal{0.0, 1.0};
  Vec awareness{1.0, 0.0};

  // Feature basis (shared across agents/communities)
  auto fb = std::make_shared<PolyFeatureBasis>(/*text_bins=*/64, /*quad=*/true);

  // Initial model state
  const size_t feat_dim = fb->feature_dim(s0.size());
  auto w = std::make_shared<ScoreModelState>(feat_dim, 0.0);

  ScoreModel model;
  model.basis = fb;
  model.state = w;

  auto community = std::make_shared<Community>();

  Agent a(s0, goal, awareness, model, /*seed=*/42);
  a.community = community;

  a.past_knowledge = "avoid instability prefer smooth transforms";
  a.current_knowledge = "goal seeking";
  a.future_knowledge = "rotate toward goal";

  // Seed history with something (optional)
  a.understanding.append(Mat::rotation2(0.1));

  for (int i = 0; i < 200; ++i) {
    a.act();
    if (i % 20 == 0) {
      std::cout << "step " << i
                << " state=" << a.state
                << " dist=" << (a.state - a.goal).norm()
                << "\n";
    }
  }

  return 0;
}

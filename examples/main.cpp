#include <iostream>
#include <memory>

#include "basis/polynomial_basis.h"
#include "model/model.h"
#include "model/trainer.h"
#include "agent/agent.h"

static std::shared_ptr<ModelState> clone_state(const ModelState& S) {
  auto out = std::make_shared<ModelState>(S.out_dim, S.feat_dim, 0.0);
  out->W = S.W; // copy weights
  return out;
}

int main() {
  Vec s0{1.0, 0.0};
  Vec goal{0.0, 1.0};
  Vec awareness{1.0, 0.0};

  auto basis = std::make_shared<PolynomialBasis>(3);

  auto init_state = std::make_shared<ModelState>(2, basis->feature_dim(), 0.0);

  Model model;
  model.basis = basis;
  model.state = init_state;

  auto community = std::make_shared<Community>();
  community->publish_snapshot(init_state);

  Agent a(s0, goal, awareness, model);
  a.community = community;

  // Seed at least one plan
  a.understanding.append(Mat::rotation2(3.14159265358979323846 / 2.0));

  const int total_steps = 200;
  const int train_every = 25;
  const double lr = 1e-3;

  for (int t = 1; t <= total_steps; ++t) {
    a.act();

    // Train + publish snapshot periodically
    if (t % train_every == 0 && !a.xs.empty()) {
      // 1) clone current published snapshot (snapshot-based training)
      auto snap = clone_state(*community->published_state);

      // 2) train snapshot using agent episodes
      // one epoch; you can do multiple epochs if needed
      sgd_epoch(*snap, *basis, a.xs, a.ys, lr);

      // 3) publish new snapshot to community
      community->publish_snapshot(snap);

      // clear episodes after training (or keep a rolling window)
      a.xs.clear();
      a.ys.clear();

      std::cout << "Published snapshot at step " << t << "\n";
    }
  }
}

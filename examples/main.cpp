#include <iostream>
#include <memory>

#include "archon/basis/polynomial_basis.h"
#include "archon/model/model.h"
#include "archon/agent/agent.h"

int main() {
  // 2D demo (but code supports N-D)
  Vec s0{1.0, 0.0};
  Vec goal{0.0, 1.0};
  Vec awareness{1.0, 0.0};

  // Basis (shared-able)
  auto basis = std::make_shared<PolynomialBasis>(3); // degree 3 => 4 features

  // ModelState: out_dim = state dimension, feat_dim = basis features
  auto state = std::make_shared<ModelState>(/*out_dim=*/2, /*feat_dim=*/basis->feature_dim(), /*init=*/0.0);

  Model model;
  model.basis = basis;
  model.state = state;

  Agent a(s0, goal, awareness, model);

  // Seed understanding with a rotation plan so it has something to choose
  a.understanding.append(Mat::rotation2(3.14159265358979323846 / 2.0));

  for (int i = 0; i < 5; ++i) {
    a.act();
    std::cout << "step " << i << " state=" << a.state << "\n";
  }
}

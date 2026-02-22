#pragma once
#include <memory>
#include <vector>
#include "linalg/vec.h"
#include "basis/basis.h"
#include "model_state.h"

struct Model {
  // basis is shareable (community-level)
  std::shared_ptr<const Basis> basis;

  // state is snapshot-shareable. sharing state => community.
  std::shared_ptr<ModelState> state;

  Vec predict(double x_scalar) const;
};

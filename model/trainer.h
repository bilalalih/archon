#pragma once
#include <vector>
#include "model_state.h"
#include "archon/basis/basis.h"
#include "archon/linalg/vec.h"

void sgd_epoch(ModelState& S,
               const Basis& basis,
               const std::vector<double>& xs,
               const std::vector<Vec>& ys,
               double lr);

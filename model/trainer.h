#pragma once
#include <vector>
#include "model_state.h"
#include "basis/basis.h"
#include "linalg/vec.h"

void sgd_epoch(ModelState& S,
               const Basis& basis,
               const std::vector<double>& xs,
               const std::vector<Vec>& ys,
               double lr);

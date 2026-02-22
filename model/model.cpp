#include "model.h"
#include <cassert>

Vec Model::predict(double x_scalar) const {
  assert(basis);
  assert(state);
  assert(state->feat_dim == basis->feature_dim());

  std::vector<double> phi(state->feat_dim);
  basis->features(x_scalar, phi);

  Vec y(state->out_dim, 0.0);
  for (size_t d = 0; d < state->out_dim; ++d) {
    double s = 0.0;
    for (size_t k = 0; k < state->feat_dim; ++k) {
      s += state->w(d, k) * phi[k];
    }
    y[d] = s;
  }
  return y;
}

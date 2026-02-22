#include "model_state.h"
#include "archon/basis/basis.h"
#include "archon/linalg/vec.h"
#include <cassert>

// One SGD epoch over episodes (x_scalar, y_vec).
// x_scalar is produced from state by projection.
void sgd_epoch(ModelState& S,
               const Basis& basis,
               const std::vector<double>& xs,
               const std::vector<Vec>& ys,
               double lr)
{
  assert(S.feat_dim == basis.feature_dim());
  assert(xs.size() == ys.size());

  std::vector<double> phi(S.feat_dim);

  for (size_t i = 0; i < xs.size(); ++i) {
    basis.features(xs[i], phi);

    // predict
    Vec yhat(S.out_dim, 0.0);
    for (size_t d = 0; d < S.out_dim; ++d) {
      double s = 0.0;
      for (size_t k = 0; k < S.feat_dim; ++k) s += S.w(d,k) * phi[k];
      yhat[d] = s;
    }

    // gradient step for MSE: d/dw = 2*(yhat - y)*phi
    for (size_t d = 0; d < S.out_dim; ++d) {
      const double err = (yhat[d] - ys[i][d]);
      for (size_t k = 0; k < S.feat_dim; ++k) {
        S.w(d,k) -= lr * 2.0 * err * phi[k];
      }
    }
  }
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
double log_sigmoid(double x) {
    return std::min(x, 0.0) - std::log1p(std::exp(-std::abs(x)));
}
double log_add(double x, double y) {
    if (std::isinf(x) && x < 0) return y;
    if (std::isinf(y) && y < 0) return x;
    return std::max(x,y) + std::log1p(std::exp(-std::abs(x-y)));
}
// Fractions of each state's probability mass inherited through U and R.
struct Flow { double uu, ru, ur, rr, rho, eta; };
}

extern "C" double state_nll(int trajectories, const int64_t* lengths,
        const double* logits, const int64_t* labels, double* gradient) {
    int64_t offset = 0;
    double total_loss = 0;
    const double impossible = -std::numeric_limits<double>::infinity();
    for (int row = 0; row < trajectories; ++row) {
        const int64_t n = lengths[row];
        std::vector<Flow> flow(n);
        double c = 0, u = impossible, r = impossible;
        for (int64_t t = 0; t < n; ++t) {
            const double* z = logits + 3*(offset+t);
            const double q = log_sigmoid(z[0]), no_new = log_sigmoid(-z[0]);
            const double rho = log_sigmoid(z[1]), eta = log_sigmoid(z[2]);
            const double uu = no_new + u + log_sigmoid(-z[1]);
            const double ru = no_new + r + eta;
            const double ur = no_new + u + rho;
            const double rr = no_new + r + log_sigmoid(-z[2]);
            c += no_new;
            u = log_add(q, log_add(uu,ru));
            r = log_add(ur,rr);
            flow[t] = {std::exp(uu-u), std::exp(ru-u),
                       t ? std::exp(ur-r) : 0., t ? std::exp(rr-r) : 0.,
                       std::exp(rho), std::exp(eta)};
            const double states[] = {c,u,r};
            total_loss -= states[labels[offset+t]];
        }
        double gu = 0, gr = 0;
        for (int64_t t = n; t-- > 0;) {
            const int64_t i = offset+t;
            gu -= labels[i] == 1;
            gr -= labels[i] == 2;
            const Flow f = flow[t];
            gradient[3*i] = 0.;  // stop-gradient on q for the entire state loss
            gradient[3*i+1] = -gu*f.uu*f.rho + gr*f.ur*(1.-f.rho);
            gradient[3*i+2] = gu*f.ru*(1.-f.eta) - gr*f.rr*f.eta;
            const double prev_u = gu*f.uu + gr*f.ur;
            gr = gu*f.ru + gr*f.rr;
            gu = prev_u;
        }
        offset += n;
    }
    return total_loss;
}

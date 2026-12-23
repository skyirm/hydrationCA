// HydratiCA re-implementation: C++ kernel (Bullard 2007, MSME 15:711-738).
// Semantics are identical to hydratica/numpy_engine.py; see the docstring there.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>

namespace hydratica {

enum Kind { HOMO = 0, DISS = 1, PREC = 2 };

struct Rxn {
  int kind = 0, phase = -1;
  int nr = 0, np = 0;
  int rspec[8], rnu[8], pspec[8], pnu[8];
  double k = 0.0;    // rate constant at T, SI
  double kpow = 0.0; // k xi^(n-1)  (HOMO) | k/(xi lam) (DISS) | k xi^(n-1)/lam (PREC)
  double K298 = 0.0, dH_rx = 0.0, Keq_T = 0.0;   // equilibrium constant of the pair (mol m^-3 scale)
  int nuc_mode = 0;  // 0 none | 1 homogeneous | 2 heterogeneous (on the surfaces of nucph)
  double nuc_k0 = 0.0, nuc_W = 0.0;
  int n_nucph = 0;
  int nucph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

inline double falling(double N, int nu) {
  double r = 1.0;
  for (int m = 0; m < nu; ++m) {
    double f = N - m;
    if (f <= 0.0) return 0.0;
    r *= f;
  }
  return r;
}

class Engine {
 public:
  int nx = 0, ny = 0, nz = 0, ns = 0, nspec = 0, nphase = 0, nrxn = 0;
  double lam = 1e-6, xi = 1.0, T = 298.15, p_max = 1.0, tau_max = std::numeric_limits<double>::infinity();
  int transport = 0, mix_style = 0, act_model = 0;
  double t = 0.0, tau = 0.0, tau_t = std::numeric_limits<double>::infinity(), rho_max = 0.0;
  long long nsteps = 0, overdraft = 0;
  int n_liq = 0;

  std::vector<double> Ns, Np, Nfull, D, z2, ka, gamma, totals, cmean, gprod;
  std::vector<Rxn> rxns;
  std::vector<uint8_t> iface, isfull;
  std::vector<int32_t> nbt;
  std::vector<double> buf;
  std::vector<int32_t> p_idx, p_src;

  std::mt19937_64 rng;
  std::uniform_real_distribution<double> unif;
  std::normal_distribution<double> gauss;

  explicit Engine(unsigned long long seed) : rng(seed), unif(0.0, 1.0), gauss(0.0, 1.0) {}

  // ---------------------------------------------------------------- setup
  void setup(int nx_, int ny_, int nz_, double lam_, double xi_, double T_, int transport_, int mix_style_,
             int act_model_, double p_max_, double tau_max_ = std::numeric_limits<double>::infinity()) {
    nx = nx_; ny = ny_; nz = nz_; lam = lam_; xi = xi_; T = T_; transport = transport_;
    mix_style = mix_style_; act_model = act_model_; p_max = p_max_; tau_max = tau_max_;
  }
  void add_species(double d, double z, double a) { D.push_back(d); z2.push_back(z); ka.push_back(a); }
  void add_phase(double nfull) { Nfull.push_back(nfull); }
  void add_reaction(int kind, int phase, double k, int nr, int np, const int* rspec, const int* rnu,
                    const int* pspec, const int* pnu, double K298, double dH_rx, int nuc_mode, double nuc_k0,
                    double nuc_W, const int* nucph, int n_nucph) {
    Rxn r;
    r.kind = kind; r.phase = phase; r.k = k; r.nr = nr; r.np = np;
    r.K298 = K298; r.dH_rx = dH_rx; r.nuc_mode = nuc_mode; r.nuc_k0 = nuc_k0; r.nuc_W = nuc_W;
    r.n_nucph = n_nucph < 8 ? n_nucph : 8;
    for (int i = 0; i < 8; ++i) {
      r.rspec[i] = i < nr ? rspec[i] : 0; r.rnu[i] = i < nr ? rnu[i] : 0;
      r.pspec[i] = i < np ? pspec[i] : 0; r.pnu[i] = i < np ? pnu[i] : 0;
      r.nucph[i] = i < r.n_nucph ? nucph[i] : 0;
    }
    rxns.push_back(r);
  }
  void finalize() {
    nspec = (int)D.size(); nphase = (int)Nfull.size(); nrxn = (int)rxns.size();
    ns = nx * ny * nz;
    Ns.assign((size_t)nspec * ns, 0.0);
    Np.assign((size_t)nphase * ns, 0.0);
    gamma.assign(nspec, 1.0); totals.assign(nspec, 0.0); cmean.assign(nspec, 0.0);
    gprod.assign(nrxn, 1.0);
    iface.assign((size_t)nphase * ns, 0); isfull.assign(ns, 0); buf.assign(ns, 0.0);
    nbt.assign((size_t)6 * ns, 0);
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j < ny; ++j)
        for (int k = 0; k < nz; ++k) {
          int32_t x = (int32_t)((size_t(i) * ny + j) * nz + k);
          nbt[0 * ns + x] = (int32_t)((size_t((i + 1) % nx) * ny + j) * nz + k);
          nbt[1 * ns + x] = (int32_t)((size_t((i + nx - 1) % nx) * ny + j) * nz + k);
          nbt[2 * ns + x] = (int32_t)((size_t(i) * ny + (j + 1) % ny) * nz + k);
          nbt[3 * ns + x] = (int32_t)((size_t(i) * ny + (j + ny - 1) % ny) * nz + k);
          nbt[4 * ns + x] = (int32_t)((size_t(i) * ny + j) * nz + (k + 1) % nz);
          nbt[5 * ns + x] = (int32_t)((size_t(i) * ny + j) * nz + (k + nz - 1) % nz);
        }
    double dmax = 0.0;
    for (double d : D) dmax = std::max(dmax, d);
    tau_t = (transport == 1 && dmax > 0.0) ? lam * lam / (6.0 * dmax) : std::numeric_limits<double>::infinity();
    for (auto& r : rxns) {
      int n = 0;
      for (int i = 0; i < r.nr; ++i) n += r.rnu[i];
      if (r.kind == DISS) r.kpow = r.k / (xi * lam);
      else r.kpow = r.k * std::pow(xi, n - 1) * (r.kind == PREC ? 1.0 / lam : 1.0);
      r.Keq_T = r.K298 > 0.0 ? r.K298 * std::exp(-r.dH_rx / 8.314462618 * (1.0 / T - 1.0 / 298.15)) : 0.0;  // Eq. 42
    }
  }

  // ---------------------------------------------------------------- helpers
  inline int nb(int x, int d) const { return nbt[(size_t)d * ns + x]; }
  inline double* S(int s, int x) { return &Ns[(size_t)s * ns + x]; }
  inline double* P(int p, int x) { return &Np[(size_t)p * ns + x]; }
  // "uniform" = complete mixing with mean concentrations: every liquid site holds the mean, so
  // the solute totals are the state and all solute bookkeeping is O(1) per reaction.
  inline bool uniform_state() const { return transport == 0 && mix_style == 1; }

  inline long draw(double p) {
    if (!(p > 0.0)) return 0;
    long m = (long)std::floor(p);
    return m + (unif(rng) < p - (double)m ? 1 : 0);
  }
  inline long binom(long n, double p) {
    if (n <= 0 || p <= 0.0) return 0;
    if (p >= 1.0) return n;
    double mu = (double)n * p;
    if (mu < 30.0) return std::binomial_distribution<long>(n, p)(rng);
    double v = std::round(mu + std::sqrt(mu * (1.0 - p)) * gauss(rng));
    return (long)std::max(0.0, std::min((double)n, v));
  }

  void update_flags() {
    n_liq = 0;
    for (int x = 0; x < ns; ++x) {
      double f = 0.0;
      for (int p = 0; p < nphase; ++p) f += Np[(size_t)p * ns + x] / Nfull[p];
      isfull[x] = f >= 1.0 - 1e-9;
      if (!isfull[x]) ++n_liq;
    }
    for (int p = 0; p < nphase; ++p) {
      const double* Npp = &Np[(size_t)p * ns];
      uint8_t* ifc = &iface[(size_t)p * ns];
      for (int x = 0; x < ns; ++x) {
        uint8_t f = 0;
        if (Npp[x] > 0.0)
          for (int d = 0; d < 6; ++d) {
            int y = nb(x, d);
            if (Npp[y] == 0.0 && !isfull[y]) { f = 1; break; }   // neighbour with pore space and no p
          }
        ifc[x] = f;
      }
    }
  }
  void update_totals() {
    for (int s = 0; s < nspec; ++s) {
      double sum = 0.0;
      const double* a = &Ns[(size_t)s * ns];
      for (int x = 0; x < ns; ++x) sum += a[x];
      totals[s] = sum;
      cmean[s] = n_liq > 0 ? sum * xi / n_liq : 0.0;
    }
  }
  void update_cmean() {
    for (int s = 0; s < nspec; ++s) cmean[s] = n_liq > 0 ? totals[s] * xi / n_liq : 0.0;
  }
  void update_gamma() {
    update_cmean();
    if (act_model == 0 || n_liq == 0) {
      std::fill(gamma.begin(), gamma.end(), 1.0);
    } else {
      const double theta = T - 273.15;
      const double eps = 87.74 - 0.4008 * theta + 9.398e-4 * theta * theta - 1.41e-6 * theta * theta * theta;
      const double A = 1.82e6 / std::pow(eps * T, 1.5), B = 50.3 / std::sqrt(eps * T);
      double I = 0.0;
      for (int s = 0; s < nspec; ++s) I += z2[s] * cmean[s];
      I *= 0.5 / 1000.0;
      const double sI = std::sqrt(std::max(I, 0.0));
      for (int s = 0; s < nspec; ++s) {
        if (z2[s] == 0.0) gamma[s] = 1.0;
        else if (act_model == 1) gamma[s] = std::pow(10.0, -A * z2[s] * (sI / (1.0 + sI) - 0.3 * I));
        else gamma[s] = std::pow(10.0, -A * z2[s] * sI / (1.0 + B * ka[s] * sI));
      }
    }
    for (int j = 0; j < nrxn; ++j) {
      double g = 1.0;
      for (int i = 0; i < rxns[j].nr; ++i) g *= std::pow(gamma[rxns[j].rspec[i]], rxns[j].rnu[i]);
      gprod[j] = g;
    }
  }

  // ---------------------------------------------------------------- transport
  void layout() {  // complete mixing with per-site cell counts
    if (n_liq == 0) {
      std::fill(Ns.begin(), Ns.end(), 0.0);
      return;
    }
    for (int s = 0; s < nspec; ++s) {
      double* a = S(s, 0);
      if (mix_style == 1) {
        const double m = totals[s] / n_liq;
        for (int x = 0; x < ns; ++x) a[x] = isfull[x] ? 0.0 : m;
      } else {
        long R = (long)std::llround(totals[s]);
        int L = n_liq;
        for (int x = 0; x < ns; ++x) {
          if (isfull[x]) { a[x] = 0.0; continue; }
          long n = (L == 1) ? R : binom(R, 1.0 / L);
          a[x] = (double)n;
          R -= n; --L;
        }
      }
    }
  }
  void materialize() {                 // refresh per-site arrays for output (mix modes only)
    update_flags();
    if (transport == 0) { update_cmean(); layout(); }
  }

  void walk() {
    for (int s = 0; s < nspec; ++s) {
      if (D[s] <= 0.0) continue;
      const double p = tau * D[s] / (lam * lam);  // per direction, 6p <= 1
      std::fill(buf.begin(), buf.end(), 0.0);
      double* a = S(s, 0);
      for (int x = 0; x < ns; ++x) {
        long rem = (long)std::llround(a[x]);
        if (rem <= 0) { a[x] = 0.0; continue; }
        for (int d = 0; d < 6 && rem > 0; ++d) {      // sequential conditional direction draw
          long nd = binom(rem, p / (1.0 - d * p));
          rem -= nd;
          if (nd > 0) {
            int y = nb(x, d);
            if (!isfull[y]) buf[y] += (double)nd; else rem += nd;   // rejected moves stay
          }
        }
        a[x] = (double)rem;
      }
      for (int x = 0; x < ns; ++x) a[x] += buf[x];
    }
  }

  // ---------------------------------------------------------------- reactions
  void src(int phase) {
    p_idx.clear(); p_src.clear();
    const uint8_t* ifc = &iface[(size_t)phase * ns];
    const double* Npp = &Np[(size_t)phase * ns];
    for (int x = 0; x < ns; ++x) {
      if (!ifc[x]) continue;
      int s = x;
      if (isfull[x] && !uniform_state()) {     // random empty neighbour (reservoir sampling)
        int chosen = -1, ne = 0;
        for (int d = 0; d < 6; ++d) {
          int y = nb(x, d);
          if (Npp[y] == 0.0 && !isfull[y]) { if ((long)(unif(rng) * (double)(++ne)) == 0) chosen = y; }
        }
        s = chosen;
      }
      p_idx.push_back(x); p_src.push_back(s);
    }
  }

  inline double rho_site(int j, int site) const {   // per-site solute counts
    const Rxn& r = rxns[j];
    if (r.kind == DISS) return r.kpow;
    double f = gprod[j];
    for (int i = 0; i < r.nr; ++i) f *= falling(Ns[(size_t)r.rspec[i] * ns + site], r.rnu[i]);
    return r.kpow * f;
  }
  // Uniform (mean) mode uses Nbar^nu instead of the falling factorial: under multinomial complete
  // mixing N is Poisson(Nbar) whose factorial moments are exactly Nbar^nu (same as numpy_engine._ff).
  inline double ff_mean(double nbar, int nu) const { return std::pow(nbar, nu); }
  inline double rho_mean(int j) const {             // mean concentrations (uniform mode)
    const Rxn& r = rxns[j];
    if (r.kind == DISS) return r.kpow;
    double f = gprod[j];
    for (int i = 0; i < r.nr; ++i) f *= ff_mean(totals[r.rspec[i]] / n_liq, r.rnu[i]);
    return r.kpow * f;
  }

  // ---------------------------------------------------------------- nucleation (Eqs. 13, 18, 19)
  std::vector<int32_t> n_idx;
  long long nucleation_events = 0;

  void nuc_sites(const Rxn& r) {
    n_idx.clear();
    for (int x = 0; x < ns; ++x) {
      if (isfull[x] || Np[(size_t)r.phase * ns + x] != 0.0) continue;   // pore space and no template
      if (r.nuc_mode == 2) {                                             // adjacent to a catalysing surface
        bool adj = false;
        for (int d = 0; d < 6 && !adj; ++d) {
          int y = nb(x, d);
          if (r.n_nucph == 0) {                                          // none given: any other solid phase
            for (int q = 0; q < nphase; ++q)
              if (q != r.phase && Np[(size_t)q * ns + y] > 0.0) { adj = true; break; }
          } else {
            for (int q = 0; q < r.n_nucph; ++q)
              if (Np[(size_t)r.nucph[q] * ns + y] > 0.0) { adj = true; break; }
          }
        }
        if (!adj) continue;
      }
      n_idx.push_back(x);
    }
  }
  inline double k_nuc(const Rxn& r, double lnK) const {
    if (!(lnK > 0.0)) return 0.0;                                        // K <= 1: no nucleation
    return r.nuc_k0 * (r.nuc_W > 0.0 ? std::exp(-r.nuc_W / (T * T * T * lnK * lnK)) : 1.0);
  }
  inline double rho_nuc_site(const Rxn& r, int x) const {
    if (!(r.Keq_T > 0.0)) return 0.0;
    double lnK = -std::log(r.Keq_T), f = 1.0;
    int n = 0;
    for (int i = 0; i < r.nr; ++i) {
      int s = r.rspec[i], nu = r.rnu[i];
      n += nu;
      double a = gamma[s] * xi * Ns[(size_t)s * ns + x];
      if (!(a > 0.0)) return 0.0;
      lnK += nu * std::log(a);
      f *= falling(Ns[(size_t)s * ns + x], nu);
    }
    return k_nuc(r, lnK) * std::pow(xi, n - 1) * f;
  }
  inline double rho_nuc_mean(const Rxn& r) const {
    if (!(r.Keq_T > 0.0) || n_liq == 0) return 0.0;
    double lnK = -std::log(r.Keq_T), f = 1.0;
    int n = 0;
    for (int i = 0; i < r.nr; ++i) {
      int s = r.rspec[i], nu = r.rnu[i];
      n += nu;
      double a = gamma[s] * xi * totals[s] / n_liq;
      if (!(a > 0.0)) return 0.0;
      lnK += nu * std::log(a);
      f *= ff_mean(totals[s] / n_liq, nu);
    }
    return k_nuc(r, lnK) * std::pow(xi, n - 1) * f;
  }
  double rho_nuc_max(const Rxn& r) {
    nuc_sites(r);
    if (n_idx.empty()) return 0.0;
    if (uniform_state()) return rho_nuc_mean(r);
    double rm = 0.0;
    for (int x : n_idx) rm = std::max(rm, rho_nuc_site(r, x));
    return rm;
  }

  double rho_max_all() {
    double rm = 0.0;
    const bool uni = uniform_state();
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind == DISS) {
        rm = std::max(rm, r.kpow);            // constant over the interface
      } else if (uni) {
        if (n_liq > 0) rm = std::max(rm, rho_mean(j));
      } else if (r.kind == HOMO) {
        for (int x = 0; x < ns; ++x) if (!isfull[x]) rm = std::max(rm, rho_site(j, x));
      } else {
        src(r.phase);
        for (size_t i = 0; i < p_idx.size(); ++i) rm = std::max(rm, rho_site(j, p_src[i]));
      }
      if (r.nuc_mode) rm = std::max(rm, rho_nuc_max(r));
    }
    return rm;
  }

  void apply(double tau_) {
    const bool uni = uniform_state();
    violated = false;   // a reaction wanted more solute reactants than are available: tau too large
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind == HOMO) {
        if (n_liq == 0) continue;
        if (uni) {   // every liquid site has the same p: n_liq*m + Binomial(n_liq, frac) events in total
          const double p = rho_mean(j) * tau_;
          const long m = (long)std::floor(p);
          long cnt = n_liq * m + binom(n_liq, p - (double)m), cap = cnt;
          for (int i = 0; i < r.nr; ++i) cap = std::min(cap, (long)std::floor(totals[r.rspec[i]] / r.rnu[i]));
          if (cap < cnt) { violated = true; cnt = cap; }
          if (cnt <= 0) continue;
          for (int i = 0; i < r.nr; ++i) totals[r.rspec[i]] -= (double)(cnt * r.rnu[i]);
          for (int i = 0; i < r.np; ++i) totals[r.pspec[i]] += (double)(cnt * r.pnu[i]);
          continue;
        }
        for (int x = 0; x < ns; ++x) {
          if (isfull[x]) continue;
          long cnt = draw(rho_site(j, x) * tau_), cap = cnt;
          if (cnt <= 0) continue;
          for (int i = 0; i < r.nr; ++i) cap = std::min(cap, (long)std::floor(Ns[(size_t)r.rspec[i] * ns + x] / r.rnu[i]));
          if (cap < cnt) { violated = true; cnt = cap; }
          if (cnt <= 0) continue;
          for (int i = 0; i < r.nr; ++i) Ns[(size_t)r.rspec[i] * ns + x] -= (double)(cnt * r.rnu[i]);
          for (int i = 0; i < r.np; ++i) Ns[(size_t)r.pspec[i] * ns + x] += (double)(cnt * r.pnu[i]);
        }
      } else if (r.kind == DISS) {
        const uint8_t* ifc = &iface[(size_t)r.phase * ns];
        const double p = r.kpow * tau_;
        for (int x = 0; x < ns; ++x) {
          if (!ifc[x]) continue;
          long cnt = draw(p);
          if (cnt <= 0) continue;
          double* npx = P(r.phase, x);
          cnt = std::min(cnt, (long)std::floor(*npx));
          if (cnt <= 0) continue;
          *npx -= (double)cnt;
          if (uni) for (int i = 0; i < r.np; ++i) totals[r.pspec[i]] += (double)(cnt * r.pnu[i]);
          else for (int i = 0; i < r.np; ++i) Ns[(size_t)r.pspec[i] * ns + x] += (double)(cnt * r.pnu[i]);
        }
      } else {  // PREC: same sites as DISS; reactants paid by src (or by the totals in uniform mode)
        src(r.phase);
        if (!p_idx.empty()) {                 // (growth needs a template; nucleation below does not)
        const double pu = uni ? rho_mean(j) * tau_ : 0.0;
        for (size_t i = 0; i < p_idx.size(); ++i) {
          const int x = p_idx[i], s = p_src[i];
          long cnt = draw(uni ? pu : rho_site(j, s) * tau_), cap = cnt;
          if (cnt <= 0) continue;
          if (uni) {
            for (int q = 0; q < r.nr; ++q) cap = std::min(cap, (long)std::floor(totals[r.rspec[q]] / r.rnu[q]));
          } else {
            for (int q = 0; q < r.nr; ++q) cap = std::min(cap, (long)std::floor(Ns[(size_t)r.rspec[q] * ns + s] / r.rnu[q]));
          }
          if (cap < cnt) { violated = true; cnt = cap; }
          if (cnt <= 0) continue;
          double* npx = P(r.phase, x);
          double room = std::floor(Nfull[r.phase] - *npx);
          if (room < 0.0) room = 0.0;
          const long inside = std::min(cnt, (long)room), outward = cnt - inside;
          *npx += (double)inside;
          if (outward > 0) {
            // uniform mode: put the new cell into any empty neighbour of x
            int y = s;
            if (uni) {
              int chosen = -1, ne = 0;
              for (int d = 0; d < 6; ++d) {
                int z = nb(x, d);
                if (Np[(size_t)r.phase * ns + z] == 0.0 && !isfull[z] && (long)(unif(rng) * (double)(++ne)) == 0) chosen = z;
              }
              y = chosen;
            }
            *P(r.phase, y) += (double)outward;
          }
          if (uni) for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)(cnt * r.rnu[q]);
          else for (int q = 0; q < r.nr; ++q) Ns[(size_t)r.rspec[q] * ns + s] -= (double)(cnt * r.rnu[q]);
        }
        }
        if (r.nuc_mode) {   // nucleation channel: no template -> one nucleus (one cell) per site and step
          nuc_sites(r);
          const double pu = uni ? rho_nuc_mean(r) * tau_ : 0.0;
          for (int x : n_idx) {
            const double p = uni ? pu : rho_nuc_site(r, x) * tau_;
            if (!(p > 0.0)) continue;                   // p >= 1: certain
            if (p < 1.0 && !(unif(rng) < p)) continue;
            if (uni) {
              bool ok = true;
              for (int q = 0; q < r.nr; ++q)
                if ((long)std::floor(totals[r.rspec[q]] / r.rnu[q]) < 1) ok = false;
              if (!ok) { violated = true; continue; }
              for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)r.rnu[q];
            } else {
              bool ok = true;
              for (int q = 0; q < r.nr; ++q)
                if (Ns[(size_t)r.rspec[q] * ns + x] < (double)r.rnu[q]) ok = false;
              if (!ok) { violated = true; continue; }
              for (int q = 0; q < r.nr; ++q) Ns[(size_t)r.rspec[q] * ns + x] -= (double)r.rnu[q];
            }
            *P(r.phase, x) += 1.0;
            ++nucleation_events;
          }
        }
      }
    }
    if (!uni)
      for (auto& v : Ns)
        if (v < 0.0) { overdraft += (long long)(-v + 0.5); v = 0.0; }
    else
      for (auto& v : totals)
        if (v < 0.0) { overdraft += (long long)(-v + 0.5); v = 0.0; }
  }

  // ---------------------------------------------------------------- the time step
  // tau is chosen so that every propensity of the CURRENT state gives p <= p_max, but a
  // reaction earlier in the list can create reactants for a later one within the same step
  // (e.g. the two directions of a fast complexation).  The step is therefore checked after
  // it has been applied and rolled back with a smaller tau if any p exceeded p_max.
  double step(double t_end) {
    const bool uni = uniform_state();
    update_flags();
    if (uni) update_cmean(); else update_totals();
    update_gamma();
    if (!uni) s_Ns = Ns;
    s_Np = Np; s_tot = totals; s_rng = rng;
    double tau_try = std::numeric_limits<double>::infinity(), tau_used = 0.0;
    for (int attempt = 0; attempt < 12; ++attempt) {
      if (attempt) {
        if (!uni) Ns = s_Ns;
        Np = s_Np; totals = s_tot; rng = s_rng;
        update_flags();
        if (uni) update_cmean(); else update_totals();
        update_gamma();
      }
      if (transport == 0 && !uni) layout();
      rho_max = rho_max_all();
      double tau_c = rho_max > 0.0 ? p_max / rho_max : std::numeric_limits<double>::infinity();
      tau = std::min(std::min(tau_t, tau_c), std::min(std::min(tau_try, tau_max), t_end - t));
      if (!(tau > 0.0)) return 0.0;
      if (transport == 1) { walk(); update_totals(); update_gamma(); }
      apply(tau);
      update_flags();
      if (uni) update_cmean(); else update_totals();
      update_gamma();
      const double post = rho_max_all();
      if (!violated && post * tau <= p_max * (1.0 + 1e-9)) { tau_used = tau; break; }
      tau_try = 0.5 * tau;
      if (post > 0.0) tau_try = std::min(tau_try, 0.9 * p_max / post);
    }
    if (tau_used == 0.0) tau_used = tau;          // give up after 12 attempts (m-times rule)
    t += tau_used; ++nsteps; tau = tau_used;
    return tau_used;
  }

  bool violated = false;
  std::vector<double> s_Ns, s_Np, s_tot;          // rollback snapshot
  std::mt19937_64 s_rng;

  long long solid_total(int p) const {
    long long s = 0;
    const double* a = &Np[(size_t)p * ns];
    for (int x = 0; x < ns; ++x) s += (long long)a[x];
    return s;
  }
  long long n_interface(int p) const {
    long long c = 0;
    const uint8_t* ifc = &iface[(size_t)p * ns];
    for (int x = 0; x < ns; ++x) c += ifc[x];
    return c;
  }
};

}  // namespace hydratica

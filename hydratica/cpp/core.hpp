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
#include <stdexcept>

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
  double nuc_k0 = 0.0, nuc_W = 0.0, nuc_pn = 0.0;   // nuc_pn: bound on rho_nuc * tau of this channel (0: default)
  int n_nucph = 0;
  int nucph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int nsum = 0;                  // total order: sum of the reactant coefficients
  int nsp = 0;                 // DISS: number of solid products
  int sp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double spn[8] = {0, 0, 0, 0, 0, 0, 0, 0};        // cells per event (fractional)
  double dmod = 0.0;           // DISS: rho *= dmod / (dmod + phi of the layer phase around the site)
  int lphase = -1;              // layer phase; -1: the first solid product
  int aff = 0;                  // DISS: affinity rate law (Bullard 2015, Eq. 2): factor 1 - exp(-((lnK - lnQ)/s_aff)^r_exp)
  double s_aff = 0.0, r_exp = 0.0;
  int nblk = 0;                 // DISS: opacity model (Bullard 2015, Eq. 8): phases blk_ph, each with (eta, phi_max)
  int blk_ph[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double blk_eta[8] = {0, 0, 0, 0, 0, 0, 0, 0}, blk_pmax[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double nuc_i0 = 0.0, nuc_q = 0.0;   // nucleation by classical nucleation theory (Bullard 2015, Eqs. 9-12):
                                      // rho_nuc = i0 lam^n exp(-q / (T^3 ln^2 beta)), n = 3 (homo) | 2 (hetero)
  int instant = 0;              // HOMO kept at equilibrium (uniform mode only)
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

  std::vector<double> Ns, Np, Nfull, Npack, D, z2, ka, gamma, totals, cmean, gprod, perm;   // perm: 1 = permeable phase
  struct Inst { int a, b, c; double K; };            // A + B <-> C kept at equilibrium, K = a_C / (a_A a_B)
  std::vector<Inst> inst;
  std::vector<Rxn> rxns;
  std::vector<uint8_t> iface, isfull, openv;   // openv: pore space, or filled with permeable phases only
  std::vector<long long> n_if;   // interface sites per phase (updated in update_flags)
  std::vector<int32_t> nbt;
  std::vector<double> buf;
  std::vector<int32_t> p_idx, p_src;
  std::vector<double> rho0, rnuc0, Ns0;       // propensities at the start of the step (see apply)
  std::vector<std::vector<int32_t>> dm_idx;   // DISS with a dissolution modifier: its interface sites ...
  std::vector<std::vector<double>> dm_p;      // ... and p = rho * tau of each
  std::vector<double> s_tot0;                 // uniform mode: totals at the start of the step
  std::vector<char> paired;                   // DISS channel integrated with its PREC partner (uniform mode)
  std::vector<int> diss_of;                   // PREC channel -> its DISS partner (-1: none)
  double p_nuc = 0.0, rho_nuc = 0.0;          // default bound on rho_nuc * tau (0: p_max); max rho_nuc / bound

  std::mt19937_64 rng;
  std::uniform_real_distribution<double> unif;
  std::normal_distribution<double> gauss;

  explicit Engine(unsigned long long seed) : rng(seed), unif(0.0, 1.0), gauss(0.0, 1.0) {}

  // ---------------------------------------------------------------- setup
  void setup(int nx_, int ny_, int nz_, double lam_, double xi_, double T_, int transport_, int mix_style_,
             int act_model_, double p_max_, double tau_max_ = std::numeric_limits<double>::infinity(),
             double p_nuc_ = 0.0) {
    nx = nx_; ny = ny_; nz = nz_; lam = lam_; xi = xi_; T = T_; transport = transport_;
    mix_style = mix_style_; act_model = act_model_; p_max = p_max_; tau_max = tau_max_; p_nuc = p_nuc_;
  }
  void add_species(double d, double z, double a) { D.push_back(d); z2.push_back(z); ka.push_back(a); }
  void add_phase(double nfull, double pack = 1.0, int permeable = 0) {
    Nfull.push_back(nfull); Npack.push_back(pack); perm.push_back(permeable ? 1.0 : 0.0);
  }
  void add_reaction(int kind, int phase, double k, int nr, int np, const int* rspec, const int* rnu,
                    const int* pspec, const int* pnu, double K298, double dH_rx, int nuc_mode, double nuc_k0,
                    double nuc_W, const int* nucph, int n_nucph, const int* sp, const double* spn, int nsp,
                    double dmod, int lphase, double nuc_pn, int aff, double s_aff, double r_exp,
                    const int* blk_ph, const double* blk_eta, const double* blk_pmax, int nblk,
                    double nuc_i0, double nuc_q, int instant) {
    Rxn r;
    r.kind = kind; r.phase = phase; r.k = k; r.nr = nr; r.np = np;
    r.K298 = K298; r.dH_rx = dH_rx; r.nuc_mode = nuc_mode; r.nuc_k0 = nuc_k0; r.nuc_W = nuc_W; r.nuc_pn = nuc_pn;
    r.n_nucph = n_nucph < 8 ? n_nucph : 8;
    r.nsp = nsp < 8 ? nsp : 8; r.dmod = dmod; r.lphase = lphase;
    r.aff = aff; r.s_aff = s_aff; r.r_exp = r_exp; r.nblk = nblk < 8 ? nblk : 8;
    r.nuc_i0 = nuc_i0; r.nuc_q = nuc_q; r.instant = instant;
    for (int i = 0; i < 8; ++i) {
      r.rspec[i] = i < nr ? rspec[i] : 0; r.rnu[i] = i < nr ? rnu[i] : 0;
      r.pspec[i] = i < np ? pspec[i] : 0; r.pnu[i] = i < np ? pnu[i] : 0;
      r.nucph[i] = i < r.n_nucph ? nucph[i] : 0;
      r.sp[i] = i < r.nsp ? sp[i] : 0; r.spn[i] = i < r.nsp ? spn[i] : 0.0;
      r.blk_ph[i] = i < r.nblk ? blk_ph[i] : 0;
      r.blk_eta[i] = i < r.nblk ? blk_eta[i] : 0.0; r.blk_pmax[i] = i < r.nblk ? blk_pmax[i] : 0.0;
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
    iface.assign((size_t)nphase * ns, 0); isfull.assign(ns, 0); openv.assign(ns, 0); buf.assign(ns, 0.0); n_if.assign(nphase, 0);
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
      r.nsum = n;
      if (r.kind == DISS) r.kpow = r.k / (xi * lam);
      else r.kpow = r.k * std::pow(xi, n - 1) * (r.kind == PREC ? 1.0 / lam : 1.0);
      r.Keq_T = r.K298 > 0.0 ? r.K298 * std::exp(-r.dH_rx / 8.314462618 * (1.0 / T - 1.0 / 298.15)) : 0.0;  // Eq. 42
    }
    // dissolution / precipitation pairs: a PREC reaction whose reactants are the products of a DISS
    // reaction of the same phase (uniform mode integrates the pair as one net channel)
    diss_of.assign(nrxn, -1); paired.assign(nrxn, 0);
    for (int jp = 0; jp < nrxn; ++jp) {
      if (rxns[jp].kind != PREC) continue;
      for (int jd = 0; jd < nrxn; ++jd) {
        if (rxns[jd].kind != DISS || rxns[jd].phase != rxns[jp].phase) continue;
        bool same = rxns[jd].np == rxns[jp].nr;
        for (int i = 0; same && i < rxns[jd].np; ++i) {
          bool f = false;
          for (int k = 0; k < rxns[jp].nr; ++k)
            if (rxns[jp].rspec[k] == rxns[jd].pspec[i] && rxns[jp].rnu[k] == rxns[jd].pnu[i]) f = true;
          same = f;
        }
        if (same) { diss_of[jp] = jd; paired[jd] = 1; break; }
      }
    }
    // Aqueous reactions kept at equilibrium (uniform mode): each as an association A + B <-> C with
    // K = a_C / (a_A a_B) on the mol m^-3 scale at T (see equilibrate)
    inst.clear();
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind != HOMO || !r.instant) continue;
      const bool one_two = r.nr == 2 && r.np == 1 && r.rnu[0] == 1 && r.rnu[1] == 1;
      const bool two_one = r.nr == 1 && r.np == 2 && r.pnu[0] == 1 && r.pnu[1] == 1;
      if (!(one_two || two_one)) throw std::invalid_argument("an instant reaction must have the form A + B <-> C");
      if (!uniform_state()) throw std::invalid_argument("instant aqueous reactions are supported in uniform mode only");
      Inst e;
      if (one_two) { e.a = r.rspec[0]; e.b = r.rspec[1]; e.c = r.pspec[0]; e.K = r.Keq_T; }
      else { e.a = r.pspec[0]; e.b = r.pspec[1]; e.c = r.rspec[0]; e.K = r.Keq_T > 0.0 ? 1.0 / r.Keq_T : 0.0; }
      inst.push_back(e);
    }
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.aff || r.nblk) {
        if (r.kind != DISS) throw std::invalid_argument("affinity / blocking apply to DISS reactions");
        if (r.aff && !(r.K298 > 0.0)) throw std::invalid_argument("an affinity law needs the apparent K");
      }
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
      openv[x] = isfull[x] ? 0 : 1;
      if (!isfull[x]) ++n_liq;
    }
    if (!perm.empty()) {                      // a site filled with PERMEABLE phases only is pore space
      for (int x = 0; x < ns; ++x) {          // for the interface rule: ions cross it (HydratiCA
        double f = 0.0;                       // transport factor > 0), so a layer of it never
        for (int p = 0; p < nphase; ++p) f += perm[p] * Np[(size_t)p * ns + x] / Nfull[p];   // passivates
        if (f >= 1.0 - 1e-9) openv[x] = 1;
      }
    }
    // Interface of phase p (Bullard 2007: solid with pore space next to it), shared by DISS and
    // PREC so that the two directions always have equal areas and the equilibrium satisfies K
    // exactly.  A site that holds p is at the interface when it has room for p itself (not full,
    // p below its packing fraction) with pore space next to it, or when a neighbour is pore space
    // that holds no p -- the second clause alone is the paper's rule: a dense product layer that
    // fills every neighbouring site passivates the solid it covers, and a layer of nuclei that
    // occupies every pore site could never grow; the first clause removes the latter, and a porous
    // product (packing < 1) never closes the pore space, so it never passivates.  A PERMEABLE phase
    // (perm[p] > 0) is crossed by ions: a site filled with permeable phases only counts as pore
    // space, so a layer of it never passivates the solid it covers either (Bullard 2015: the layer
    // stays permeable; its effect on the rate is the opacity model, Rxn::nblk).
    for (int p = 0; p < nphase; ++p) {
      const double* Npp = &Np[(size_t)p * ns];
      uint8_t* ifc = &iface[(size_t)p * ns];
      const double cap = Npack[p] * Nfull[p] - 1e-9;
      n_if[p] = 0;
      for (int x = 0; x < ns; ++x) {
        uint8_t f = 0;
        if (Npp[x] > 0.0) {
          bool pore_next = false, empty_next = false;
          for (int d = 0; d < 6 && !empty_next; ++d) {
            int y = nb(x, d);
            if (openv[y]) { pore_next = true; if (Npp[y] == 0.0) empty_next = true; }
          }
          if (empty_next || (pore_next && !isfull[x] && Npp[x] < cap)) f = 1;
        }
        if (f) ++n_if[p];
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

  // Uniform mode: the aqueous reactions flagged `instant` are imposed on the solute totals (same
  // algorithm as numpy_engine._equilibrate).  Each A + B <-> C is solved exactly -- a quadratic in
  // the bound amount x = N_C with the other reactions frozen -- and the reactions are swept
  // (Gauss-Seidel) until nothing moves; each binds at most a fraction of a component.
  void equilibrate() {
    if (inst.empty()) return;
    for (int it = 0; it < 500; ++it) {
      double change = 0.0;
      for (const Inst& e : inst) {
        const double AT = totals[e.a] + totals[e.c], BT = totals[e.b] + totals[e.c];   // component totals
        const double nl = n_liq > 0 ? (double)n_liq : 1.0;                             // mass action on the means
        const double k = e.K * gamma[e.a] * gamma[e.b] * xi / (gamma[e.c] * nl);       // x = k (AT - x)(BT - x)
        double x = 0.0;
        if (k > 0.0 && AT > 0.0 && BT > 0.0) {
          const double w = 1.0 + k * (AT + BT);
          x = 2.0 * k * AT * BT / (w + std::sqrt(std::max(w * w - 4.0 * k * k * AT * BT, 0.0)));
        }
        change = std::max(change, std::abs(x - totals[e.c]));
        totals[e.a] = AT - x; totals[e.b] = BT - x; totals[e.c] = x;
      }
      double sum = 0.0;
      for (double v : totals) sum += std::abs(v);
      if (change <= 1e-13 * std::max(1.0, sum)) break;
    }
  }
  void speciate() {                               // activities consistent with the aqueous equilibria
    if (inst.empty()) { update_gamma(); return; }
    for (int it = 0; it < 4; ++it) { update_gamma(); equilibrate(); }
    update_gamma();
  }

  // Affinity rate law of a dissolution channel (Bullard 2015, Eq. 2) at site x: 1 - exp(-u^r),
  // u = (lnK - lnQ)/s, from the activities at the site (mean concentrations in uniform mode); a
  // missing product makes lnQ = -inf and the factor 1; Q >= K gives 0.
  inline double conc(int s, int x) const {
    return uniform_state() ? (n_liq > 0 ? totals[s] / n_liq : 0.0) : Ns[(size_t)s * ns + x];
  }
  inline double aff_factor(const Rxn& r, int x) const {
    double lnQ = 0.0;
    for (int i = 0; i < r.np; ++i) lnQ += r.pnu[i] * std::log(gamma[r.pspec[i]] * xi * conc(r.pspec[i], x));
    const double u = (std::log(r.Keq_T) - lnQ) / r.s_aff;
    return u > 0.0 ? 1.0 - std::exp(-std::pow(std::min(u, 50.0), r.r_exp)) : 0.0;
  }
  // Opacity model (Bullard 2015, Eq. 8) at site x: A_eff/A = 1 - sum_q eta min(1, (phi_q/phi_max)^(2/3))
  inline double block_factor(const Rxn& r, int x) const {
    double B = 1.0;
    for (int k = 0; k < r.nblk; ++k) {
      const int q = r.blk_ph[k];
      const double f = std::min(Np[(size_t)q * ns + x] / Nfull[q] / r.blk_pmax[k], 1.0);
      B -= r.blk_eta[k] * std::pow(f, 2.0 / 3.0);
    }
    return std::max(B, 0.0);
  }
  inline double diss_factor(const Rxn& r, int x) const {     // site factor on a dissolution propensity
    double f = r.aff ? aff_factor(r, x) : 1.0;
    if (r.nblk) f *= block_factor(r, x);
    return f;
  }
  inline bool site_dependent(const Rxn& r) const { return r.dmod > 0.0 || r.aff || r.nblk; }
  double diss_factor_site(int j, int x) const { return diss_factor(rxns[j], x); }   // test accessors
  double nuc_rate_mean(int j) const { return rho_nuc_mean(rxns[j]); }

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
  void src(int phase) {   // interface sites of `phase` (same rule as numpy_engine._src) with the site
    p_idx.clear(); p_src.clear();   // that receives a precipitation event: itself when it has room,
    const double* Npp = &Np[(size_t)phase * ns];   // otherwise a random empty neighbour (pore space)
    const uint8_t* ifc = &iface[(size_t)phase * ns];
    const double cap = Npack[phase] * Nfull[phase] - 1e-9;
    for (int x = 0; x < ns; ++x) {
      if (!ifc[x]) continue;
      if (!isfull[x] && Npp[x] < cap) {
        p_idx.push_back(x); p_src.push_back(x);
        continue;
      }
      int chosen = -1, ne = 0;                   // reservoir sampling
      for (int d = 0; d < 6; ++d) {
        int y = nb(x, d);
        if (!isfull[y] && Npp[y] == 0.0) { if ((long)(unif(rng) * (double)(++ne)) == 0) chosen = y; }
      }
      if (chosen < 0) continue;
      p_idx.push_back(x); p_src.push_back(chosen);
    }
  }

  inline double rho_site(int j, int site, const std::vector<double>& N) const {   // per-site counts N
    const Rxn& r = rxns[j];
    if (r.kind == DISS) return r.kpow;
    double f = gprod[j];
    for (int i = 0; i < r.nr; ++i) f *= falling(N[(size_t)r.rspec[i] * ns + site], r.rnu[i]);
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
  std::vector<int> ap_perm;                           // growth apportioning (apply_uniform)
  std::vector<char> ap_plus;
  long long nucleation_events = 0;

  void nuc_sites(const Rxn& r) {
    n_idx.clear();
    for (int x = 0; x < ns; ++x) {
      if (isfull[x] || Np[(size_t)r.phase * ns + x] != 0.0) continue;   // pore space and no template
      if (r.nuc_mode == 1 && fill(x) > 1e-9) continue;                   // homogeneous: a liquid site,
      if (r.nuc_mode == 2) {                                             // i.e. without any solid at all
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
  inline double k_nuc(const Rxn& r, double lnK) const {                // rate factor at saturation index e^lnK
    if (!(lnK > 0.0)) return 0.0;                                       // K <= 1: no nucleation
    const double barrier = r.nuc_i0 > 0.0 ? r.nuc_q : r.nuc_W;
    const double fac = barrier > 0.0 ? std::exp(-barrier / (T * T * T * lnK * lnK)) : 1.0;
    if (r.nuc_i0 > 0.0)                 // classical nucleation theory (Bullard 2015, Eqs. 9-12): i0 lam^n
      return r.nuc_i0 * std::pow(lam, r.nuc_mode == 1 ? 3.0 : 2.0) * fac;
    return r.nuc_k0 * fac;
  }
  inline double rho_nuc_site(const Rxn& r, int x, const std::vector<double>& N) const {
    if (!(r.Keq_T > 0.0)) return 0.0;
    double lnK = -std::log(r.Keq_T), f = 1.0;
    int n = 0;
    for (int i = 0; i < r.nr; ++i) {
      int s = r.rspec[i], nu = r.rnu[i];
      n += nu;
      double a = gamma[s] * xi * N[(size_t)s * ns + x];
      if (!(a > 0.0)) return 0.0;
      lnK += nu * std::log(a);
      f *= falling(N[(size_t)s * ns + x], nu);
    }
    return k_nuc(r, lnK) * (r.nuc_i0 > 0.0 ? 1.0 : std::pow(xi, n - 1) * f);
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
    return k_nuc(r, lnK) * (r.nuc_i0 > 0.0 ? 1.0 : std::pow(xi, n - 1) * f);
  }
  double rho_nuc_max(const Rxn& r) {
    if (uniform_state()) {                       // one number for all sites: skip the scan when K <= 1
      if (!(rho_nuc_mean(r) > 0.0)) return 0.0;
      nuc_sites(r);                              // ... but only eligible sites can nucleate
      return n_idx.empty() ? 0.0 : rho_nuc_mean(r);
    }
    nuc_sites(r);
    if (n_idx.empty()) return 0.0;
    double rm = 0.0;
    for (int x : n_idx) rm = std::max(rm, rho_nuc_site(r, x, Ns));
    return rm;
  }

  // surface layer of phase q around x: mean of its volume fraction over the site and its neighbours
  inline double phi_layer(int q, int x) const {
    double f = Np[(size_t)q * ns + x];
    for (int d = 0; d < 6; ++d) f += Np[(size_t)q * ns + nb(x, d)];
    return f / (7.0 * Nfull[q]);
  }
  // channels that bound tau through p_max: every DISS (except a paired one in uniform mode, which is
  // integrated exactly) and every HOMO; PREC only in the per-site modes (uniform mode: exact allocation)
  double rho_max_all() {
    double rm = 0.0;
    const bool uni = uniform_state();
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind == DISS) {
        if (uni && paired[j]) continue;
        if (site_dependent(r)) {          // site dependent: layer modifier, affinity law, opacity model
          const uint8_t* ifc = &iface[(size_t)r.phase * ns];
          for (int x = 0; x < ns; ++x)
            if (ifc[x]) {
              double f = diss_factor(r, x);
              if (r.dmod > 0.0) f *= r.dmod / (r.dmod + phi_layer(r.lphase >= 0 ? r.lphase : r.sp[0], x));
              rm = std::max(rm, r.kpow * f);
            }
        } else if (n_if[r.phase] > 0) {
          rm = std::max(rm, r.kpow);        // constant over the interface
        }
      } else if (uni) {
        if (r.kind == HOMO && n_liq > 0) rm = std::max(rm, rho_mean(j));
      } else if (r.kind == HOMO) {
        for (int x = 0; x < ns; ++x) if (!isfull[x]) rm = std::max(rm, rho_site(j, x, Ns));
      } else {
        src(r.phase);
        for (size_t i = 0; i < p_idx.size(); ++i) rm = std::max(rm, rho_site(j, p_src[i], Ns));
      }
    }
    return rm;
  }
  // Nucleation channels: the largest rho_nuc / p_nuc (p_nuc: per channel, else the engine default).
  // tau is chosen so that rho_nuc * tau <= p_nuc: at most a fraction p_nuc of the eligible sites
  // nucleates per step.
  double nuc_ratio_all() {
    double rm = 0.0;
    for (int j = 0; j < nrxn; ++j)
      if (rxns[j].nuc_mode) {
        const double pn = rxns[j].nuc_pn > 0.0 ? rxns[j].nuc_pn : (p_nuc > 0.0 ? p_nuc : p_max);
        rm = std::max(rm, rho_nuc_max(rxns[j]) / pn);
      }
    return rm;
  }

  // Every propensity of a step is evaluated once, from the state at the start of the step (as
  // numpy_engine._all_rho): uniform mode keeps one mean per channel, the per-site modes keep the
  // cell counts the propensities were computed from, because Ns changes while the channels are
  // applied.  A dissolution modifier makes the propensity site dependent: p = rho * tau is
  // tabulated for the interface sites of such a channel.
  //
  // Per-site modes: Bullard's explicit sequential algorithm (every channel in turn, events drawn
  // per site, capped at the reactants present).
  //
  // Uniform mode: the explicit algorithm is stiff whenever a reactant is consumed to exhaustion
  // within one step -- a trace species such as silicate, or a fast dissolution / precipitation
  // pair such as CH.  tau would have to resolve a relaxation time of seconds while the hydration
  // runs for hours.  The chemistry is therefore integrated in two phases (numpy_engine does the
  // same, _apply_uniform):
  //   1. dissolution without a precipitation partner, and homogeneous reactions: explicit;
  //   2. every precipitation / nucleation channel, grouped by the reactant each would exhaust
  //      first, is integrated over the step as a small ODE system (see apply_uniform): exact for
  //      first-order consumption, monotone towards SI = 1 for any order, stable for any stiffness.
  //      A dissolution / precipitation pair of one phase is ONE net channel -- a site never
  //      dissolves and precipitates in the same step.
  // Nucleation keeps its own step bound, rho_nuc tau <= p_nuc: at most a fraction p_nuc of the
  // eligible sites nucleates per step.
  void apply(double tau_) {
    const bool uni = uniform_state();
    violated = false;   // a reaction wanted more solute reactants than are available: tau too large
    if (uni) {
      rho0.assign(nrxn, 0.0); rnuc0.assign(nrxn, 0.0);
      for (int j = 0; j < nrxn; ++j) {
        rho0[j] = rho_mean(j);
        if (rxns[j].nuc_mode) rnuc0[j] = rho_nuc_mean(rxns[j]);
      }
    } else {
      Ns0 = Ns;
    }
    if (dm_idx.size() != (size_t)nrxn) { dm_idx.resize(nrxn); dm_p.resize(nrxn); }
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind != DISS || !site_dependent(r)) continue;
      dm_idx[j].clear(); dm_p[j].clear();
      const uint8_t* ifc = &iface[(size_t)r.phase * ns];
      const int q = r.lphase >= 0 ? r.lphase : r.sp[0];
      for (int x = 0; x < ns; ++x)
        if (ifc[x]) {
          double f = diss_factor(r, x);
          if (r.dmod > 0.0) f *= r.dmod / (r.dmod + phi_layer(q, x));
          dm_idx[j].push_back(x);
          dm_p[j].push_back(r.kpow * f * tau_);
        }
    }
    if (uni) {
      apply_uniform(tau_);
      for (auto& v : totals)
        if (v < 0.0) { overdraft += (long long)(-v + 0.5); v = 0.0; }
    } else {
      apply_site(tau_);
      for (auto& v : Ns)
        if (v < 0.0) { overdraft += (long long)(-v + 0.5); v = 0.0; }
    }
  }

  inline double nu_of(const Rxn& r, int s) const {    // stoichiometric coefficient of solute s
    for (int i = 0; i < r.nr; ++i) if (r.rspec[i] == s) return (double)r.rnu[i];
    return 0.0;
  }
  inline double nuc_bound(int j) const {             // fraction of the eligible sites that may nucleate per step
    const double pn = rxns[j].nuc_pn > 0.0 ? rxns[j].nuc_pn : (p_nuc > 0.0 ? p_nuc : p_max);
    return pn;
  }
  // net dissolution of a precipitation pair: `events` solid cells over its interface sites,
  // releasing the pair's solutes (the reactants of the precipitation reaction)
  void dissolve_events(const Rxn& r, double events) {
    const long nd = n_if[r.phase];
    if (nd <= 0 || events <= 0.0) return;
    const double per = events / (double)nd;
    const uint8_t* ifc = &iface[(size_t)r.phase * ns];
    for (int x = 0; x < ns; ++x) {
      if (!ifc[x]) continue;
      long cnt = stoch_round(per);
      if (cnt <= 0) continue;
      double* npx = P(r.phase, x);
      const double rem = std::min((double)cnt, *npx);   // a sub-cell remainder dissolves whole
      *npx = std::max(*npx - (double)cnt, 0.0);
      for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] += stoch_round(rem * (double)r.rnu[q]);
    }
  }

  // explicit dissolution channel: per-site modes every DISS, uniform mode the ones without a
  // precipitation partner.  Products go to the site (per-site) or to the totals (uniform).
  void dissolve(int j, double tau_) {
    const Rxn& r = rxns[j];
    const uint8_t* ifc = &iface[(size_t)r.phase * ns];
    const double p0 = r.kpow * tau_;
    const bool mod = site_dependent(r);          // site dependent p, tabulated in apply()
    const size_t nd = mod ? dm_idx[j].size() : (size_t)ns;
    const bool uni = uniform_state();
    for (size_t i = 0; i < nd; ++i) {
      const int x = mod ? dm_idx[j][i] : (int)i;
      if (!mod && !ifc[x]) continue;
      long cnt = draw(mod ? dm_p[j][i] : p0);
      if (cnt <= 0) continue;
      double* npx = P(r.phase, x);
      if (*npx < 1.0) cnt = 1;                      // sub-cell remainder: it goes with the last event,
      else cnt = std::min(cnt, (long)std::floor(*npx));   // otherwise the site blocks the interface for ever
      const double rem = std::min((double)cnt, *npx);   // cells actually dissolved (<= cnt)
      *npx = std::max(*npx - (double)cnt, 0.0);
      for (int q = 0; q < r.np; ++q) {
        const double n = stoch_round(rem * r.pnu[q]);
        if (uni) totals[r.pspec[q]] += n; else Ns[(size_t)r.pspec[q] * ns + x] += n;
      }
      for (int q = 0; q < r.nsp; ++q) place_solid(r.sp[q], x, stoch_round(rem * r.spn[q]));
    }
  }

  // one precipitation event of cnt cells at growth site x: thicken the site up to the room of the
  // whole site, the rest grows into an empty neighbour.  s: full site in the per-site modes -> the
  // neighbour chosen by src(); otherwise the reactants are paid by site s (per-site) or by the
  // totals (uniform).
  void grow(const Rxn& r, int x, int s, long cnt, bool uni) {
    double* npx = P(r.phase, x);
    double room = std::min(Npack[r.phase] * Nfull[r.phase] - *npx, (1.0 - fill(x)) * Nfull[r.phase]);   // packing, site room
    if (room < 0.0) room = 0.0;
    room = std::floor(room + 1e-9);
    const long inside = std::min(cnt, (long)room), outward = cnt - inside;
    *npx += (double)inside;
    if (outward > 0) {                            // the site has no more room (packing, or full):
      int y = -1;                                 // grow into s (a site with room), else a neighbour
      if (s >= 0 && fill(s) < 1.0 - 1e-9 && Np[(size_t)r.phase * ns + s] < Npack[r.phase] * Nfull[r.phase] - 1e-9) y = s;
      if (y < 0) {                                // with room for this phase (live state)
        int chosen = -1, ne = 0;
        for (int d = 0; d < 6; ++d) {
          int z = nb(x, d);
          if (fill(z) < 1.0 - 1e-9 && Np[(size_t)r.phase * ns + z] < Npack[r.phase] * Nfull[r.phase] - 1e-9 &&
              (long)(unif(rng) * (double)(++ne)) == 0) chosen = z;
        }
        y = chosen;
      }
      if (y >= 0) *P(r.phase, y) += (double)outward; else lost_solid += outward;
    }
    if (uni) for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)(cnt * r.rnu[q]);
    else for (int q = 0; q < r.nr; ++q) Ns[(size_t)r.rspec[q] * ns + s] -= (double)(cnt * r.rnu[q]);
  }

  inline double pnu_of(const Rxn& r, int s) const {    // stoichiometric coefficient of solute s among the products
    for (int i = 0; i < r.np; ++i) if (r.pspec[i] == s) return (double)r.pnu[i];
    return 0.0;
  }
  // Affinity factor of a dissolution at per-site means nb (default: the current solution): a missing
  // product gives 1 (infinite dilution: the plateau rate), Q >= K gives 0.
  double aff_g(int j, const std::vector<double>* nb = nullptr) const {
    const Rxn& r = rxns[j];
    for (int i = 0; i < r.np; ++i) {
      const double m = nb ? (*nb)[r.pspec[i]] : (n_liq > 0 ? totals[r.pspec[i]] / n_liq : 0.0);
      if (!(m > 0.0)) return 1.0;
    }
    double lnQ = 0.0;
    for (int i = 0; i < r.np; ++i) {
      const double m = nb ? (*nb)[r.pspec[i]] : totals[r.pspec[i]] / n_liq;
      lnQ += r.pnu[i] * std::log(gamma[r.pspec[i]] * xi * m);
    }
    const double u = (std::log(r.Keq_T) - lnQ) / r.s_aff;
    return u > 0.0 ? 1.0 - std::exp(-std::pow(std::min(u, 50.0), r.r_exp)) : 0.0;
  }

  // Uniform mode, dissolution by an affinity law (same algorithm as numpy_engine._apply_uniform).
  struct Dis {
    int j = 0;
    double R = 0.0, E = 0.0;         // base rate (events / s at affinity factor 1); events of the step
    bool done = false, released = false;
    std::vector<int32_t> idx;        // interface sites ...
    std::vector<double> w;           // ... with the normalised opacity factor
    std::vector<double> rel;         // released cells per solute (after the integration)
  };
  std::vector<Dis> dis;
  std::vector<double> nbm, nb_g, nbk, Pv, P1v;    // scratch of apply_uniform: per-site means, demand
  // E events of channel d: the solid goes now, weighted by w; the solutes are released after the
  // integration.
  bool dissolve_affine(Dis& d, double E) {
    const Rxn& r = rxns[d.j];
    d.E = E;
    d.done = true;
    if (!(E > 0.0) || d.idx.empty()) return false;
    bool moved = false;
    for (size_t i = 0; i < d.idx.size(); ++i) {
      long cnt = stoch_round(E * d.w[i]);
      if (cnt <= 0) continue;
      double* npx = P(r.phase, d.idx[i]);
      double rem;
      if (*npx < 1.0) { rem = *npx; cnt = 1; }     // a sub-cell remainder dissolves whole
      else rem = std::min((double)cnt, *npx);
      *npx = std::max(*npx - (double)cnt, 0.0);
      for (int q = 0; q < r.np; ++q) d.rel[r.pspec[q]] += stoch_round(rem * r.pnu[q]);
      moved = true;
    }
    return moved;
  }

  void apply_uniform(double tau_) {
    s_tot0 = totals;                               // inventory at the start of the step
    // Dissolution by an affinity law: base rate, sites and weights; E (the events of the step) is
    // fixed per group below.  It is a SOURCE of the precipitation that consumes its products, at the
    // QUASI-STEADY composition of the step (damped fixed point): the map step-start -> step-end has
    // gain -1.5, so the step-start evaluation is a period-two sawtooth of the trace reactant whose
    // time average depends on p_max.  Without a sink the same relation keeps a long step from
    // overshooting the apparent saturation.
    dis.clear();
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind != DISS || !r.aff) continue;
      Dis d;
      d.j = j;
      d.rel.assign(nspec, 0.0);
      const uint8_t* ifc = &iface[(size_t)r.phase * ns];
      double fsum = 0.0;
      for (int x = 0; x < ns; ++x)
        if (ifc[x]) { d.idx.push_back(x); d.w.push_back(r.nblk ? block_factor(r, x) : 1.0); fsum += d.w.back(); }
      for (double& w : d.w) w /= fsum;
      d.R = r.kpow * fsum;
      dis.push_back(d);
    }
    for (int j = 0; j < nrxn; ++j) {               // phase 1: unpaired dissolution and HOMO, explicit
      const Rxn& r = rxns[j];
      if (r.kind == DISS) {
        if (!paired[j] && !r.aff) dissolve(j, tau_);
      } else if (r.kind == HOMO) {
        if (r.instant || n_liq == 0) continue;     // at equilibrium: never stepped
        const double p = rho0[j] * tau_;         // every liquid site has the same p
        const long m = (long)std::floor(p);
        long cnt = n_liq * m + binom(n_liq, p - (double)m), cap = cnt;
        for (int i = 0; i < r.nr; ++i) cap = std::min(cap, (long)std::floor(totals[r.rspec[i]] / r.rnu[i]));
        if (cap < cnt) {
          if (p > 1.0) { violated = true; continue; }   // m-times regime with too few reactants
          cnt = cap;
        }
        if (cnt <= 0) continue;
        for (int i = 0; i < r.nr; ++i) totals[r.rspec[i]] -= (double)(cnt * r.rnu[i]);
        for (int i = 0; i < r.np; ++i) totals[r.pspec[i]] += (double)(cnt * r.pnu[i]);
      }
    }
    // phase 2: every precipitation / nucleation channel, grouped by its limiting reactant
    struct Dem { int j, s; bool nuc; double D, Dl, Dd, x, ev; long n; };
    std::vector<Dem> dems;
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind != PREC) continue;
      src(r.phase);
      const int jd = diss_of[j];
      const double Dd = jd >= 0 ? rxns[jd].kpow * tau_ * (double)n_if[r.phase] : 0.0;   // partner dissolution
      if (!p_idx.empty() || Dd > 0.0) {
        const double nl = (double)p_idx.size();
        dems.push_back({j, -1, false, rho0[j] * tau_ * nl, rho_mean(j) * tau_ * nl, Dd, 0.0, 0.0, (long)nl});
      }
      if (r.nuc_mode) {
        nuc_sites(r);
        if (!n_idx.empty()) {
          const double nl = (double)n_idx.size();
          dems.push_back({j, -1, true, rnuc0[j] * tau_ * nl, rnuc0[j] * tau_ * nl, 0.0, 0.0, 0.0, (long)nl});
        }
      }
    }
    for (Dem& d : dems) {                          // limiting reactant: largest relative demand nu D / A
      const Rxn& r = rxns[d.j];
      d.x = -1.0;
      for (int q = 0; q < r.nr; ++q) {
        const int s = r.rspec[q];
        const double A = totals[s];
        double x;
        if (s_tot0[s] > 0.0) x = r.rnu[q] * d.D / s_tot0[s];
        else if (A > 0.0) x = r.rnu[q] * d.Dl / A;
        else x = d.Dl > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
        if (x > d.x) { d.x = x; d.s = s; }
      }
    }
    std::vector<int> order(dems.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dems[a].x > dems[b].x; });
    std::vector<char> done(dems.size(), 0);
    std::vector<double> D, Dd, nu, xi;
    for (size_t ii = 0; ii < order.size(); ++ii) {
      if (done[order[ii]]) continue;
      const int s = dems[order[ii]].s;
      std::vector<int> mem;                        // every demand limited by s
      for (size_t k = ii; k < order.size(); ++k) {
        if (!done[order[k]] && dems[order[k]].s == s) { done[order[k]] = 1; mem.push_back(order[k]); }
      }
      const int K = (int)mem.size();
      D.assign(K, 0.0); Dd.assign(K, 0.0); nu.assign(K, 0.0); xi.assign(K, 0.0);
      Pv.assign(K, 0.0); P1v.assign(K, 0.0);
      for (int a = 0; a < K; ++a) {
        const Dem& d = dems[mem[a]];
        Dd[a] = d.Dd;
        nu[a] = nu_of(rxns[d.j], s);                // nu_k(s)
      }
      // Dissolution by an affinity law whose product s is the limiting reactant of this group: first
      // guess from the composition now
      std::vector<int> feed;
      double e0 = 0.0;
      for (size_t di = 0; di < dis.size(); ++di) {
        Dis& d = dis[di];
        if (d.done) continue;
        const double nu_d = pnu_of(rxns[d.j], s);
        if (nu_d > 0.0) { feed.push_back((int)di); d.E = d.R * tau_ * aff_g(d.j); e0 += nu_d * d.E; }
      }
      // With nothing of s in solution the inventory is floored; with a source the floor is 2 % of it
      // (an exactly empty inventory would else need 1e6 sub-steps; the cap in the growth apportioning
      // keeps the books exact).  nb = per-site means at the start of the integration; nucleation demands
      // are capped at the start.
      const double save = totals[s];
      const double A = std::max(std::max(totals[s], 0.02 * e0), 1e-9);
      if (totals[s] < A) totals[s] = A;
      nbm.assign(nspec, 0.0);
      for (int q = 0; q < nspec; ++q) nbm[q] = totals[q] / n_liq;
      for (int a = 0; a < K; ++a) {
        const Dem& d = dems[mem[a]];
        if (d.nuc) D[a] = std::min(d.D, nuc_bound(d.j) * (double)d.n);
      }
      totals[s] = save;
      // demand(g) -> (Pv, P1v): the demand of the group on s over the step if a fraction g of it were
      // left, and its derivative.  A precipitation channel is evaluated by exact mass action at the
      // composition where each of its other reactants has been consumed in its stoichiometric
      // proportion to s, N_q = N_q0 - (nu_q / nu_s) (1 - g) N_s0 -- a reactant absent from the solution
      // exists only in that proportion, N_q = (nu_q / nu_s) g N_s0.  That is the power g^(sum of nu)
      // when the reactants of a pair really track each other (CH in water: the relaxation to K is exact)
      // and first order in g when the others are abundant (silicate limiting a C-S-H); with the total
      // order always, a C-S-H would seem to stop while silicate is still there.  A nucleation channel:
      // nu(s) times its capped demand, first order in g.
      auto demand = [&](double g) {
        std::fill(Pv.begin(), Pv.end(), 0.0);
        std::fill(P1v.begin(), P1v.end(), 0.0);
        nb_g = nbm;
        nb_g[s] = nbm[s] * g;
        for (int a = 0; a < K; ++a) {
          const Dem& d = dems[mem[a]];
          const Rxn& r = rxns[d.j];
          if ((d.nuc && D[a] <= 0.0) || g <= 0.0) continue;
          const double nu_s = nu[a];
          if (d.nuc) {                             // its capped demand, first order in s
            Pv[a] = nu_s * D[a] * g;
            P1v[a] = nu_s * D[a];
            continue;
          }
          nbk = nb_g;
          double dlnr = nu_s / g;                  // d ln(rho) / dg
          for (int i = 0; i < r.nr; ++i) {
            const int q = r.rspec[i];
            if (q == s) continue;
            const double ratio = (double)r.rnu[i] / nu_s;
            const double nq = nbm[q] <= 0.0 ? ratio * g * nbm[s] : nbm[q] - ratio * (1.0 - g) * nbm[s];
            nbk[q] = std::max(nq, 0.0);
            if (nq > 0.0) dlnr += r.rnu[i] * ratio * nbm[s] / nq;
          }
          double rho = r.kpow * gprod[d.j];
          for (int i = 0; i < r.nr; ++i) rho *= std::pow(nbk[r.rspec[i]], r.rnu[i]);
          rho *= tau_ * (double)d.n;
          Pv[a] = nu_s * rho;
          P1v[a] = nu_s * rho * dlnr;
        }
      };
      // Integrate the group over the step (numpy_engine._apply_uniform): g = fraction of s left,
      // xi_k = events of channel k, Dd_k = expected dissolution of the partner of a pair (a source
      // the pair precipitates back at equilibrium), rel_src = release of s:
      //   d xi_k/dt = rho_k(g),   d g/dt = -(sum_k nu_k rho_k(g) - sum_k nu_k Dd_k - rel_src) / (A tau).
      // rho_k(g) comes from demand().  At each sub-step the sum is matched by one power law De g^ne
      // (value and logarithmic slope) and the decay is solved exactly; the constant sources are split
      // symmetrically (second order), the number of sub-steps follows the source strength.  A demand
      // that is (nearly) first order in g with a constant source is solved exactly, whatever the
      // stiffness -- the trace reactant limiting a C-S-H while the co-reactants are abundant, or a CH
      // pair relaxing to K.  A 15th-order ettringite precipitation at SI = 1e8, or a trace reactant
      // exhausted within the step, is a single step too.  Returns g at the end (xi accumulates).
      auto integrate = [&](double rel_src) -> double {
        if (!(A > 0.0)) return 0.0;
        double src = rel_src;
        for (int a = 0; a < K; ++a) src += nu[a] * Dd[a];
        src /= A * tau_;
        double Pt = 0.0, P1t = 0.0;
        demand(1.0);
        for (int a = 0; a < K; ++a) { Pt += Pv[a]; P1t += P1v[a]; }
        const bool linear = Pt > 0.0 && std::fabs(P1t / Pt - 1.0) < 0.02;   // g P1 / P at g = 1
        const int M = linear ? 1 : (int)std::min(1e6, std::max(8.0, std::ceil(20.0 * src * tau_)));
        const double h = tau_ / M;
        double g = 1.0;
        for (int m = 0; m < M; ++m) {
          demand(g);
          Pt = 0.0; P1t = 0.0;
          for (int a = 0; a < K; ++a) { Pt += Pv[a]; P1t += P1v[a]; }
          if (M == 1 && Pt > 0.0) {                 // (nearly) first order in g: exact with the source, whatever
            const double ne = std::max(g * P1t / Pt, 1.0);   // the stiffness -- a trace reactant limiting a C-S-H,
            const double De = Pt / std::pow(g, ne);          // a CH pair relaxing to K
            const double x = De * h / (A * tau_);            // g(t) = g e^-x + (src/k)(1 - e^-x), k = De/(A tau_),
            double phi, psi;                                 // written without g_qs = src/k: that is 1e200 (or
            if (x < 1e-4) {                                  // inf) for a nucleation rate just below its cliff,
              phi = 1.0 - 0.5 * x + x * x / 6.0;             // and the old form overflowed to inf x 0 = nan
              psi = 0.5 - x / 6.0 + x * x / 24.0;
            } else {
              phi = -std::expm1(-x) / x;                     // (1 - e^-x) / x
              psi = (1.0 - phi) / x;                         // (x - 1 + e^-x) / x^2
            }
            const double int_g = h * (g * phi + src * h * psi);   // int g dt over the step
            for (int a = 0; a < K; ++a) xi[a] += Pv[a] / (nu[a] * g) * int_g / tau_;
            g = g * std::exp(-x) + src * h * phi;
            continue;
          }
          g += 0.5 * src * h;
          demand(g);                                // the demand AFTER the half-kick: its matched power law
          Pt = 0.0; P1t = 0.0;                      // De g^ne is the decay of THIS sub-step
          for (int a = 0; a < K; ++a) { Pt += Pv[a]; P1t += P1v[a]; }
          if (Pt > 0.0) {
            const double ne = std::max(g * P1t / Pt, 1.0);
            const double De = Pt / std::pow(g, ne);
            double gh;
            if (ne > 1.0) gh = std::pow(std::pow(g, 1.0 - ne) + (ne - 1.0) * De * h / (A * tau_), -1.0 / (ne - 1.0));
            else gh = g * std::exp(-De * h / (A * tau_));
            for (int a = 0; a < K; ++a)              // = Pv / (nu g^ne) (g - gh) A / De: the events of channel
              xi[a] += (g - gh) * A / nu[a];        // k, int rho_k(g) dt / tau
            g = gh;
          }
          g += 0.5 * src * h;                       // no precipitation: the source alone
          if (g < 0.0) g = 0.0;
        }
        return g;
      };
      // E = R tau g at the quasi-steady composition of the step: the residual E - R tau g(end of
      // step) is monotone in E, so it is solved by bisection (a damped iteration is not reliable:
      // with no source the ODE takes the inventory to zero, where g = 1).  Then the solid is realized
      // and the realized amount is the source of the final integration.
      if (!feed.empty()) {
        double e_max = 0.0;
        for (int di : feed) e_max += dis[di].R * tau_;          // at affinity factor 1
        std::vector<double> nb_end(nspec);
        auto residual = [&](double lam) -> double {             // lam * e_max - the dissolution that the
          double src_e = 0.0;                                   // end-of-step state would give
          for (int di : feed) {
            Dis& d = dis[di];
            d.E = lam * d.R * tau_;
            src_e += pnu_of(rxns[d.j], s) * d.E;
          }
          std::fill(xi.begin(), xi.end(), 0.0);
          const double g_end = integrate(src_e);
          for (int q = 0; q < nspec; ++q) nb_end[q] = totals[q] / n_liq;
          nb_end[s] = A * g_end / n_liq;
          for (int di : feed) {
            const Rxn& r = rxns[dis[di].j];
            for (int q = 0; q < r.np; ++q)
              if (r.pspec[q] != s) nb_end[r.pspec[q]] += r.pnu[q] * dis[di].E / n_liq;
          }
          double d_new = 0.0;
          for (int di : feed) d_new += dis[di].R * tau_ * aff_g(dis[di].j, &nb_end);
          return lam * e_max - d_new;
        };
        double lo = 0.0, hi = 1.0;                  // residual is increasing: <= 0 at 0, >= 0 at 1
        for (int it = 0; it < 60; ++it) {            // tolerance on E itself (e_max = R tau is millions of
          const double mid = 0.5 * (lo + hi);        // events over a long step: a tolerance on lambda alone
          const double res = residual(mid);            // would leave thousands of events of overshoot
          if (!(res <= 0.0)) hi = mid; else lo = mid;   // (a non-finite residual must not read as "dissolve more")
          if ((hi - lo) * e_max <= std::max(1e-4 * lo * e_max, 0.01)) break;
        }
        bool moved = false;
        for (int di : feed) moved |= dissolve_affine(dis[di], 0.5 * (lo + hi) * dis[di].R * tau_);
        if (moved) update_flags();
      }
      std::fill(xi.begin(), xi.end(), 0.0);
      double rel_s = 0.0;
      for (const Dis& d : dis) rel_s += d.rel[s];
      integrate(rel_s);
      for (Dis& d : dis) {                          // the released solutes are available to the growth
        if (d.done && !d.released) {
          for (int q = 0; q < nspec; ++q) totals[q] += d.rel[q];
          d.released = true;
        }
      }
      for (int a = 0; a < K; ++a) {
        Dem& d = dems[mem[a]];
        d.ev = xi[a];
        if (d.nuc) {                               // never above the (capped) expectation
          d.ev = std::min(d.ev, D[a]);
        } else if (d.Dd > 0.0) {
          d.ev -= d.Dd;                            // pair: net of its own dissolution
        }
      }
      for (int q = 0; q < nspec; ++q) {              // the OTHER reactants must not be over-consumed
        if (q == s) continue;                        // (s was integrated, dissolution sources included)
        double need = 0.0;
        for (int a = 0; a < K; ++a) {                // net demand: growth minus what the dissolving
          const double nuq = nu_of(rxns[dems[mem[a]].j], q);   // pairs of this group release first
          if (dems[mem[a]].ev > 0.0) need += nuq * dems[mem[a]].ev;
          else if (!dems[mem[a]].nuc) need -= nuq * (-dems[mem[a]].ev);
        }
        if (need > totals[q] && need > 0.0) {
          const double f2 = std::max(totals[q], 0.0) / need;
          for (int a = 0; a < K; ++a) if (dems[mem[a]].ev > 0.0) dems[mem[a]].ev *= f2;
        }
      }
      for (int a = 0; a < K; ++a) {                  // apply
        Dem& d = dems[mem[a]];
        const Rxn& r = rxns[d.j];
        if (d.nuc) {
          if (d.ev <= 0.0) continue;
          nuc_sites(r);
          if (n_idx.empty()) continue;
          const double pn = std::min(d.ev / (double)n_idx.size(), 1.0);
          for (int x : n_idx) {
            if (!(unif(rng) < pn)) continue;
            for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)r.rnu[q];
            *P(r.phase, x) += 1.0;
            ++nucleation_events;
          }
        } else if (d.ev > 0.0) {                     // growth: apportion d.ev over the growth sites (exact
          src(r.phase);                              // in the total, never more than the reactants allow)
          if (p_idx.empty()) continue;
          const int n = (int)p_idx.size();
          double avail = std::numeric_limits<double>::infinity();
          for (int q = 0; q < r.nr; ++q) avail = std::min(avail, totals[r.rspec[q]] / (double)r.rnu[q]);
          const long total = (long)std::min(std::floor(d.ev) + (unif(rng) < d.ev - std::floor(d.ev) ? 1.0 : 0.0),   // unbiased total
                                            std::floor(std::max(avail, 0.0)));                                       // capped
          const long base = total / n, extra = total % n;
          ap_perm.resize(n); ap_plus.resize(n);
          for (int i = 0; i < n; ++i) { ap_perm[i] = i; ap_plus[i] = 0; }
          for (long k = 0; k < extra; ++k) {        // partial Fisher-Yates: the first `extra` get one more
            const int j = (int)k + (int)(unif(rng) * (double)(n - (int)k));
            std::swap(ap_perm[k], ap_perm[j]);
            ap_plus[ap_perm[k]] = 1;
          }
          for (int i = 0; i < n; ++i) {
            const long cnt = base + (ap_plus[i] ? 1 : 0);
            if (cnt > 0) grow(r, p_idx[i], p_src[i], cnt, true);
          }
        } else if (d.ev < 0.0) {                     // net dissolution of the pair
          dissolve_events(r, -d.ev);
        }
      }
    }
    bool moved = false;                             // affinity dissolution without a sink: explicit
    for (Dis& d : dis)
      if (!d.done) moved |= dissolve_affine(d, d.R * tau_ * aff_g(d.j));
    if (moved) update_flags();
    for (Dis& d : dis) {                            // solutes of a dissolution that no group consumed
      if (d.released) continue;
      for (int s = 0; s < nspec; ++s) totals[s] += d.rel[s];
      d.released = true;
    }
  }

  void apply_site(double tau_) {
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind == HOMO) {
        if (n_liq == 0) continue;
        for (int x = 0; x < ns; ++x) {
          if (isfull[x]) continue;
          const double pp = rho_site(j, x, Ns0) * tau_;
          long cnt = draw(pp), cap = cnt;
          if (cnt <= 0) continue;
          for (int i = 0; i < r.nr; ++i) cap = std::min(cap, (long)std::floor(Ns[(size_t)r.rspec[i] * ns + x] / r.rnu[i]));
          if (cap < cnt) { if (pp > 1.0) violated = true; cnt = cap; }
          if (cnt <= 0) continue;
          for (int i = 0; i < r.nr; ++i) Ns[(size_t)r.rspec[i] * ns + x] -= (double)(cnt * r.rnu[i]);
          for (int i = 0; i < r.np; ++i) Ns[(size_t)r.pspec[i] * ns + x] += (double)(cnt * r.pnu[i]);
        }
      } else if (r.kind == DISS) {
        dissolve(j, tau_);
      } else {  // PREC
        src(r.phase);
        for (size_t i = 0; i < p_idx.size(); ++i) {
          const int x = p_idx[i], s = p_src[i];
          const double pp = rho_site(j, s, Ns0) * tau_;
          long cnt = draw(pp), cap = cnt;
          if (cnt <= 0) continue;
          for (int q = 0; q < r.nr; ++q) cap = std::min(cap, (long)std::floor(Ns[(size_t)r.rspec[q] * ns + s] / r.rnu[q]));
          if (cap < cnt) { if (pp > 1.0) violated = true; cnt = cap; }
          if (cnt > 0) grow(r, x, s, cnt, false);
        }
        if (r.nuc_mode) {   // nucleation channel: one nucleus (one cell) per site and step
          nuc_sites(r);
          for (int x : n_idx) {
            const double p = rho_nuc_site(r, x, Ns0) * tau_;
            if (!(p > 0.0)) continue;                 // p >= 1: certain
            if (p < 1.0 && !(unif(rng) < p)) continue;
            bool ok = true;
            for (int q = 0; q < r.nr; ++q)
              if (Ns[(size_t)r.rspec[q] * ns + x] < (double)r.rnu[q]) ok = false;
            if (!ok) { if (p > 1.0) violated = true; continue; }
            for (int q = 0; q < r.nr; ++q) Ns[(size_t)r.rspec[q] * ns + x] -= (double)r.rnu[q];
            *P(r.phase, x) += 1.0;
            ++nucleation_events;
          }
        }
      }
    }
  }

  inline double fill(int x) const {
    double f = 0.0;
    for (int p = 0; p < nphase; ++p) f += Np[(size_t)p * ns + x] / Nfull[p];
    return f;
  }
  inline long stoch_round(double v) {           // fractional stoichiometry: floor + Bernoulli
    const long m = (long)std::floor(v);
    return m + (unif(rng) < v - (double)m ? 1 : 0);
  }
  long long lost_solid = 0;                     // solid cells that could not be placed anywhere
  void place_solid(int q, int x, long n) {      // in situ up to capacity, then outward into neighbours
    double room = std::floor((1.0 - fill(x)) * Nfull[q] + 1e-9);
    if (room < 0.0) room = 0.0;
    const long inside = std::min(n, (long)room);
    Np[(size_t)q * ns + x] += (double)inside;
    n -= inside;
    int cand[6];
    while (n > 0) {
      int nc = 0;
      for (int d = 0; d < 6; ++d) { int y = nb(x, d); if (fill(y) < 1.0 - 1e-9) cand[nc++] = y; }
      if (nc == 0) { lost_solid += n; return; }
      Np[(size_t)q * ns + cand[(long)(unif(rng) * nc)]] += 1.0;
      --n;
    }
  }

  // ---------------------------------------------------------------- the time step
  // tau is chosen so that every propensity of the CURRENT state gives p <= p_max (nucleation:
  // p_nuc).  But a step can move the system a long way: dissolution may push the solution to a
  // supersaturation at which nucleation propensities (powers of the concentration) explode.  The
  // step is therefore checked after it has been applied (no shortage of reactants in the m-times
  // regime, and every post-step propensity * tau within its bound) and, if it fails, the largest
  // acceptable tau is found by bisection between 0 and the first guess; the state of the
  // accepted attempt is restored.  Every attempt replays the same random numbers.
  double step(double t_end) {
    const bool uni = uniform_state();
    const double inf = std::numeric_limits<double>::infinity();
    update_flags();
    if (uni) update_cmean(); else update_totals();
    speciate();
    if (transport == 0 && !uni) layout();            // multinomial layout, part of the snapshot
    if (!uni) s_Ns = Ns;
    s_Np = Np; s_tot = totals; s_rng = rng; s_nuc = nucleation_events; s_lost = lost_solid;
    rho_max = rho_max_all();
    rho_nuc = nuc_ratio_all();                    // bounds tau only in the per-site modes: in uniform
    const double tau_c = std::min(rho_max > 0.0 ? p_max / rho_max : inf,   // mode the number of nuclei per
                                  (!uni && rho_nuc > 0.0) ? 1.0 / rho_nuc : inf);   // step is capped instead
    const double tau0 = std::min(std::min(tau_t, tau_c), std::min(tau_max, t_end - t));
    if (!(tau0 > 0.0)) return 0.0;
    double post = 0.0, post_n = 0.0;
    auto attempt = [&](double tau_) -> bool {
      if (!uni) Ns = s_Ns;
      Np = s_Np; totals = s_tot; rng = s_rng; nucleation_events = s_nuc; lost_solid = s_lost;
      tau = tau_;                                     // walk() uses tau
      if (transport == 1) walk();
      update_flags();                                 // flags, mean concentrations and activities belong to
      if (uni) update_cmean(); else update_totals();  // the restored state, not to the previous attempt
      speciate();
      apply(tau_);
      update_flags();
      if (uni) update_cmean(); else update_totals();
      speciate();
      post = rho_max_all();
      post_n = uni ? 0.0 : nuc_ratio_all();
      return !violated && post * tau_ <= p_max * (1.0 + 1e-9) && post_n * tau_ <= 1.0 * (1.0 + 1e-9);
    };
    double tau_used = tau0;
    if (attempt(tau0)) {
      tau_used = tau0;
    } else {
      double lo = 0.0, hi = tau0;
      bool have = false;
      for (int k = 0; k < 11; ++k) {
        const double tm = 0.5 * (lo + hi);
        if (attempt(tm)) {
          lo = tm; have = true;
          a_Np = Np; a_tot = totals; if (!uni) a_Ns = Ns; a_nuc = nucleation_events; a_lost = lost_solid; a_rho = post; a_rn = post_n;
        } else {
          hi = tm;
        }
      }
      if (have) {
        Np = a_Np; totals = a_tot; if (!uni) Ns = a_Ns; nucleation_events = a_nuc; lost_solid = a_lost;
        rho_max = a_rho; rho_nuc = a_rn;
        tau_used = lo;
      } else {                                         // even the tiniest step fails: take it anyway
        attempt(hi);
        tau_used = hi;
      }
    }
    t += tau_used; ++nsteps; tau = tau_used;
    return tau_used;
  }

  bool violated = false;
  std::vector<double> s_Ns, s_Np, s_tot;          // rollback snapshot
  std::vector<double> a_Ns, a_Np, a_tot;          // accepted attempt of the bisection
  std::mt19937_64 s_rng;
  long long s_nuc = 0, s_lost = 0, a_nuc = 0, a_lost = 0;
  double a_rho = 0.0, a_rn = 0.0;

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

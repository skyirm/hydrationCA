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
  int grow = 0;                  // PREC: end member of an ideal solid solution (Bullard 2018, Eq. 10), see set_growth
  int n_mem = 0;                 // its end members: the indices of their PREC reactions
  int mem[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double grow_k = 0.0;           // k in mol m^-2 s^-1 ...
  double grow_kp = 0.0;          // ... and k / (xi lam): events / s per site at unit driving force (finalize)
  double grow_pow = 3.0;         // dN/dt = k A (beta_Tot - 1)^grow_pow, share of end member m = beta_m / beta_Tot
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
  std::vector<long long> p_cap;                  // src(): what fits at each growth site (its room + that of its target)
  std::vector<double> rho0, rnuc0, Ns0;       // propensities at the start of the step (see apply)
  std::vector<std::vector<int32_t>> dm_idx;   // DISS with a dissolution modifier: its interface sites ...
  std::vector<std::vector<double>> dm_p;      // ... and p = rho * tau of each
  std::vector<double> s_tot0;                 // uniform mode: totals at the start of the step
  std::vector<char> paired;                   // DISS channel integrated with its PREC partner (uniform mode)
  std::vector<int> diss_of;                   // PREC channel -> its DISS partner (-1: none)
  double p_nuc = 0.0, rho_nuc = 0.0;          // default bound on rho_nuc * tau (0: p_max); max rho_nuc / bound
  int nuc_tau = 0;                           // uniform mode: the nucleation propensities bound tau too (a
                                             // burst is then resolved in time, not decided within one step)

  std::mt19937_64 rng;
  std::uniform_real_distribution<double> unif;
  std::normal_distribution<double> gauss;

  explicit Engine(unsigned long long seed) : rng(seed), unif(0.0, 1.0), gauss(0.0, 1.0) {}

  // ---------------------------------------------------------------- setup
  void setup(int nx_, int ny_, int nz_, double lam_, double xi_, double T_, int transport_, int mix_style_,
             int act_model_, double p_max_, double tau_max_ = std::numeric_limits<double>::infinity(),
             double p_nuc_ = 0.0, int nuc_tau_ = 0) {
    nx = nx_; ny = ny_; nz = nz_; lam = lam_; xi = xi_; T = T_; transport = transport_;
    mix_style = mix_style_; act_model = act_model_; p_max = p_max_; tau_max = tau_max_; p_nuc = p_nuc_;
    nuc_tau = nuc_tau_;
  }
  void add_species(double d, double z, double a) { D.push_back(d); z2.push_back(z); ka.push_back(a); }
  void add_phase(double nfull, double pack = 1.0, int permeable = 0, double tfac = 1.0) {
    Nfull.push_back(nfull); Npack.push_back(pack); perm.push_back(permeable ? 1.0 : 0.0);
    sig.push_back(tfac);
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
  // The PREC reaction j is an end member of an ideal solid solution with the PREC reactions
  // `members` (all of them, j included): common net growth law dN/dt = k A (beta_Tot - 1)^power
  // (chemistry.Growth; Bullard & Scherer 2016, Bullard et al. 2018, Eq. 10).  Call before finalize().
  void set_growth(int j, const int* members, int n, double k, double power) {
    if (j < 0 || j >= (int)rxns.size()) throw std::invalid_argument("set_growth: no such reaction");
    if (n <= 0 || n > 8) throw std::invalid_argument("set_growth: 1 to 8 end members");
    Rxn& r = rxns[j];
    r.grow = 1; r.n_mem = n; r.grow_k = k; r.grow_pow = power;
    for (int i = 0; i < 8; ++i) r.mem[i] = i < n ? members[i] : 0;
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
    resm.assign(nspec, std::vector<char>(ns, 0));
    resN.assign(nspec, std::vector<double>(ns, 0.0));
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
    // end members of a solid solution (Rxn::grow): uniform mode only; every member a PREC reaction of
    // the same group; k / (xi lam) = events / s per site at unit driving force
    for (int j = 0; j < nrxn; ++j) {
      Rxn& r = rxns[j];
      if (!r.grow) continue;
      if (!uniform_state()) throw std::invalid_argument("a solid solution (growth law) is supported in uniform mode only");
      if (r.kind != PREC || !(r.Keq_T > 0.0)) throw std::invalid_argument("a member of a solid solution must be a PREC reaction with an equilibrium constant");
      for (int m = 0; m < r.n_mem; ++m) {
        const int k = r.mem[m];
        if (k < 0 || k >= nrxn || !rxns[k].grow || rxns[k].mem[0] != r.mem[0] || rxns[k].kind != PREC)
          throw std::invalid_argument("Growth.members must list the PREC reactions of all the end members");
      }
      r.grow_kp = r.grow_k / (xi * lam);
    }
    // the interface of a phase is computed only when the phase has a reaction of its own (DISS or
    // PREC): nucleation sites look the substrates up in Np directly
    reactive.assign(nphase, 0);
    for (const Rxn& r : rxns)
      if (r.kind == DISS || r.kind == PREC) reactive[r.phase] = 1;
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

  std::vector<double> fillv, permv, invf;         // scratch of update_flags: fill of a site (all | permeable phases), 1/Nfull
  std::vector<char> hasp, reactive;              // a phase holds solid at all | takes part in reactions (finalize)
  bool flags_clean = false;                      // the flags belong to the current Np (a step ends with an update)
  void update_flags() {
    if (fillv.size() != (size_t)ns) {
      fillv.assign(ns, 0.0); permv.assign(ns, 0.0); hasp.assign(nphase, 0); invf.assign(nphase, 1.0);
      for (int p = 0; p < nphase; ++p) invf[p] = 1.0 / Nfull[p];
    }
    std::fill(hasp.begin(), hasp.end(), 0);
    n_liq = 0;
    for (int x = 0; x < ns; ++x) {              // one pass: the fill of every site from all phases
      double f = 0.0, fp = 0.0;
      for (int p = 0; p < nphase; ++p) {
        const double v = Np[(size_t)p * ns + x];
        if (v != 0.0) { hasp[p] = 1; const double q = v * invf[p]; f += q; if (perm[p] > 0.0) fp += q; }
      }
      const bool full = f >= 1.0 - 1e-9;
      isfull[x] = full;
      openv[x] = (!full || fp >= 1.0 - 1e-9) ? 1 : 0;   // pore space, or filled with PERMEABLE phases only:
      if (!full) ++n_liq;                                // ions cross it (HydratiCA transport factor > 0), so
    }                                                    // a layer of it never passivates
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
      if (!hasp[p] || !reactive[p]) {           // no solid, or no reaction of its own (an inert cap):
        std::fill(ifc, ifc + ns, (uint8_t)0);   // its interface is nobody's business
        continue;
      }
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
    // transport factor of every site (diffusion transport): 1 minus the volume fractions of the
    // phases it holds, each weighted with (1 - sigma); per bond the harmonic mean of its two sites
    bool low = false;
    for (double v : sig) low = low || v < 1.0;
    if (low) {
      if (facv.size() != (size_t)ns) { facv.assign(ns, 1.0); hcond.assign((size_t)6 * ns, 0.0); }
      std::fill(facv.begin(), facv.end(), 1.0);
      for (int p = 0; p < nphase; ++p)
        if (sig[p] < 1.0) {
          const double w = 1.0 - sig[p];
          for (int x = 0; x < ns; ++x) facv[x] -= Np[(size_t)p * ns + x] / Nfull[p] * w;
        }
      for (int x = 0; x < ns; ++x) facv[x] = std::max(facv[x], 0.0);
      for (int d = 0; d < 6; ++d)
        for (int x = 0; x < ns; ++x) {
          const double fx = facv[x], fy = facv[nb(x, d)], sum = fx + fy;
          hcond[(size_t)d * ns + x] = sum > 0.0 ? 2.0 * fx * fy / sum : 0.0;
        }
    }
    flags_clean = true;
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
      const double c = std::cbrt(f);              // f^(2/3) without pow()
      B -= r.blk_eta[k] * c * c;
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

  // ---------------------------------------------------------------- implicit diffusion (transport == 2)
  // transport="diffuse": Fickian diffusion over the step without the random-walk restriction
  // tau <= lam^2/(6 D) (same algorithm as numpy_engine._diffuse).  Per species:
  //   * reservoir sites (set_reservoir) get their fixed value;
  //   * cells sitting in a site that has become full leave for a liquid neighbour, as a hop would
  //     take them;
  //   * few hops per cell (6 tau D f_max / lam^2 <= hop_max, no reservoir): the explicit hops of the
  //     random walk, sub-cycled -- the exact stochastic dynamics, at no cost in step number;
  //   * otherwise one backward-Euler step of the lattice diffusion equation on the liquid sites
  //         (c_new - c) / tau = D / lam^2 * sum_y h_xy (c_new,y - c_new,x),
  //     no flux through full sites, reservoir sites held (Dirichlet), h_xy the harmonic mean of the
  //     transport factors of the two sites, solved by Jacobi-preconditioned conjugate gradients (no
  //     step restriction; first order in time); the mean field is then resampled by a multinomial
  //     draw, so that the counts stay integers and the total is conserved up to the unbiased rounding.
  //   Accuracy and fluctuations of the implicit branch (ARCHITECTURE.md, section 6): backward Euler is
  //   first order in time -- a mode of rate u = D |mu| / lam^2 decays by 1/(1 + u tau) per step instead
  //   of exp(-u tau), so keep u tau <~ 0.3 for the largest scale of interest, i.e. tau <~ 0.3 L^2/(pi^2 D);
  //   beyond that the step is stable but leaves 1/(1 + u tau) of the mode.  The resampling injects
  //   noise at all scales; for modes slower than the step (u tau << 1) it accumulates to
  //   1/(1 - d^2) times the single-step level, d = 1/(1 + u tau) -- negligible per site in three
  //   dimensions with more than ~ 20 sites per direction, significant in small 1D/2D systems.
  std::vector<double> sig, facv, hcond;      // transport factor per phase, per site; bond factor [6*ns]
  std::vector<std::vector<char>> resm;       // reservoir (Dirichlet) sites per species ...
  std::vector<std::vector<double>> resN;     // ... and their fixed cell counts
  std::vector<double> dv_c, dv_b, dv_x, dv_r, dv_z, dv_p, dv_q, dv_diag, dv_g, dv_out;   // scratch
  std::vector<char> dv_u;                    // unknowns of the linear system: liquid and not reservoir
  int diff_its = 0, diff_hops = 0;           // diagnostics of the last step
  static constexpr double hop_max = 6.0;

  // reservoir sites of species s: mask[x] and the cell count cells[x] held there (full sites are
  // ignored); replaces the reservoir the species had.  Call after finalize().
  int set_reservoir(int s, const unsigned char* mask, const double* cells) {
    if (s < 0 || s >= nspec) throw std::invalid_argument("set_reservoir: no such species");
    if ((int)resm.size() != nspec) throw std::invalid_argument("set_reservoir: call finalize() first");
    std::fill(resm[s].begin(), resm[s].end(), 0);
    std::fill(resN[s].begin(), resN[s].end(), 0.0);
    int n = 0;
    for (int x = 0; x < ns; ++x)
      if (mask[x] && !isfull[x]) { resm[s][x] = 1; resN[s][x] = cells[x]; Ns[(size_t)s * ns + x] = cells[x]; ++n; }
    return n;
  }
  void clear_reservoir(int s) {
    if (s >= 0 && s < (int)resm.size()) std::fill(resm[s].begin(), resm[s].end(), 0);
  }

  // conductance of every bond [6*ns] for the coefficient a = tau D / lam^2: a times the harmonic
  // mean of the transport factors of the two sites; 0 to a full site or to the site itself
  void bond(double a) {
    if (dv_g.size() != (size_t)6 * ns) dv_g.assign((size_t)6 * ns, 0.0);
    for (int d = 0; d < 6; ++d)
      for (int x = 0; x < ns; ++x) {
        const int y = nb(x, d);
        dv_g[(size_t)d * ns + x] = (isfull[x] || isfull[y] || y == x) ? 0.0
                                      : a * (hcond.empty() ? 1.0 : hcond[(size_t)d * ns + x]);
      }
  }

  // one hop of every cell of species s: each cell moves at most once, to one of the 6 neighbours
  // with the bond probabilities a * h (the sequential conditional draw of walk()); a move into a
  // full site is rejected and the cell stays
  void hop(int s, double a) {
    bond(a);
    double* av = S(s, 0);
    std::fill(buf.begin(), buf.end(), 0.0);
    for (int x = 0; x < ns; ++x) {
      long rem = (long)std::llround(av[x]);
      if (rem <= 0) { av[x] = 0.0; continue; }
      double used = 0.0;
      for (int d = 0; d < 6 && rem > 0; ++d) {
        const double g = dv_g[(size_t)d * ns + x];
        const double rest = 1.0 - used;
        const long nd = (g > 0.0 && rest > 0.0) ? binom(rem, g / rest) : 0;
        rem -= nd;
        used += g;
        if (nd > 0) {
          int y = nb(x, d);
          if (!isfull[y]) buf[y] += (double)nd; else rem += nd;   // rejected moves stay
        }
      }
      av[x] = (double)rem;
    }
    for (int x = 0; x < ns; ++x) av[x] += buf[x];
  }

  // mean cell count of species s at every site after a time tau of diffusion from the current
  // state, as the transport step computes it before the resampling: one backward-Euler step of the
  // lattice diffusion equation (see above) on the liquid sites that are not reservoirs, solved by
  // Jacobi-preconditioned conjugate gradients; returns the number of iterations.  Full sites are 0
  // in the result, reservoir sites their fixed value.  Nothing is modified.
  int diffuse_field(int s, double tau, double* out) {
    if (dv_c.size() != (size_t)ns) {
      dv_c.assign(ns, 0.0); dv_b.assign(ns, 0.0); dv_x.assign(ns, 0.0); dv_r.assign(ns, 0.0); dv_z.assign(ns, 0.0);
      dv_p.assign(ns, 0.0); dv_q.assign(ns, 0.0); dv_diag.assign(ns, 0.0); dv_u.assign(ns, 0);
    }
    const double* c0 = &Ns[(size_t)s * ns];
    for (int x = 0; x < ns; ++x) {
      const bool res = resm[s][x] != 0 && !isfull[x];
      dv_c[x] = res ? resN[s][x] : (isfull[x] ? 0.0 : c0[x]);
      dv_u[x] = (!isfull[x] && !res) ? 1 : 0;
    }
    int its = 0;
    const bool solve = D[s] > 0.0 && tau > 0.0;      // otherwise the state is returned unchanged
    if (solve) {
      bond(tau * D[s] / (lam * lam));
      for (int x = 0; x < ns; ++x) {                  // (I - L) x = c, the reservoir neighbours to the rhs
        double gs = 0.0, b = 0.0;
        for (int d = 0; d < 6; ++d) {
          const double g = dv_g[(size_t)d * ns + x];
          gs += g;
          const int y = nb(x, d);
          if (!dv_u[y] && !isfull[y]) b += g * dv_c[y];
        }
        dv_diag[x] = 1.0 + gs;
        dv_b[x] = dv_u[x] ? dv_c[x] + b : 0.0;
      }
      auto apply = [&](const double* v, double* q) {  // (I - L) v, v = 0 outside the unknowns
        for (int x = 0; x < ns; ++x) {
          if (!dv_u[x]) { q[x] = 0.0; continue; }
          double acc = dv_diag[x] * v[x];
          for (int d = 0; d < 6; ++d) acc -= dv_g[(size_t)d * ns + x] * v[nb(x, d)];
          q[x] = acc;
        }
      };
      for (int x = 0; x < ns; ++x) dv_x[x] = dv_u[x] ? dv_b[x] / dv_diag[x] : 0.0;
      apply(dv_x.data(), dv_q.data());
      double bn = 0.0, rz = 0.0;
      for (int x = 0; x < ns; ++x) { dv_r[x] = dv_b[x] - dv_q[x]; bn += dv_b[x] * dv_b[x]; }
      bn = std::sqrt(bn);
      if (bn > 0.0) {
        for (int x = 0; x < ns; ++x) { dv_z[x] = dv_r[x] / dv_diag[x]; dv_p[x] = dv_z[x]; rz += dv_r[x] * dv_z[x]; }
        for (its = 1; its <= 20000; ++its) {
          apply(dv_p.data(), dv_q.data());
          double pq = 0.0;
          for (int x = 0; x < ns; ++x) pq += dv_p[x] * dv_q[x];
          if (!(pq > 0.0)) break;
          const double alpha = rz / pq;
          double rr = 0.0;
          for (int x = 0; x < ns; ++x) {
            dv_x[x] += alpha * dv_p[x];
            dv_r[x] -= alpha * dv_q[x];
            rr += dv_r[x] * dv_r[x];
          }
          if (std::sqrt(rr) <= 1e-10 * bn) break;
          double rzn = 0.0;
          for (int x = 0; x < ns; ++x) { dv_z[x] = dv_r[x] / dv_diag[x]; rzn += dv_r[x] * dv_z[x]; }
          for (int x = 0; x < ns; ++x) dv_p[x] = dv_z[x] + (rzn / rz) * dv_p[x];
          rz = rzn;
        }
      }
      if (its > diff_its) diff_its = its;
    }
    for (int x = 0; x < ns; ++x) out[x] = (solve && dv_u[x]) ? std::max(dv_x[x], 0.0) : dv_c[x];
    return its;
  }

  // the transport step of transport="diffuse" (see the comment above)
  void diffuse(double tau_) {
    diff_its = diff_hops = 0;
    if (dv_out.size() != (size_t)ns) dv_out.assign(ns, 0.0);
    for (int s = 0; s < nspec; ++s) {
      if (D[s] <= 0.0 || !(tau_ > 0.0)) continue;
      double* av = S(s, 0);
      int nres = 0;
      for (int x = 0; x < ns; ++x)
        if (resm[s][x] && !isfull[x]) { av[x] = resN[s][x]; ++nres; }
      for (int x = 0; x < ns; ++x) {                 // cells in a site that is now full leave it
        if (!isfull[x] || av[x] < 0.5) continue;
        long R = (long)std::llround(av[x]);
        int liq[6], L = 0;
        for (int d = 0; d < 6; ++d) { int y = nb(x, d); if (!isfull[y]) liq[L++] = y; }
        if (L == 0 || R <= 0) continue;
        av[x] = 0.0;
        for (int k = 0; k < L; ++k) { long n = (k == L - 1) ? R : binom(R, 1.0 / L); av[liq[k]] += (double)n; R -= n; }
      }
      const double a0 = tau_ * D[s] / (lam * lam);
      double fmax = 1.0;
      if (!hcond.empty()) for (int x = 0; x < ns; ++x) if (!isfull[x]) fmax = std::max(fmax, facv[x]);
      if (nres == 0 && 6.0 * a0 * fmax <= hop_max) {
        int m = (int)std::ceil(6.0 * a0 * fmax);
        if (m < 1) m = 1;
        for (int k = 0; k < m; ++k) hop(s, a0 / m);
        diff_hops = std::max(diff_hops, m);
        continue;
      }
      diffuse_field(s, tau_, dv_out.data());
      double tot = 0.0;                               // multinomial resampling of the mean field
      for (int x = 0; x < ns; ++x) if (dv_u[x]) tot += dv_out[x];
      const double fl = std::floor(tot);
      long R = (long)fl + (unif(rng) < tot - fl ? 1 : 0);
      std::fill(av, av + ns, 0.0);
      for (int x = 0; x < ns; ++x) if (resm[s][x] && !isfull[x]) av[x] = resN[s][x];
      if (R > 0 && tot > 0.0) {
        int last = -1;
        for (int x = ns - 1; x >= 0; --x) if (dv_u[x]) { last = x; break; }
        double pre = tot;
        for (int x = 0; x <= last; ++x) {
          if (!dv_u[x]) continue;
          const long cnt = (x == last || pre <= 0.0) ? R : binom(R, std::min(dv_out[x] / pre, 1.0));
          av[x] = (double)cnt;
          R -= cnt;
          pre -= dv_out[x];
        }
      }
    }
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
  void src(int phase) {   // interface sites of `phase` (same rule as numpy_engine._src) with, for each,
    p_idx.clear(); p_src.clear(); p_cap.clear();   // the site that receives its precipitation and how much fits there
    const uint8_t* ifc = &iface[(size_t)phase * ns];
    for (int x = 0; x < ns; ++x) {
      if (!ifc[x]) continue;
      long cap = 0;
      const int y = target(phase, x, &cap);
      if (y >= 0) { p_idx.push_back(x); p_src.push_back(y); p_cap.push_back(cap); }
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
  std::vector<int> ap_act, ap_res;                   // growth apportioning (apply_uniform): the sites with room
  std::vector<char> ap_plus;
  std::vector<long long> ap_got;                    // ... and what each has received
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
    if (uniform_state()) {                       // one number for all sites: skip the scan when the rate
      const double rn = rho_nuc_mean(r);         // is negligible -- its bound on tau, p_nuc / rho_nuc,
      const double pn = r.nuc_pn > 0.0 ? r.nuc_pn : (p_nuc > 0.0 ? p_nuc : p_max);   // beyond 1e6 s
      if (!(rn > 0.0) || pn / rn > 1e6) return 0.0;
      nuc_sites(r);                              // ... but only eligible sites can nucleate
      return n_idx.empty() ? 0.0 : rn;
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
  double rho_max_all(bool after_step = false) {
    double rm = 0.0;
    const bool uni = uniform_state();
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind == DISS) {
        if (uni && paired[j]) continue;
        if (after_step && uni && r.aff) continue;   // integrated exactly within the step: its propensity may
                                                      // rise while C-S-H spreads; the next tau follows it
        if (site_dependent(r)) {          // site dependent: layer modifier, affinity law, opacity model
          const uint8_t* ifc = &iface[(size_t)r.phase * ns];
          const double g0 = (uni && r.aff) ? aff_factor(r, 0) : -1.0;   // uniform mode: one affinity factor
          for (int x = 0; x < ns; ++x)                                 // for all sites (the mean composition)
            if (ifc[x]) {
              double f = g0 >= 0.0 ? g0 * (r.nblk ? block_factor(r, x) : 1.0) : diss_factor(r, x);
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
      const double g0 = (uniform_state() && r.aff) ? aff_factor(r, 0) : -1.0;   // uniform mode: one affinity
      for (int x = 0; x < ns; ++x)                                             // factor for all sites
        if (ifc[x]) {
          double f = g0 >= 0.0 ? g0 * (r.nblk ? block_factor(r, x) : 1.0) : diss_factor(r, x);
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
    flags_clean = false;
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
    flags_clean = false;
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

  // cells of `phase` that still fit at x: up to the packing fraction and the free volume of the whole site
  inline long room_for(int phase, int x) const {
    double room = std::min(Npack[phase] * Nfull[phase] - Np[(size_t)phase * ns + x], (1.0 - fill(x)) * Nfull[phase]);
    if (room < 0.0) room = 0.0;
    return (long)std::floor(room + 1e-9);
  }

  // one precipitation event of cnt cells (never more than the capacity of the site, see src()) at growth
  // site x: thicken the site up to the room of the whole site; what does not fit goes to the site s
  // that src() chose for it (the neighbour with the most room, target()) while it has room, then to a
  // neighbour with room, chosen with a probability proportional to it; what no neighbour can hold is
  // not executed at all -- its reactants stay in solution.  Returns the number of cells placed.  uni:
  // the reactants are paid by the totals; otherwise by site s.
  long grow(const Rxn& r, int x, int s, long cnt, bool uni) {
    double* npx = P(r.phase, x);
    const long inside = std::min(cnt, room_for(r.phase, x)), outward = cnt - inside;
    *npx += (double)inside;
    long left = outward;
    if (left > 0 && s >= 0 && s != x) {                 // the neighbour chosen for this site
      const long put = std::min(left, room_for(r.phase, s));
      *P(r.phase, s) += (double)put;
      left -= put;
    }
    while (left > 0) {                                  // elsewhere: a neighbour with room, chosen with a
      double tot = 0.0;                                 // probability proportional to its room
      long rm[6];
      for (int d = 0; d < 6; ++d) { rm[d] = room_for(r.phase, nb(x, d)); tot += (double)rm[d]; }
      if (!(tot > 0.0)) break;                          // no room anywhere: not executed
      double u = unif(rng) * tot;
      int y = -1;
      for (int d = 0; d < 6; ++d) {
        if (rm[d] <= 0) continue;
        u -= (double)rm[d];
        if (u <= 0.0) { y = nb(x, d); break; }
      }
      if (y < 0) y = nb(x, 5);
      const long put = std::min(left, room_for(r.phase, y));
      *P(r.phase, y) += (double)put;
      left -= put;
    }
    const long placed = cnt - left;
    flags_clean = false;
    if (uni) for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)(placed * r.rnu[q]);
    else for (int q = 0; q < r.nr; ++q) Ns[(size_t)r.rspec[q] * ns + s] -= (double)(placed * r.rnu[q]);
    return placed;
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
  std::vector<double> nbm, nb_g, nbk, nb_end, Pv, P1v;   // scratch of apply_uniform: per-site means, demand
  std::vector<double> ss_b, ss_l;                        // scratch: a solid solution's end members (beta, d ln beta / dg)
  std::vector<char> ss_mark;                             // scratch: the union of the growth sites of a solid solution
  std::vector<int32_t> ss_u;                             // that union ...
  std::vector<std::vector<int32_t>> ss_idx, ss_src;      // ... and, per end member, its sites and event targets
  std::vector<std::vector<long long>> ss_cap;       // ... and how much can be placed at each of them
  std::vector<std::vector<int32_t>> nuc_cache;           // apply_uniform: the eligible sites of every nucleation channel
  std::vector<char> nuc_have;                            // ... valid until the solids change
  // E events of channel d: the solid goes now, weighted by w; the solutes are released after the
  // integration.
  bool dissolve_affine(Dis& d, double E) {
    const Rxn& r = rxns[d.j];
    d.E = E;
    d.done = true;
    if (!(E > 0.0) || d.idx.empty()) return false;
    flags_clean = false;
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

  // The site that receives the precipitation of `phase` at the growth site x, and how much of it can
  // be placed there: itself when it has room, otherwise the neighbouring site that is not full and has
  // the most room for it, whether or not it already holds the phase (ties at random); -1 (and 0) when
  // every neighbour is full.  An empty pore site has more room than one that already holds product, so
  // a site that is 99.9 % full grows into the open space next to it.  (Only EMPTY neighbours used to
  // be eligible, as in Bullard 2007: once the pore site above a nucleus in a full surface site had
  // received its first cell the nucleus turned to its other neighbours -- surface sites with a single
  // cell of room --, gave them one cell each, and every one of them became a full-rate growth site: a
  // chain reaction that covered the whole surface with single cells within minutes.)
  inline int target(int phase, int x, long* cap) {
    const long r = room_for(phase, x);
    if (r > 0) { *cap = r; return x; }
    int chosen = -1, ne = 0;
    long best = 0;
    for (int d = 0; d < 6; ++d) {
      int z = nb(x, d);
      if (isfull[z]) continue;
      const long rz = room_for(phase, z);
      if (rz > best) { best = rz; chosen = z; ne = 1; }
      else if (rz == best && rz > 0 && (long)(unif(rng) * (double)(++ne)) == 0) chosen = z;
    }
    *cap = best;
    return chosen;
  }
  // Growth sites of a solid solution (Rxn::grow, Bullard 2018, Eq. 10): every interface site of any of
  // its end members -- a site counts once, whatever its composition -- and for each end member the site
  // that receives its precipitation events (target) and how much can be placed there
  void ss_sites(const Rxn& r) {
    if (ss_mark.size() != (size_t)ns) ss_mark.assign(ns, 0);
    else std::fill(ss_mark.begin(), ss_mark.end(), 0);
    for (int m = 0; m < r.n_mem; ++m) {
      const uint8_t* ifc = &iface[(size_t)rxns[r.mem[m]].phase * ns];
      for (int x = 0; x < ns; ++x) if (ifc[x]) ss_mark[x] = 1;
    }
    ss_u.clear();
    for (int x = 0; x < ns; ++x) if (ss_mark[x]) ss_u.push_back(x);
    ss_idx.assign(r.n_mem, std::vector<int32_t>());
    ss_src.assign(r.n_mem, std::vector<int32_t>());
    ss_cap.assign(r.n_mem, std::vector<long long>());
    for (int m = 0; m < r.n_mem; ++m) {
      const int ph = rxns[r.mem[m]].phase;
      for (int x : ss_u) {
        long cap = 0;
        const int y = target(ph, x, &cap);
        if (y >= 0) { ss_idx[m].push_back(x); ss_src[m].push_back(y); ss_cap[m].push_back(cap); }
      }
    }
  }

  // Uniform mode, precipitation / nucleation channels (same algorithm as numpy_engine._apply_uniform).
  // Every channel is allocated JOINTLY, per limiting reactant, by integrating a small ODE over the
  // step.  The end members of a solid solution (Rxn::grow) form ONE group: common driving force
  // (beta_Tot - 1)^power, share beta_k / beta_Tot of end member k, a signed net rate (dissolution
  // below beta_Tot = 1).  Near saturation the order in g of such a demand diverges, so the matched
  // power law is evaluated as gh = g (1 + y)^(-1/(ne - 1)), y = (ne - 1) X / g, never g^(1 - ne).
  void apply_uniform(double tau_) {
    s_tot0 = totals;                               // inventory at the start of the step
    // Dissolution by an affinity law: base rate, sites and weights; E (the events of the step) is
    // fixed per group below.  It is a SOURCE of the precipitation that consumes its products, at the
    // QUASI-STEADY composition of the step (bisection on the monotone residual): the map step-start
    // -> step-end has gain -1.5, so a step-start evaluation is a period-two sawtooth of the trace
    // reactant whose time average depends on p_max.  Without a sink the same relation keeps a long
    // step from overshooting the apparent saturation.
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
    auto nl0 = [&]() { return n_liq > 0 ? (double)n_liq : 1.0; };   // the live count: dissolution can make sites liquid
    auto ipow = [](double a, int n) { double b = 1.0; while (n-- > 0) b *= a; return b; };   // integral power: the
    auto beta_nb = [&](int j, const std::vector<double>& nb) -> double {                      // stoichiometric coefficients
      double b = 1.0;                                                                        // (no transcendental calls)
      const Rxn& r = rxns[j];
      for (int i = 0; i < r.nr; ++i) b *= ipow(gamma[r.rspec[i]] * xi * nb[r.rspec[i]], r.rnu[i]);
      return b / r.Keq_T;
    };
    // Within this call the growth sites of a solid solution and the eligible sites of a nucleation
    // channel are recomputed only after the solids have changed (dissolution, nuclei, growth): both
    // are full scans of the lattice and nothing else moves them.
    int ss_group = -1;                             // the solid solution whose sites ss_u holds (mem[0]); -1 none
    auto ss_ensure = [&](const Rxn& r) { if (ss_group != r.mem[0]) { ss_sites(r); ss_group = r.mem[0]; } };
    auto solids_changed = [&]() { ss_group = -1; std::fill(nuc_have.begin(), nuc_have.end(), 0); };
    auto nuc_ensure = [&](const Rxn& r, int j) {
      if (!nuc_have[j]) { nuc_sites(r); nuc_cache[j] = n_idx; nuc_have[j] = 1; }
      else n_idx = nuc_cache[j];
    };
    nuc_cache.assign(nrxn, {});
    nuc_have.assign(nrxn, 0);
    // phase 2: every precipitation / nucleation channel, grouped by its limiting reactant
    struct Dem { int j, s; bool nuc; double D, Dl, Dd, x, ev; long n; };
    std::vector<Dem> dems;
    for (int j = 0; j < nrxn; ++j) {
      const Rxn& r = rxns[j];
      if (r.kind != PREC) continue;
      if (r.grow) {                                // end member of a solid solution: one growth-site set for all
        ss_ensure(r);
        if (!ss_u.empty()) {
          auto grow_D = [&](bool start) {           // the whole group's signed demand, before the share
            nbm.assign(nspec, 0.0);
            for (int q = 0; q < nspec; ++q) nbm[q] = (start ? s_tot0[q] : totals[q]) / nl0();
            double bt = 0.0;
            for (int m = 0; m < r.n_mem; ++m) bt += beta_nb(r.mem[m], nbm);
            return r.grow_kp * tau_ * (double)ss_u.size() * std::pow(bt - 1.0, r.grow_pow);
          };
          dems.push_back({j, -1, false, grow_D(true), grow_D(false), 0.0, 0.0, 0.0, (long)ss_u.size()});
        }
      } else {
        src(r.phase);
        const int jd = diss_of[j];
        const double Dd = jd >= 0 ? rxns[jd].kpow * tau_ * (double)n_if[r.phase] : 0.0;   // partner dissolution
        if (!p_idx.empty() || Dd > 0.0) {
          const double nl = (double)p_idx.size();
          dems.push_back({j, -1, false, rho0[j] * tau_ * nl, rho_mean(j) * tau_ * nl, Dd, 0.0, 0.0, (long)nl});
        }
      }
      if (r.nuc_mode && rnuc0[j] * tau_ * (double)ns >= 1e-4) {   // fewer than 1e-4 nuclei expected even if
        nuc_ensure(r, j);                                       // every site were eligible: no scan, no channel
        if (!n_idx.empty()) {
          const double nl = (double)n_idx.size();
          dems.push_back({j, -1, true, rnuc0[j] * tau_ * nl, rnuc0[j] * tau_ * nl, 0.0, 0.0, 0.0, (long)nl});
        }
      }
    }
    for (Dem& d : dems) {                          // limiting reactant: largest relative demand nu D / A
      const Rxn& r = rxns[d.j];                    // (a net dissolution is a source: its size only)
      d.x = -1.0;
      for (int q = 0; q < r.nr; ++q) {
        const int s = r.rspec[q];
        const double A = totals[s];
        double x;
        if (s_tot0[s] > 0.0) x = r.rnu[q] * std::fabs(d.D) / s_tot0[s];
        else if (A > 0.0) x = r.rnu[q] * std::fabs(d.Dl) / A;
        else x = d.Dl > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
        if (x > d.x) { d.x = x; d.s = s; }
      }
    }
    for (size_t i = 0; i < dems.size(); ++i) {     // the end members of a solid solution are integrated
      const Rxn& r = rxns[dems[i].j];               // together: the limiting reactant of the most limiting one
      if (!r.grow || dems[i].nuc) continue;
      size_t top = i;
      for (size_t k = 0; k < dems.size(); ++k)
        if (rxns[dems[k].j].grow && rxns[dems[k].j].mem[0] == r.mem[0] && !dems[k].nuc && dems[k].x > dems[top].x) top = k;
      for (size_t k = 0; k < dems.size(); ++k)
        if (rxns[dems[k].j].grow && rxns[dems[k].j].mem[0] == r.mem[0] && !dems[k].nuc) dems[k].s = dems[top].s;
    }
    std::vector<int> order(dems.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dems[a].x > dems[b].x; });
    std::vector<char> done(dems.size(), 0);
    std::vector<double> D, Dd, nu, xi;
    std::vector<int> ch_j, ch_n;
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
      ch_j.assign(K, 0); ch_n.assign(K, 0);
      for (int a = 0; a < K; ++a) {
        const Dem& d = dems[mem[a]];
        Dd[a] = d.Dd;
        nu[a] = nu_of(rxns[d.j], s);                // nu_k(s)
        ch_j[a] = d.j;
        ch_n[a] = (int)d.n;                         // growth sites of the channel (a solid solution: all of them)
      }
      // With nothing of s in solution the inventory is floored; with a source the floor is 2 % of it
      // (an exactly empty inventory would else need 1e6 sub-steps; the cap in the growth apportioning
      // keeps the books exact).  nb = per-site means at the start of the integration; nucleation demands
      // are capped at the start.
      std::vector<int> feed;
      double e0 = 0.0;
      for (size_t di = 0; di < dis.size(); ++di) {
        Dis& d = dis[di];
        if (d.done) continue;
        const double nu_d = pnu_of(rxns[d.j], s);
        if (nu_d > 0.0) { feed.push_back((int)di); d.E = d.R * tau_ * aff_g(d.j); e0 += nu_d * d.E; }
      }
      const double A = std::max(std::max(totals[s], 0.02 * e0), 1e-9);
      nbm.assign(nspec, 0.0);
      for (int q = 0; q < nspec; ++q) nbm[q] = totals[q] / nl0();
      nbm[s] = A / nl0();
      for (int a = 0; a < K; ++a) {
        const Dem& d = dems[mem[a]];
        if (d.nuc) D[a] = std::min(d.D, nuc_bound(d.j) * (double)d.n);
      }
      // demand(g) -> (Pv, P1v): the demand of the group on s over the step if a fraction g of it were
      // left, and its derivative.  A precipitation channel is evaluated by exact mass action at the
      // composition where each of its other reactants has been consumed in its stoichiometric
      // proportion to s, N_q = N_q0 - (nu_q / nu_s) (1 - g) N_s0 -- a reactant absent from the solution
      // exists only in that proportion, N_q = (nu_q / nu_s) g N_s0.  That is the power g^(sum of nu)
      // when the reactants of a pair really track each other (CH in water: the relaxation to K is exact)
      // and first order in g when the others are abundant (silicate limiting a C-S-H); with the total
      // order always, a C-S-H would seem to stop while silicate is still there.  The end members of a
      // solid solution share the driving force (beta_Tot - 1)^power, each with its share beta_k / beta_Tot.
      // A nucleation channel: nu(s) times its capped demand, first order in g.
      nb_g.assign(nspec, 0.0);
      nbk.assign(nspec, 0.0);
      auto covar = [&](int j, double g, double* dl_out) {   // writes nbk: the co-varied composition of reaction j
        const Rxn& r = rxns[j];
        nbk = nb_g;
        double dl = 0.0;
        const double nu_s = nu_of(r, s);
        if (nu_s > 0.0) {
          dl = nu_s / g;                           // d ln(beta_j) / dg
          for (int i = 0; i < r.nr; ++i) {
            const int q = r.rspec[i];
            if (q == s) continue;
            const double ratio = (double)r.rnu[i] / nu_s;
            const double nq = nbm[q] <= 0.0 ? ratio * g * nbm[s] : nbm[q] - ratio * (1.0 - g) * nbm[s];
            nbk[q] = std::max(nq, 0.0);
            if (nq > 0.0) dl += (double)r.rnu[i] * ratio * nbm[s] / nq;
          }
        }
        *dl_out = dl;
      };
      auto demand = [&](double g) {
        std::fill(Pv.begin(), Pv.end(), 0.0);
        std::fill(P1v.begin(), P1v.end(), 0.0);
        if (!(g > 0.0)) return;
        nb_g = nbm;
        nb_g[s] = nbm[s] * g;
        ss_b.clear();
        ss_l.clear();
        for (int a = 0; a < K; ++a) {
          if (dems[mem[a]].nuc) {                  // its capped demand, first order in s
            if (D[a] > 0.0) { Pv[a] = nu[a] * D[a] * g; P1v[a] = nu[a] * D[a]; }
            continue;
          }
          const int j = ch_j[a];
          const Rxn& r = rxns[j];
          if (r.grow) {
            if (ss_b.empty()) {                    // (beta_m, d ln beta_m / dg) of every end member, once per g
              for (int m = 0; m < r.n_mem; ++m) {
                double lm = 0.0;
                covar(r.mem[m], g, &lm);
                ss_b.push_back(beta_nb(r.mem[m], nbk));
                ss_l.push_back(lm);
              }
            }
            double bt = 0.0, dbt = 0.0;
            for (size_t m = 0; m < ss_b.size(); ++m) { bt += ss_b[m]; dbt += ss_b[m] * ss_l[m]; }
            int pos = 0;                           // this end member's position in the solid solution
            while (pos < r.n_mem && r.mem[pos] != j) ++pos;
            if (bt > 0.0) {
              const double share = ss_b[pos] / bt, p = r.grow_pow;
              const double base = nu[a] * r.grow_kp * tau_ * (double)ch_n[a];
              const double d1 = std::pow(bt - 1.0, p - 1.0), d2 = std::pow(bt - 1.0, p);   // signed powers (p an integer)
              Pv[a] = base * d2 * share;
              P1v[a] = base * (p * d1 * dbt * share + d2 * share * (ss_l[pos] - dbt / bt));
            }
            continue;
          }
          double dl = 0.0;
          covar(j, g, &dl);
          double rho = r.kpow * gprod[j];
          for (int i = 0; i < r.nr; ++i) rho *= ipow(nbk[r.rspec[i]], r.rnu[i]);
          rho *= tau_ * (double)ch_n[a];
          Pv[a] = nu[a] * rho;
          P1v[a] = nu[a] * rho * dl;
        }
      };
      // Integrate the group over the step (numpy_engine._apply_uniform): g = fraction of s left,
      // xi_k = events of channel k, Dd_k = expected dissolution of the partner of a pair (a source
      // the pair precipitates back at equilibrium), rel_src = release of s:
      //   d xi_k/dt = rho_k(g),   d g/dt = -(sum_k nu_k rho_k(g) - sum_k nu_k Dd_k - rel_src) / (A tau).
      // rho_k(g) comes from demand().  A demand that is (nearly) first order in g is solved exactly
      // over the whole step, source included, whatever the stiffness -- the trace reactant limiting a
      // C-S-H, a CH pair relaxing to K.  Any other demand is integrated by the two-stage L-stable
      // SDIRK scheme (gamma = 1 - 1/sqrt 2, stiffly accurate, second order), each stage by Newton with
      // the analytic slope: the relaxation of a trace reactant to its quasi-steady value is then handled
      // however large d ln P / d ln g is (a cubic growth law near saturation: ~ 9 beta / (beta - 1) ~ 40).
      // The matched power law De g^ne used before follows only the start of a sub-step and
      // under-integrated such a demand by tens of per cent, which left the steady state at a higher
      // concentration.  The events follow from the stage values of every channel, rescaled to the
      // balance of s of the sub-step; the sub-steps resolve the source-driven change (5 % of the
      // inventory).  Returns g at the end.
      double src_of_step = 0.0;
      auto F = [&](double gv, double* f, double* df) {       // the channel demands at gv, F = src - Pt / (A tau), F'
        demand(gv);
        double pt = 0.0, p1 = 0.0;
        for (int a = 0; a < K; ++a) { pt += Pv[a]; p1 += P1v[a]; }
        const double inv = 1.0 / (A * tau_);
        *f = src_of_step - pt * inv;
        *df = -p1 * inv;
      };
      auto integrate = [&](double rel_src) -> double {
        std::fill(xi.begin(), xi.end(), 0.0);
        if (!(A > 0.0)) return 0.0;
        src_of_step = rel_src;
        for (int a = 0; a < K; ++a) src_of_step += nu[a] * Dd[a];
        src_of_step /= A * tau_;
        double Pt0 = 0.0, P1t = 0.0;
        demand(1.0);
        for (int a = 0; a < K; ++a) { Pt0 += Pv[a]; P1t += P1v[a]; }
        const bool linear = Pt0 > 0.0 && std::fabs(P1t / Pt0 - 1.0) < 0.02;   // g P1 / P at g = 1
        const int M = linear ? 1 : (int)std::min(1e6, std::max(8.0, std::ceil(20.0 * std::fabs(src_of_step) * tau_)));
        const double h = tau_ / M;
        double g = 1.0;
        if (M == 1 && Pt0 > 0.0) {                 // (nearly) first order in g: exact with the source, whatever
          const double ne = std::max(g * P1t / Pt0, 1.0);   // the stiffness -- a trace reactant limiting a C-S-H,
          const double De = Pt0 / std::pow(g, ne);          // a CH pair relaxing to K
          const double x = De * h / (A * tau_);          // g(t) = g e^-x + (src/k)(1 - e^-x), k = De/(A tau_),
          double phi, psi;                               // written without g_qs = src/k: that is 1e200 (or
          if (x < 1e-4) {                                // inf) for a nucleation rate just below its cliff,
            phi = 1.0 - 0.5 * x + x * x / 6.0;           // and the overflowed form gave inf x 0 = nan
            psi = 0.5 - x / 6.0 + x * x / 24.0;
          } else {
            phi = -std::expm1(-x) / x;                   // (1 - e^-x) / x
            psi = (1.0 - phi) / x;                       // (x - 1 + e^-x) / x^2
          }
          const double int_g = h * (g * phi + src_of_step * h * psi);   // int g dt over the step
          for (int a = 0; a < K; ++a) xi[a] += Pv[a] / (nu[a] * g) * int_g / tau_;
          g = g * std::exp(-x) + src_of_step * h * phi;
          return g;
        }
        const double gam = 1.0 - std::sqrt(0.5);      // SDIRK: G1 = g + gam h F(G1); g+ = G2 = g + (1-gam) h F(G1) + gam h F(G2)
        std::vector<double> Pa(K, 0.0), Pb(K, 0.0);
        double f, df, fa;
        for (int m = 0; m < M; ++m) {
          F(g, &f, &df);
          double G = g;
          for (int it = 0; it < 12; ++it) {           // stage 1 by Newton
            double step = (G - g - gam * h * f) / (1.0 - gam * h * df);
            if (G - step < 0.0) step = 0.5 * G;       // never below an empty inventory
            G -= step;
            if (std::fabs(step) <= 1e-10 * std::max(1.0, std::fabs(G))) break;
            F(G, &f, &df);
          }
          F(G, &f, &df);
          fa = f;
          Pa = Pv;
          double H = G;
          for (int it = 0; it < 12; ++it) {           // stage 2 by Newton, from the first stage
            double step = (H - g - (1.0 - gam) * h * fa - gam * h * f) / (1.0 - gam * h * df);
            if (H - step < 0.0) step = 0.5 * H;
            H -= step;
            if (std::fabs(step) <= 1e-10 * std::max(1.0, std::fabs(H))) break;
            F(H, &f, &df);
          }
          F(H, &f, &df);
          Pb = Pv;
          double got = 0.0;
          std::vector<double> inc(K, 0.0);
          for (int a = 0; a < K; ++a) { inc[a] = h * ((1.0 - gam) * Pa[a] + gam * Pb[a]) / (nu[a] * tau_); got += nu[a] * inc[a]; }
          const double target = A * (src_of_step * h - (H - g));             // s consumed = source - change of the inventory
          for (int a = 0; a < K; ++a) xi[a] += got * target > 0.0 ? inc[a] * target / got : inc[a];
          g = H;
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
        nb_end.assign(nspec, 0.0);
        auto residual = [&](double lam) -> double {             // lam * e_max - the dissolution that the
          double src_e = 0.0;                                   // end-of-step state would give
          for (int di : feed) {
            Dis& d = dis[di];
            d.E = lam * d.R * tau_;
            src_e += pnu_of(rxns[d.j], s) * d.E;
          }
          std::fill(xi.begin(), xi.end(), 0.0);
          const double g_end = integrate(src_e);
          for (int q = 0; q < nspec; ++q) nb_end[q] = totals[q] / nl0();
          nb_end[s] = A * g_end / nl0();
          for (int di : feed) {
            const Rxn& r = rxns[dis[di].j];
            for (int q = 0; q < r.np; ++q)
              if (r.pspec[q] != s) nb_end[r.pspec[q]] += r.pnu[q] * dis[di].E / nl0();
          }
          double d_new = 0.0;
          for (int di : feed) d_new += dis[di].R * tau_ * aff_g(dis[di].j, &nb_end);
          return lam * e_max - d_new;
        };
        // The root is near the affinity factor at the step-start composition (lam0): bracket it there.
        // A bisection from [0, 1] spent most of its evaluations far above the root, where the source is
        // hundreds of times larger and the integration needs thousands of sub-steps.
        double lam0 = 0.0;
        for (int di : feed) lam0 += dis[di].R * tau_ * aff_g(dis[di].j);
        lam0 /= e_max;
        double lo = 0.0, hi = std::min(1.0, std::max(8.0 * lam0, 1e-6));
        while (hi < 1.0 && residual(hi) <= 0.0) {   // the bracket must straddle the root (the residual is
          lo = hi;                                  // increasing); a non-finite value stops it
          hi = std::min(1.0, 8.0 * hi);
        }
        for (int it = 0; it < 60; ++it) {            // tolerance on E itself (e_max = R tau is millions of
          const double mid = 0.5 * (lo + hi);        // events over a long step: a tolerance on lambda alone
          const double res = residual(mid);            // would leave thousands of events of overshoot
          if (!(res <= 0.0)) hi = mid; else lo = mid;   // (a non-finite residual must not read as "dissolve more")
          if ((hi - lo) * e_max <= std::max(1e-4 * lo * e_max, 0.01)) break;
        }
        bool moved = false;
        for (int di : feed) moved |= dissolve_affine(dis[di], 0.5 * (lo + hi) * dis[di].R * tau_);
        if (moved) { update_flags(); solids_changed(); }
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
          nuc_ensure(r, d.j);
          if (n_idx.empty()) continue;
          const double pn = std::min(d.ev / (double)n_idx.size(), 1.0);
          bool placed = false;
          for (int x : n_idx) {
            if (!(unif(rng) < pn)) continue;
            for (int q = 0; q < r.nr; ++q) totals[r.rspec[q]] -= (double)r.rnu[q];
            *P(r.phase, x) += 1.0;
            ++nucleation_events;
            placed = true;
            flags_clean = false;
          }
          if (placed) solids_changed();
        } else if (d.ev > 0.0) {                     // growth: d.ev events over the growth sites, in equal
          if (r.grow) ss_ensure(r);                  // shares (every site that holds the phase has the full
          else src(r.phase);                         // rate), each capped at what the site and its target can
          int pos = 0;                               // hold; what the capped sites cannot take is shared out
          while (pos < r.n_mem && r.mem[pos] != d.j) ++pos;   // again among the others, and what nobody can
          const std::vector<int32_t>& gi = r.grow ? ss_idx[pos] : p_idx;   // hold is not executed at all: its
          const std::vector<int32_t>& gs = r.grow ? ss_src[pos] : p_src;   // reactants stay in solution
          const std::vector<long long>& gc = r.grow ? ss_cap[pos] : p_cap;
          if (gi.empty()) continue;
          const int n = (int)gi.size();
          double avail = std::numeric_limits<double>::infinity();
          for (int q = 0; q < r.nr; ++q) avail = std::min(avail, totals[r.rspec[q]] / (double)r.rnu[q]);
          long left = (long)std::min(std::floor(d.ev) + (unif(rng) < d.ev - std::floor(d.ev) ? 1.0 : 0.0),   // unbiased total,
                                     std::floor(std::max(avail, 0.0)));                                       // capped by the reactants
          ap_got.assign(n, 0);
          for (int it = 0; it < 64 && left > 0; ++it) {
            ap_act.clear();
            for (int i = 0; i < n; ++i) if (ap_got[i] < gc[i]) ap_act.push_back(i);
            if (ap_act.empty()) break;
            const int k = (int)ap_act.size();
            const long share = left / k, extra = left % k;
            ap_plus.assign(n, 0);
            ap_res.resize((size_t)extra);
            for (long e = 0; e < extra; ++e) ap_res[(size_t)e] = ap_act[(int)e];   // reservoir sampling:
            for (long t = extra; t < k; ++t) {                                      // `extra` distinct active sites
              const long j = (long)(unif(rng) * (double)(t + 1));                   // get one more each
              if (j < extra) ap_res[(size_t)j] = ap_act[(int)t];
            }
            for (long e = 0; e < extra; ++e) ap_plus[ap_res[(size_t)e]] = 1;
            long moved = 0;
            for (int i : ap_act) {
              const long inc = (long)std::min((long long)(share + (ap_plus[i] ? 1 : 0)), gc[i] - ap_got[i]);
              ap_got[i] += inc;
              moved += inc;
            }
            left -= moved;
            if (moved == 0) break;
          }
          bool any = false;
          for (int i = 0; i < n; ++i)
            if (ap_got[i] > 0) { grow(r, gi[i], gs[i], ap_got[i], true); any = true; }
          if (any) solids_changed();
        } else if (d.ev < 0.0) {                     // net dissolution of the pair
          dissolve_events(r, -d.ev);
          solids_changed();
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
          long cnt = draw(pp), cap = (long)std::min((long long)cnt, p_cap[i]);   // never more than the site and its target can hold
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
            flags_clean = false;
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
    flags_clean = false;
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
    if (!flags_clean) update_flags();             // a step ends with an update: the flags are those of this
                                                 // Np unless a mutator ran since (set_Np updates itself)
    if (uni) update_cmean(); else update_totals();
    speciate();
    if (transport == 0 && !uni) layout();            // multinomial layout, part of the snapshot
    if (!uni) s_Ns = Ns;
    s_Np = Np; s_tot = totals; s_rng = rng; s_nuc = nucleation_events; s_lost = lost_solid;
    rho_max = rho_max_all();
    rho_nuc = (uni && !nuc_tau) ? 0.0 : nuc_ratio_all();   // bounds tau only in the per-site modes (or with        // bounds tau only in the per-site modes: in uniform
    const double tau_c = std::min(rho_max > 0.0 ? p_max / rho_max : inf,   // mode the number of nuclei per
                                  rho_nuc > 0.0 ? 1.0 / rho_nuc : inf);         // (nuc_tau: in uniform mode too)   // step is capped instead
    const double tau0 = std::min(std::min(tau_t, tau_c), std::min(tau_max, t_end - t));
    if (!(tau0 > 0.0)) return 0.0;
    double post = 0.0, post_n = 0.0;
    auto attempt = [&](double tau_, bool again) -> bool {
      if (again) {                                   // a later attempt: back to the state of the step start
        if (!uni) Ns = s_Ns;
        Np = s_Np; totals = s_tot; rng = s_rng; nucleation_events = s_nuc; lost_solid = s_lost;
      }
      tau = tau_;                                     // walk() uses tau
      if (transport == 1) walk();
      else if (transport == 2) diffuse(tau_);
      if (again || transport != 0) {                 // flags, mean concentrations and activities belong to
        update_flags();                               // the restored state, not to the previous attempt (the
        if (uni) update_cmean(); else update_totals();   // first attempt starts from the state of the step)
      }
      speciate();
      apply(tau_);
      update_flags();
      if (uni) update_cmean(); else update_totals();
      speciate();
      post = rho_max_all(true);
      post_n = (uni && !nuc_tau) ? 0.0 : nuc_ratio_all();
      return !violated && post * tau_ <= p_max * (1.0 + 1e-9) && post_n * tau_ <= 1.0 * (1.0 + 1e-9);
    };
    double tau_used = tau0;
    if (attempt(tau0, false)) {
      tau_used = tau0;
    } else {
      double lo = 0.0, hi = tau0;
      bool have = false;
      for (int k = 0; k < 11; ++k) {
        const double tm = 0.5 * (lo + hi);
        if (attempt(tm, true)) {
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
        attempt(hi, true);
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

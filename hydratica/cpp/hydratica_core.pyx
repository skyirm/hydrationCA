# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cython wrapper around the C++ kernel (core.hpp).  Same semantics as numpy_engine."""
import math

import numpy as np

cimport numpy as cnp
from libcpp.vector cimport vector

cnp.import_array()


cdef extern from "core.hpp" namespace "hydratica":
    cdef cppclass Engine:
        Engine(unsigned long long seed) except +
        void setup(int, int, int, double, double, double, int, int, int, double, double, double, int)
        void add_species(double, double, double)
        void add_phase(double, double, int, double)
        int set_reservoir(int, const unsigned char*, const double*) except +
        void clear_reservoir(int)
        int diffuse_field(int, double, double*) except +
        int diff_its, diff_hops
        void add_reaction(int, int, double, int, int, int*, int*, int*, int*, double, double, int, double, double, int*, int, int*, double*, int, double, int, double, int, double, double, int*, double*, double*, int, double, double, int)
        void set_growth(int, int*, int, double, double) except +
        void finalize() except +
        void materialize()
        void update_flags()
        void update_totals()
        double rho_mean(int)
        double diss_factor_site(int, int)
        double nuc_rate_mean(int)
        double step(double)
        int ns, nspec, nphase, nrxn, n_liq
        double t, tau, tau_t, rho_max
        long long nsteps, overdraft, nucleation_events, lost_solid
        vector[double] Ns, Np, Nfull, totals
        long long solid_total(int)
        long long n_interface(int)


cdef class Core:
    cdef Engine* e

    def __cinit__(self, unsigned long long seed=0):
        self.e = new Engine(seed)

    def __dealloc__(self):
        del self.e

    # ---------------------------------------------------------------- definition
    def setup(self, int nx, int ny, int nz, double lam, double xi, double T,
              int transport, int mix_style, int act_model, double p_max, double tau_max=math.inf,
              double p_nuc=0.0, int nuc_tau=0):
        self.e.setup(nx, ny, nz, lam, xi, T, transport, mix_style, act_model, p_max, tau_max, p_nuc, nuc_tau)

    def add_species(self, double D, double z2, double ka):
        self.e.add_species(D, z2, ka)

    def add_phase(self, double nfull, double pack=1.0, int permeable=0, double transport_factor=1.0):
        self.e.add_phase(nfull, pack, permeable, transport_factor)

    def add_reaction(self, int kind, int phase, double k, rspec, rnu, pspec, pnu,
                     double K298=0.0, double dH_rx=0.0, int nuc_mode=0, double nuc_k0=0.0, double nuc_W=0.0,
                     nucph=(), sphases=(), spnu=(), double dmod=0.0, int lphase=-1, double nuc_pn=0.0,
                     int aff=0, double s_aff=0.0, double r_exp=0.0, blkph=(), blketa=(), blkpmax=(),
                     double nuc_i0=0.0, double nuc_q=0.0, int instant=0):
        cdef int rs[8]
        cdef int rn[8]
        cdef int ps[8]
        cdef int pn[8]
        cdef int nph[8]
        cdef int sph[8]
        cdef double spn[8]
        cdef int bph[8]
        cdef double bet[8]
        cdef double bpm[8]
        cdef int i, nr = len(rspec), np_ = len(pspec), nn = len(nucph), ns_ = len(sphases), nb_ = len(blkph)
        for i in range(8):
            rs[i] = rn[i] = ps[i] = pn[i] = nph[i] = sph[i] = bph[i] = 0
            spn[i] = bet[i] = bpm[i] = 0.0
        for i in range(nr):
            rs[i] = rspec[i]; rn[i] = rnu[i]
        for i in range(np_):
            ps[i] = pspec[i]; pn[i] = pnu[i]
        for i in range(nn):
            nph[i] = nucph[i]
        for i in range(ns_):
            sph[i] = sphases[i]; spn[i] = spnu[i]
        for i in range(nb_):
            bph[i] = blkph[i]; bet[i] = blketa[i]; bpm[i] = blkpmax[i]
        self.e.add_reaction(kind, phase, k, nr, np_, rs, rn, ps, pn, K298, dH_rx, nuc_mode, nuc_k0, nuc_W, nph, nn,
                            sph, spn, ns_, dmod, lphase, nuc_pn, aff, s_aff, r_exp, bph, bet, bpm, nb_,
                            nuc_i0, nuc_q, instant)

    def set_growth(self, int j, members, double k, double power=3.0):
        """The PREC reaction j is an end member of an ideal solid solution with the PREC reactions
        `members` (chemistry.Growth): dN/dt = k A (beta_Tot - 1)^power, k in mol m^-2 s^-1."""
        cdef int mm[8]
        cdef int i, n = len(members)
        if n <= 0 or n > 8:
            raise ValueError("1 to 8 end members")
        for i in range(8):
            mm[i] = 0
        for i in range(n):
            mm[i] = members[i]
        self.e.set_growth(j, mm, n, k, power)

    def finalize(self):
        self.e.finalize()

    # ---------------------------------------------------------------- state transfer
    def get_Ns(self):
        self.e.materialize()                     # per-site arrays are stale in uniform mode
        arr = np.empty((self.e.nspec, self.e.ns), dtype=np.float64)
        cdef double[:, ::1] v = arr
        cdef int s, x
        for s in range(self.e.nspec):
            for x in range(self.e.ns):
                v[s, x] = self.e.Ns[<Py_ssize_t>s * self.e.ns + x]
        return arr

    def set_Ns(self, const double[:, ::1] a):
        if a.shape[0] != self.e.nspec or a.shape[1] != self.e.ns:
            raise ValueError(f"Ns must have shape (nspec, ns) = ({self.e.nspec}, {self.e.ns})")
        cdef int s, x
        for s in range(self.e.nspec):
            for x in range(self.e.ns):
                self.e.Ns[<Py_ssize_t>s * self.e.ns + x] = a[s, x]
        self.e.update_flags()
        self.e.update_totals()

    def get_Np(self):
        arr = np.empty((self.e.nphase, self.e.ns), dtype=np.float64)
        cdef double[:, ::1] v = arr
        cdef int p, x
        for p in range(self.e.nphase):
            for x in range(self.e.ns):
                v[p, x] = self.e.Np[<Py_ssize_t>p * self.e.ns + x]
        return arr

    def set_Np(self, const double[:, ::1] a):
        if a.shape[0] != self.e.nphase or a.shape[1] != self.e.ns:
            raise ValueError(f"Np must have shape (nphase, ns) = ({self.e.nphase}, {self.e.ns})")
        cdef int p, x
        for p in range(self.e.nphase):
            for x in range(self.e.ns):
                self.e.Np[<Py_ssize_t>p * self.e.ns + x] = a[p, x]
        self.e.update_flags()

    def get_totals(self):
        return np.array([self.e.totals[i] for i in range(self.e.nspec)], dtype=np.float64)

    # ---------------------------------------------------------------- diffusion transport
    def set_reservoir(self, int s, mask, cells):
        """Reservoir (Dirichlet) sites for species s (transport="diffuse"): held at cells[x] cells at
        the sites where mask[x] is set (full sites are ignored).  Arrays of length ns."""
        m = np.ascontiguousarray(mask, dtype=np.uint8).ravel()
        v = np.ascontiguousarray(cells, dtype=np.float64).ravel()
        cdef const unsigned char[::1] mv = m
        cdef const double[::1] vv = v
        return self.e.set_reservoir(s, &mv[0], &vv[0])

    def clear_reservoir(self, int s):
        self.e.clear_reservoir(s)

    def diffuse_field(self, int s, double tau):
        """Mean field of species s after a time tau of diffusion from the current state, before the
        resampling (one backward-Euler step of the lattice diffusion equation)."""
        out = np.empty(self.e.ns)
        cdef double[::1] o = out
        self.e.diffuse_field(s, tau, &o[0])
        return out

    @property
    def diff_its(self):
        """Conjugate-gradient iterations of the last diffusion step (0: explicit hops were used)."""
        return self.e.diff_its

    @property
    def diff_hops(self):
        """Sub-cycled hops of the last diffusion step (0: the implicit step was used)."""
        return self.e.diff_hops

    # ---------------------------------------------------------------- run
    def step(self, double t_end):
        return self.e.step(t_end)

    def rho_mean(self, int j):
        """Propensity of reaction j from the mean concentrations (uniform mode)."""
        return self.e.rho_mean(j)

    def diss_factor_site(self, int j, int x):
        """Site factor on the dissolution propensity j at site x (affinity law x opacity model)."""
        return self.e.diss_factor_site(j, x)

    def nuc_rate_mean(self, int j):
        """Nucleation propensity of the PREC reaction j from the mean concentrations (uniform mode)."""
        return self.e.nuc_rate_mean(j)

    def solid_total(self, int p):
        return self.e.solid_total(p)

    def n_interface(self, int p):
        return self.e.n_interface(p)

    @property
    def t(self):
        return self.e.t

    @property
    def tau(self):
        return self.e.tau

    @property
    def tau_t(self):
        return self.e.tau_t

    @property
    def rho_max(self):
        return self.e.rho_max

    @property
    def nsteps(self):
        return self.e.nsteps

    @property
    def overdraft(self):
        return self.e.overdraft

    @property
    def nucleation_events(self):
        return self.e.nucleation_events

    @property
    def lost_solid(self):
        return self.e.lost_solid

    @property
    def n_liq(self):
        return self.e.n_liq

    @property
    def ns(self):
        return self.e.ns

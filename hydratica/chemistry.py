"""Chemical definitions and thermochemistry helpers for the HydratiCA re-implementation.

All quantities are SI:
    concentration   mol m^-3            (1 mol/L = 1000 mol m^-3)
    length          m
    rate constants  HOMO: (mol m^-3)^(1-n) s^-1           n = reaction order
                    DISS: mol m^-2 s^-1                   rate per unit area == k
                    PREC: rate = k * prod(a_i^nu_i), a_i on the mol m^-3 scale
    K               equilibrium constant with activities on the mol m^-3 scale
                    (use from_molL_scale to convert a K tabulated on the mol/L scale)

Conventions follow Bullard, Modelling Simul. Mater. Sci. Eng. 15 (2007) 711-738:
  * equilibrium constants are never entered directly: the reverse rate constant is
    obtained from k_rev(T) = k_fwd(T) / K(T), which makes detailed balance exact
    for any temperature (Eqs. 36, 40-42).
"""
from dataclasses import dataclass, field
from typing import Dict
import math

R = 8.314462618  # J mol^-1 K^-1

HOMO, DISS, PREC = 0, 1, 2


@dataclass
class Solute:
    name: str
    charge: int = 0
    D: float = 0.0            # tracer diffusivity, m^2 s^-1 (used by the random-walk and diffusion transport)
    kielland_a: float = 3.0   # ion-size parameter (Angstrom) for extended Debye-Hueckel


@dataclass
class Phase:
    name: str
    molar_volume: float       # m^3 mol^-1
    packing: float = 1.0      # solid fraction a site may reach by precipitation of this phase (1: the
                              # site fills up; < 1: a porous product such as a C-S-H gel -- the excess
                              # grows outward, so a product layer never closes the pore space)
    permeable: bool = False   # ions can cross this solid (HydratiCA transport factor > 0).  A site that
                              # is completely filled with permeable phases counts as pore space for the
                              # interface rule of the OTHER phases: a layer of it never passivates the
                              # solid it covers (Bullard 2015: "the product layer remains permeable")
    transport_factor: float = 1.0   # sigma/sigma_0: diffusivity of ions within this phase relative to
                              # bulk water (Bullard 2008 Table I: C-S-H 0.01; 2015: 0.01 / 0.05; 2018:
                              # 0.7; dense C3S and CH 0).  Used by transport="diffuse": a site's factor is
                              # the volume-weighted mean over what it holds, and the conductance of a bond
                              # is the harmonic mean of its two sites' factors (phases in series)


@dataclass
class Affinity:
    """Dissolution rate law of Bullard, Scherer & Thomas 2015 (CCR 74:26), Eq. (2):

        dN/dt = -k A_eff [ 1 - exp( -((ln K - ln Q)/s)^r ) ]

    Q is the activity product of the dissolution reaction, K its APPARENT equilibrium constant (the
    rate vanishes at Q = K; Reaction.K298 on the mol m^-3 scale, van't Hoff in T).  s and r are
    dimensionless; r, s -> 1 gives the elementary law k (1 - Q/K)."""
    s: float
    r: float


@dataclass
class Nucleation:
    """Nucleation of the solid product of a PREC reaction.

    Bullard 2007, Eqs. 11-19 (default, k0 > 0).  A precipitation event needs a template (solid already
    present at the site).  Where there is none, a stable nucleus must form first.  Per site and unit tau:
        p_nuc = k_nuc xi^(n-1) prod_i (N_i)_nu_i                        (18)
        k_nuc = k0 exp[ -W_tilde / (T^3 (ln K)^2) ]                     (19)
        K = prod_i a_i^nu_i / K_eq  (saturation index; no nucleation for K <= 1)   (13)
    Units: W_tilde in K^3; k0 in (mol m^-3)^(1-n) s^-1, because (18) has the same form as
    the homogeneous rate law.  NOTE the paper quotes k0 = 2e11 "s^-1", which is not
    dimensionally consistent with (18); see docs/PROGRESS.md (Example 7 cannot be
    reproduced quantitatively from the paper).

    Classical nucleation theory as used by Bullard 2015 (CCR 74:26), Eqs. (9)-(12) (i0 > 0):
        rho_nuc = i0 lam^n exp[ -q / (T^3 (ln beta)^2) ],   n = 3 (homo) or 2 (hetero, per unit
    area of substrate), beta = saturation index of the nucleating phase; i0 = I_B^0 = D/Omega^(4/3)
    in m^-n s^-1, q in K^3 (tabulated; it embodies the interfacial energy and the contact angle).
    The mass-action prefactor of (18) is then not used.
    """
    k0: float = 0.0
    W_tilde: float = 0.0
    mode: str = "hetero"      # "homo": any liquid site; "hetero": liquid sites adjacent to `phases`
    phases: tuple = ()        # solid phases whose surfaces catalyse nucleation; empty = any other phase
    p_nuc: float = 0.0        # bound on rho_nuc * tau for this channel (0: the engine default): the
                              # fraction of the eligible sites that may nucleate in one step
    i0: float = 0.0           # > 0: classical nucleation theory (Bullard 2015), see above
    q: float = 0.0


@dataclass
class Growth:
    """Net growth law of the end members of an IDEAL SOLID SOLUTION (Bullard & Scherer 2016, JACS
    99:4137; Bullard et al. 2018, JACS 101:1453, Eq. 10):

        dN/dt = k A (beta_Tot - 1)^power,   beta_Tot = sum_m beta_m,   share of end member m = beta_m / beta_Tot

    beta_m = Q_m / K_m is the saturation index of end member m and `members` lists the PREC
    reactions of all of them (reaction indices); every member carries the same Growth object.
    A is the area of every lattice site that holds any end member (a site counts once, whatever
    its composition) and each precipitated cell of end member m consumes the reactants of
    reaction members[m].  The law is taken as a NET rate: beta_Tot < 1 dissolves the solid in the
    proportions of its end members (the paper gives the law for growth only).  Uniform mode only;
    k in mol m^-2 s^-1."""
    members: tuple
    k298: float
    power: int = 3


@dataclass
class Reaction:
    """kind HOMO: reactants (solutes) -> products (solutes), r = k * prod(a_react^nu)
                 k in (mol m^-3)^(1-n) s^-1
       kind DISS: 1 solid cell of `phase` -> products (solutes), r = k (per unit area)
       kind PREC: reactants (solutes) -> 1 solid cell of `phase`, r = k * prod(a_react^nu)
                 k in mol^(1-n) m^(3n-2) s^-1;  `nuc` enables nucleation where no template exists
    Stoichiometries are per event: one event consumes nu cells of each solute reactant and
    (dis)solves exactly ONE solid cell (a solid cell is xi*lam^3 mol of the phase).
    K298 / dH_rx are kept so that the saturation index K(T) of a nucleation can be computed."""
    kind: int
    reactants: Dict[int, int] = field(default_factory=dict)   # solute index -> nu
    products: Dict[int, int] = field(default_factory=dict)
    phase: int = -1
    k298: float = 0.0
    dH_act: float = 0.0        # activation enthalpy of this direction, J/mol
    T298: float = 298.15
    name: str = ""
    K298: float = None         # equilibrium constant (mol m^-3 scale) of the reversible pair
    dH_rx: float = 0.0         # reaction enthalpy, J/mol (van't Hoff)
    nuc: "Nucleation" = None   # only for PREC
    solid_products: Dict[int, float] = field(default_factory=dict)   # DISS: phase -> cells per event (may be fractional)
    diss_modifier: float = 0.0  # DISS: rho is multiplied by phi0 / (phi0 + phi_m), phi0 = diss_modifier,
                                # phi_m = volume fraction of the layer phase averaged over the site and
                                # its neighbours.  Bullard 2008 assumes the C3S dissolution rate to be
                                # "inversely proportional to the volume fraction of metastable C-S-H(m)"
                                # without giving the function; this is our form.
    layer_phase: int = -1        # phase whose fraction slows the dissolution; default: first solid product
    affinity: Affinity = None    # DISS: rate law of Bullard 2015, Eq. (2) (see Affinity); Q >= K -> rate 0,
                                # so the reaction has no precipitation partner.  Uniform mode integrates it
                                # as the source of the precipitation channels that consume its products.
    blocking: Dict[int, tuple] = field(default_factory=dict)
                                # DISS: opacity model of Bullard 2015, Eq. (8): {phase q: (eta, phi_max)},
                                # A_eff/A = 1 - sum_q eta min(1, (phi_q/phi_max)^(2/3)), phi_q = volume
                                # fraction of the lattice site occupied by q.  (Several phases: our sum.)
    instant: bool = False        # HOMO of the form A + B <-> C kept at equilibrium at all times (the limit
                                # k -> infinity of a fast aqueous reaction); uniform mode only
    growth: Growth = None        # PREC: this phase is an end member of a solid solution whose net growth
                                 # follows chemistry.Growth instead of mass action (no DISS partner then;
                                 # uniform mode only)

    @property
    def order(self) -> int:
        return sum(self.reactants.values())

    def k(self, T):
        return arrhenius(self.k298, self.dH_act, T, self.T298)

    def K(self, T):
        return None if self.K298 is None else vanthoff(self.K298, self.dH_rx, T)


def k_nucleation(k0, W_tilde, T, K):
    """Eq. (19).  K <= 1 (undersaturated) -> no nucleation."""
    if K <= 1.0:
        return 0.0
    if W_tilde <= 0.0:
        return k0
    return k0 * math.exp(-W_tilde / (T ** 3 * math.log(K) ** 2))


def incongruent_dissolution(phase, products: Dict[int, float], solid_products: Dict[int, float],
                            k298: float, name: str = "diss", diss_modifier: float = 0.0) -> Reaction:
    """A DISS reaction that leaves a solid residue in place, e.g. a metastable surface layer:
    1 solid cell of `phase` -> solute `products` + `solid_products` cells (all per event, fractional
    stoichiometries are rounded stochastically)."""
    return Reaction(DISS, {}, dict(products), phase, k298, 0.0, name=name,
                    solid_products=dict(solid_products), diss_modifier=diss_modifier)


def arrhenius(k_ref, dH_act, T, T_ref=298.15):
    """k(T) = k(T_ref) exp[-dH_act/R (1/T - 1/T_ref)]   (Eq. 40)."""
    return k_ref * math.exp(-dH_act / R * (1.0 / T - 1.0 / T_ref))


def vanthoff(K_ref, dH_rx, T, T_ref=298.15):
    """K(T) = K(T_ref) exp[-dH_rx/R (1/T - 1/T_ref)]   (Eq. 42)."""
    return K_ref * math.exp(-dH_rx / R * (1.0 / T - 1.0 / T_ref))


def from_molL_scale(K_L, delta_nu):
    """Convert an equilibrium constant tabulated with activities in mol/L to the mol/m^3 scale.
    delta_nu = sum(nu_products) - sum(nu_reactants)."""
    return K_L * 1000.0 ** delta_nu


def reverse(r_fwd: Reaction, K298: float, dH_rx: float = 0.0, name: str = None) -> Reaction:
    """Reverse reaction with k_rev(T) = k_fwd(T)/K(T) exactly.
    Uses dH_act(rev) = dH_act(fwd) - dH_rx  (Eq. 41: dH_-* = dH_+* - dH_rx)."""
    kind = PREC if r_fwd.kind == DISS else (DISS if r_fwd.kind == PREC else r_fwd.kind)
    return Reaction(kind=kind, reactants=dict(r_fwd.products), products=dict(r_fwd.reactants),
                    phase=r_fwd.phase, k298=r_fwd.k298 / K298, dH_act=r_fwd.dH_act - dH_rx,
                    T298=r_fwd.T298, name=name or (r_fwd.name + "_rev"), K298=K298, dH_rx=dH_rx)


def dissolution_precipitation(phase, products: Dict[int, int], k_diss298: float, dH_diss: float,
                              K298: float, dH_rx: float, name: str = "phase", nucleation=None):
    """A DISS/PREC pair sharing one solid phase, so that k_diss(T)/k_prec(T) == K(T).
    `nucleation` (a Nucleation) lets the solid form where no template exists."""
    diss = Reaction(DISS, {}, dict(products), phase, k_diss298, dH_diss, name=name + "_diss", K298=K298, dH_rx=dH_rx)
    prec = reverse(diss, K298, dH_rx, name + "_prec")
    prec.nuc = nucleation
    return diss, prec


def affinity_dissolution(phase, products: Dict[int, int], k298: float, lnK: float, s: float, r: float,
                         dH_rx: float = 0.0, dH_act: float = 0.0, blocking=None, name: str = "diss") -> Reaction:
    """Dissolution by the affinity law of Bullard 2015, Eq. (2) (see Affinity).  k298: rate at infinite
    dilution, mol m^-2 s^-1; lnK: natural logarithm of the APPARENT equilibrium constant with
    activities in mol/L; Q = prod a_i^nu_i over `products` (water is not counted: a(H2O) = 1)."""
    return Reaction(DISS, {}, dict(products), phase, k298, dH_act, name=name,
                    K298=math.exp(lnK) * 1000.0 ** sum(products.values()), dH_rx=dH_rx,
                    affinity=Affinity(s, r), blocking=dict(blocking or {}))


def cnt_nucleation(i0: float, q: float, mode: str = "hetero", phases: tuple = (), p_nuc: float = 0.0) -> Nucleation:
    """Classical nucleation theory in the form of Bullard 2015, Eqs. (9)-(12) (see Nucleation)."""
    return Nucleation(i0=i0, q=q, mode=mode, phases=tuple(phases), p_nuc=p_nuc)


def aqueous_equilibrium(reactants: Dict[int, int], products: Dict[int, int], lnK: float, dH_rx: float = 0.0,
                        name: str = "aq") -> Reaction:
    """Aqueous reaction A + B <-> C (water not counted) imposed at equilibrium: lnK of the reaction as
    written (forward: reactants -> products), activities in mol/L.  Uniform mode only."""
    return Reaction(HOMO, dict(reactants), dict(products), k298=0.0, name=name,
                    K298=math.exp(lnK) * 1000.0 ** (sum(products.values()) - sum(reactants.values())),
                    dH_rx=dH_rx, instant=True)


def solid_solution(members, k298, power=3, first=0):
    """The PREC reactions of the end members of an ideal solid solution (see Growth), sharing one
    growth law.  members: [(phase, reactants, lnK, name), ...] in the order in which they will
    appear in the reaction list, the first at index `first`; lnK with activities in mol/L."""
    g = Growth(members=tuple(range(first, first + len(members))), k298=k298, power=int(power))
    return [Reaction(PREC, dict(st), {}, ph, 0.0, 0.0, name=name,
                     K298=math.exp(lnk) * 1000.0 ** sum(st.values()), growth=g)
            for ph, st, lnk, name in members]


def check_detailed_balance(r_fwd: Reaction, r_rev: Reaction, K298: float, dH_rx: float, T):
    """Return (k_fwd/k_rev, van't Hoff K). They must agree for detailed balance."""
    return r_fwd.k(T) / r_rev.k(T), vanthoff(K298, dH_rx, T)


class Activity:
    """Activity coefficient models, all returning gamma_i for concentrations in mol m^-3.
       'ideal'  : gamma = 1
       'davies' : Davies equation (valid to I ~ 0.5 mol/L)
       'edh'    : extended Debye-Hueckel with Kielland ion-size parameters
    """

    def __init__(self, kind="ideal"):
        if kind not in ("ideal", "davies", "edh"):
            raise ValueError(kind)
        self.kind = kind

    @staticmethod
    def _AB(T):
        theta = T - 273.15
        eps = 87.74 - 0.4008 * theta + 9.398e-4 * theta ** 2 - 1.41e-6 * theta ** 3
        return 1.82e6 / (eps * T) ** 1.5, 50.3 / (eps * T) ** 0.5   # (mol/L)^-1/2, Angstrom^-1 (mol/L)^-1/2

    def ionic_strength(self, c, z2):
        """I in mol/L from concentrations c (mol m^-3) and squared charges."""
        return 0.5 * sum(zi * ci for zi, ci in zip(z2, c)) / 1000.0

    def gamma(self, c, z2, kielland_a, T):
        if self.kind == "ideal":
            return [1.0] * len(c)
        A, B = self._AB(T)
        I = self.ionic_strength(c, z2)
        sI = math.sqrt(max(I, 0.0))
        out = []
        for zi, ai in zip(z2, kielland_a):
            if zi == 0:
                out.append(1.0)
            elif self.kind == "davies":
                out.append(10.0 ** (-A * zi * (sI / (1.0 + sI) - 0.3 * I)))
            else:
                out.append(10.0 ** (-A * zi * sI / (1.0 + B * ai * sI)))
        return out

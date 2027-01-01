# Notation and words

## 1. Units and constants

Units are $\hbar=c=k_B=1$. In examples with laboratory units the constants are put back. The metric has the signature $(-+++)$, $\mathcal R$ is the Ricci scalar, and $R$ a radius. Logarithms are natural.

- Newton's constant is $G$, the Planck mass $M_{\rm Pl}=G^{-1/2}=1.2209\times10^{19}$ GeV, and the reduced Planck mass $\bar M=(8\pi G)^{-1/2}=2.435\times10^{18}$ GeV.
- $1\ {\rm GeV}^{-1}=1.973\times10^{-16}$ m $=6.582\times10^{-25}$ s, and $1$ GeV $=1.160\times10^{13}$ K.
- $T$ is a temperature. At a horizon of radius $R$ in de Sitter space $T=1/(2\pi R)$.
- Gauge couplings are $\alpha=g^2/(4\pi)$, with generators normalized to ${\rm tr}\,T^aT^b=\frac12\delta^{ab}$. $B-L$ is baryon minus lepton number, and $Q_{\rm em}=T_{3L}+T_{3R}+\frac12(B-L)$ the electric charge.

## 2. The spins

The universe consists of $N$ pairs of spins $\frac12$. Each pair has one spin of the species $A$ and one of the species $B$, and $\mathbf s_a$ is the operator of the spin $a$. $N$ has no upper limit, and $N\to\infty$ is taken where nothing else is said.

- **A pair.** Its state is $|g\rangle=(g\otimes1)|s\rangle$, where $|s\rangle$ is the singlet of its two spins and $g$ in SU(2) rotates the $A$ spin.
- **The state of the whole.** $\Phi$ is the singlet of ${\rm SU(2)}_A\times{\rm SU(2)}_B$ that is invariant under permutations of the pairs. It is unique for every even $N$, and the $A$ spins and the $B$ spins have total spin zero each.
- **Exchange.** $P_{ab}=\frac12+2\,\mathbf s_a\cdot\mathbf s_b$ exchanges two spins of one species. It is $-1$ in their singlet and $+1$ in their triplet.
- **Correlation.** $c_{ab}=-\frac43\langle\mathbf s_a\cdot\mathbf s_b\rangle$ is 1 for a singlet, $-\frac13$ for a triplet and 0 for independent spins. If the species has total spin zero, $\sum_{b\ne a}c_{ab}=1$ for every spin $a$.
- **Total spin.** The states of $k$ spins of one species are $\bigoplus_JV_J\otimes\mathcal M_J$. Rotations act on $V_J$, which has the dimension $n=2J+1$, and permutations of the spins on the multiplicity space $\mathcal M_J$, which has the dimension
$$m_J(k)=\binom k{\frac k2-J}-\binom k{\frac k2-J-1}.$$
  In chapters 2 and 3 the total spin is $j$, because $J_{ab}$ are couplings there. $|\Omega_J\rangle$ is the maximally entangled state of the multiplicity spaces of the two species.
- **Two species.** $n_A$ and $n_B$ are the dimensions $2J+1$ of the total spins of the $A$ and of the $B$ spins of a region.
- **Dynamics.** A subsystem with the density matrix $\rho$ evolves with its modular Hamiltonian $-\ln\rho$. In exchange interactions $\sum J_{ab}\,\mathbf s_a\cdot\mathbf s_b=2\sum j_{ab}(P_{ab}-\frac12)$, so that $J_{ab}=4j_{ab}$.
- **Free and coupled pairs.** The free pairs share one rotation and are together in the state $\Phi$. A coupled pair has a partner, with which its $A$ spin and its $B$ spin form singlets. $\lambda$ is the fraction of the pairs that are coupled.

## 3. Recurring symbols and local conventions

| Letter | Meaning | Chapter |
|---|---|---|
| $N$ | number of pairs of the closed system (in 4 twice the total spin, in 7 the pairs of a region, in 10 the rank of a group) | 2 |
| $\Phi$ | state of the universe | 2 |
| $\lambda$ | coupled fraction of the pairs (in 4, 5 and 7 the helicity) | 6 |
| $\varphi$ | the inflaton, $\varphi=-\sqrt6\,\bar M\ln\lambda$ (in 4 a massless scalar field, in 5 and 9 with two indices an entry of a matrix) | 6 |
| $\nu$ | number of pairs per volume | 5 |
| $\mu$ | rate at which space expands for $\lambda\to0$, $\nu=\mu/G$, for inflation $\mu=0.972\,M_4$ (in 12 and 13 the renormalization scale) | 6 |
| $M_k=1/R_k$ | scale of level $k$. $R_k$ is the radius of the patches on the section at rest with which it begins. Space then expands at the rate $0.972\,M_k$ for $k\ge1$ | 8 |
| $n_\mu$ | dimension of the horizon at the beginning of inflation, $1.46\times10^6$ | 6 |
| $n_k$ | dimension of the horizon of level $k$. $n_0=\sqrt{4\pi}=3.545$ belongs to level 0 | 8 |
| $\varsigma$ | the number $4\sqrt\pi/3=2.363$, the size $\sqrt{4\pi}$ of the first horizon over the size $\frac32$ of a spin, which is also $R_1/R_0$ | 8 |
| $\Xi_i$ | the three heavy scalar bidoublets | 9 |
| $Q$ | the charge that is zero for the quanta between the sites, $Q=Q_G+Q_{\mathcal R}$ | 9 |
| $F$, $X$ | fermion number and axial charge | 10 |
| $F(k^2)$ | probability that a fermion with the wave number $k$ exchanges its spin with a condensed one, $M_{W_R}^2/(k^2+M_{W_R}^2)$. It is always written with its argument and has nothing to do with the fermion number $F$ | 12 |
| $h$, $h_a$ | the light Higgs field, a real bidoublet $h=(\tilde H,H)$ with four components $h_a$. $H$ is the Higgs doublet | 11 |
| $\lambda_H$ | quartic coupling of the Higgs field | 11 |
| $\nu_0$ | number of unpaired spins of each species per volume at the end of level 4 | 11 |
| $M_{W_R}$, $M_N=\mu_0$ | masses of the right-handed $W$ and of the right-handed neutrinos | 11 |
| $N_{\rm b}$, $N_0$ | number of bonds of a condensed spin, and its value $3.8\times10^7$ at which bonds break as fast as they form (in 11 $n_{\rm b}$ is a number of blocks) | 11 |
| $\Gamma$ | expansion rate at which the last exchanges between blocks are completed | 11 |
| $\Gamma_\varphi$ | decay rate of the inflaton | 15 |
| $N_{\rm e}$ | number of $e$-folds | 6 |
| $\kappa$ | $-(B-L)$, in 14 (in 5 the surface gravity) | 14 |

The scales, in GeV: $M_{\rm Pl}=1.22\times10^{19}$, $1/R_2=9.25\times10^{17}$, $1/R_3=2.97\times10^{16}$, $1/R_4=3.05\times10^{13}$, $\mu=2.96\times10^{13}$, $M_{W_R}=7.05\times10^{10}$, $M_N=4.27\times10^{10}$, $1/R_5=3.22\times10^7$, $\Gamma=63.3$.

All other letters have the meaning that their chapter gives them. $a$, $f$, $q$, $u$, $w$, $x$, $\varepsilon$, $\xi$, $C$, $K$ and $S$ occur with several.

## 4. Physical terms

**Pair.** An $A$ spin and the $B$ spin that belongs to it in $\Phi$. Two $A$ spins of the condensate that form a singlet are a *condensed pair*, and a particle and an antiparticle in a loop a *loop pair*.

**Singlet.** Usually two spins of the same species with total spin zero. The *singlet of the pair* joins its $A$ and $B$ spins. The *singlet $\Phi$* is the state of the whole.

**Unpaired.** A spin is unpaired in a region if it is in no singlet with another spin of its species in this region. If a species has the total spin $J$ in a region, it has $2J$ unpaired spins there. $N_A$ and $N_B$ are the numbers of unpaired $A$ and $B$ spins. In a space of radius $R$ each of them has the energy $1/2R$. *Example:* the three $A$ spins of a full site have total spin $\frac12$. Two of them form a singlet, and one is unpaired. The same holds for its $B$ spins, so a full site has one unpaired spin of each species.

**In excess.** If $N_A\ne N_B$, one species has $|N_A-N_B|$ spins in excess. A particle has the helicity $\frac12(N_A-N_B)$, and a quark or a lepton has one spin in excess. *Example:* a full site has no spin in excess, since it has one unpaired spin of each species. A site of type $L$ has one unpaired $A$ spin and no unpaired $B$ spin, and thus one $A$ spin in excess.

**Excited.** A spin of a site is excited if it has an energy of its own in the patch of level 3, $1/2R_3$. The patch of level 2 has the energy of 5.6 such spins, which is sufficient for one couple with an unpaired spin and not for two (chapter 9). In chapters 9 and 10 $N_A$ and $N_B$ count the spins of a site, two or three of each species. For a site this gives the same difference $N_A-N_B$ as the unpaired spins. An *excited entry* is one that carries energy.

**Subsystem and complement.** A set of pairs or spins, and all others.

**Entry.** In a region with spin dimensions $n_A$ and $n_B$ the two spin labels give $n_A n_B$ combinations. For equal total spins, write $d=2J+1$. The transitions span a matrix space of dimension $d^2$. The identity leaves the frame fixed, so $d^2-1$ independent directions remain. In the geometry of chapter 5 the size of a frame of $K$ pairs is $n^2=\langle d^2\rangle-1=3K$. This is the count in $R=nL$. For a mass or coupling matrix we use the word *element*.

**Patch.** The causal patch of an observer, the region with which signals can be exchanged. In de Sitter space it is the static patch, whose radius is the inverse of the expansion rate.

**Frame.** A set of pairs that share one rotation, or the part of space formed by coupled pairs whose partners are in neighboring frames. Its radius is $nL$ and the inverse of the density of its pairs in units of $G$. It is the smallest part of space.

**Level.** One step of the recursion of chapter 8. It begins with a region of free pairs and ends when they have found partners.

**Section.** The closed three-sphere of radius $R$ on which the spins of a level are at rest. Two opposite patches fill it. Its volume is $2\pi^2R^3$, and on the average it contains one unpaired spin.

**Block.** A set of pairs that is treated as one unit. In chapters 2, 3 and 8 these are any pairs. In chapters 11 and 12 it is an unpaired spin with the sites that contribute to its gauge charges. A block has no radius and no energy density. These belong to a patch, and the counting of unpaired spins to a section.

**Site.** A couple together with the unpaired spins beside it. A site is *full* with three spins of each species, of *type L* with one $B$ spin fewer, and of *type R* with one $A$ spin fewer. A spin is unpaired at a site if it is in no singlet with another spin of the site. Space consists of couples, so there are sites everywhere, and quarks and leptons move from one to another.

**Vacuum.** The state without particles in the situation that is considered. In chapters 5 to 7 it is the state with $\lambda=1$, during level 4 the expanding state with the rate $\mu$, and from chapter 11 on the state with the condensate.

**Record.** A subsystem records a quantity if one of its observables always gives the same result.

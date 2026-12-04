import os

import flax.linen as nn
import jax.numpy as jnp

from network_parameters import P, Q

class stencil_conv1D_block(nn.Module):
    width: int
    activation: callable

    def setup(self):
        self.W = nn.Dense(features=self.width, use_bias=True)

    def __call__(self, v):
        return v + self.activation(self.W(v))

class stencil_conv1D(nn.Module):
    activation: callable   # activation des blocs denses (la projection reste linéaire)
    dv: int          # neurones du lifting au total (n_lift liftings de dv // n_lift) ; les blocs ont la largeur dv // n_lift
    n_blocks: int
    n_lift: int = 2  # nombre de liftings sommés
    lift_activation: callable = nn.gelu   # activation en sortie de chaque lifting, avant la somme
    p: int = P   # points à gauche du point central
    q: int = Q   # points à droite

    # Lifting en n_lift parts : h = sum_l act(K_l^T w + b_l), (n, dv // n_lift). Chaque composante de h somme n_lift
    # neurones non linéaires (dv neurones au total sur la fenêtre), puis les blocs travaillent en largeur dv // n_lift :
    # (dv // n_lift)² par bloc au lieu de dv².
    def setup(self):
        self.liftings = [
            nn.Conv(features=self.dv // self.n_lift, kernel_size=(self.p + self.q + 1,), padding="VALID", use_bias=True)
            for _ in range(self.n_lift)
        ]
        self.blocks = [
            stencil_conv1D_block(width=self.dv // self.n_lift, activation=self.activation)
            for _ in range(self.n_blocks)
        ]
        self.projection = nn.Dense(features=3, use_bias=True)

    # (kernel, bias) des n_lift liftings : (p+q+1, 3, dv // n_lift) et (dv // n_lift,)
    def _liftings(self):
        return [(l.variables["params"]["kernel"], l.variables["params"]["bias"]) for l in self.liftings]

    # a : liste de n_lift parties linéaires (n, dv // n_lift) -> h = sum_l lift_act(a_l)
    def _somme(self, a):
        return sum(self.lift_activation(a_l) for a_l in a)

    # blocs puis projection : (n, dv // n_lift) -> (3, n). Commun à N et N_bar -> N - N_bar = 0 sur une fenêtre constante
    def _head(self, x):
        for block in self.blocks:
            x = block(x)
        return self.projection(x).T

    # U : (3, n) -> N, (3, n) ; p cellules fantomes à gauche et q à droite pour la périodicité
    def __call__(self, U):
        U = jnp.pad(U, ((0, 0), (self.p, self.q)), mode="wrap").T   # (n+p+q, 3), canaux en dernier pour nn.Conv
        return self._head(self._somme([l(U) for l in self.liftings]))

    # c : (3, n) -> N sur la fenêtre constante (c_j, ..., c_j) : c_j @ sum_k kernel[k] + bias pour chaque lifting
    def constant(self, c):
        return self._head(self._somme([c.T @ jnp.sum(k, axis=0) + b for k, b in self._liftings()]))

    # W : (n, p+q+1, 3) fenêtres normalisées et masquées -> N, (3, n)
    def fenetres(self, W):
        return self._head(self._somme([jnp.einsum("nkc,kcd->nd", W, k) + b for k, b in self._liftings()]))

    # c : (3, n), masque : (n, p+q+1) -> N sur la fenêtre constante masquée par le même cône que fenetres.
    # Le cône k = 1-q_loc .. q_loc ne dépend que de q_loc : noyaux sommés K_cum[q], q = 0..Q, par sommes cumulées
    def constant_masque(self, c, masque):
        q_loc = jnp.sum(masque, axis=-1) // 2                            # le masque garde 2 q_loc cellules
        q = jnp.arange(self.q + 1)
        a = []
        for kernel, bias in self._liftings():                            # kernel (p+q+1, 3, dv // n_lift), indice i = k + p
            S = jnp.concatenate([jnp.zeros_like(kernel[:1]), jnp.cumsum(kernel, axis=0)])   # S[i] = sum_{i' < i} kernel[i']
            K_cum = S[self.p + q + 1] - S[jnp.maximum(self.p + 1 - q, 0)]   # (Q+1, 3, dv // n_lift) : somme sur i = p+1-q .. p+q
            K_cum = K_cum.at[0].set(0.0)                                     # q = 0 : cône vide
            a.append(jnp.sum(c.T[:, :, None] * K_cum[q_loc], axis=1) + bias)
        return self._head(self._somme(a))


# DV, N_BLOCKS, N_LIFT : variables d'environnement pour la recherche d'hyperparamètres (DV=640 N_LIFT=4 python training.py) ;
# absentes -> valeurs ci-dessous
model = stencil_conv1D(activation=nn.gelu, dv=int(os.environ.get("DV", 320)), n_blocks=int(os.environ.get("N_BLOCKS", 8)),
                       n_lift=int(os.environ.get("N_LIFT", 4)), lift_activation=nn.gelu)   # blocs de largeur dv // n_lift ; garder dv // n_lift >= 3*(P+Q+1)

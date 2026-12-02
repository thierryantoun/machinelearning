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
    activation: callable
    dv: int          # neurones du lifting au total (2 liftings de dv // 2) ; les blocs ont la largeur dv // 2
    n_blocks: int
    p: int = P   # points à gauche du point central
    q: int = Q   # points à droite

    # Lifting en deux moitiés : h = act(K1^T w + b1) + act(K2^T w + b2), (n, dv // 2). Chaque composante de h somme deux
    # neurones non linéaires (dv neurones au total sur la fenêtre), puis les blocs travaillent en largeur dv // 2 :
    # (dv // 2)² par bloc au lieu de dv².
    def setup(self):
        self.lifting_1 = nn.Conv(features=self.dv // 2, kernel_size=(self.p + self.q + 1,), padding="VALID", use_bias=True)
        self.lifting_2 = nn.Conv(features=self.dv // 2, kernel_size=(self.p + self.q + 1,), padding="VALID", use_bias=True)
        self.blocks = [
            stencil_conv1D_block(width=self.dv // 2, activation=self.activation)
            for _ in range(self.n_blocks)
        ]
        self.projection = nn.Dense(features=3, use_bias=True)

    # (kernel, bias) des deux liftings : (p+q+1, 3, dv // 2) et (dv // 2,)
    def _liftings(self):
        return [(l.variables["params"]["kernel"], l.variables["params"]["bias"]) for l in (self.lifting_1, self.lifting_2)]

    # a1, a2 : (n, dv // 2) parties linéaires des deux liftings -> h = act(a1) + act(a2)
    def _somme(self, a1, a2):
        return self.activation(a1) + self.activation(a2)

    # blocs puis projection : (n, dv // 2) -> (3, n). Commun à N et N_bar -> N - N_bar = 0 sur une fenêtre constante
    def _head(self, x):
        for block in self.blocks:
            x = block(x)
        return self.projection(x).T

    # U : (3, n) -> N, (3, n) ; p cellules fantomes à gauche et q à droite pour la périodicité
    def __call__(self, U):
        U = jnp.pad(U, ((0, 0), (self.p, self.q)), mode="wrap").T   # (n+p+q, 3), canaux en dernier pour nn.Conv
        return self._head(self._somme(self.lifting_1(U), self.lifting_2(U)))

    # c : (3, n) -> N sur la fenêtre constante (c_j, ..., c_j) : c_j @ sum_k kernel[k] + bias pour chaque lifting
    def constant(self, c):
        a1, a2 = (c.T @ jnp.sum(k, axis=0) + b for k, b in self._liftings())
        return self._head(self._somme(a1, a2))

    # W : (n, p+q+1, 3) fenêtres normalisées et masquées -> N, (3, n)
    def fenetres(self, W):
        a1, a2 = (jnp.einsum("nkc,kcd->nd", W, k) + b for k, b in self._liftings())
        return self._head(self._somme(a1, a2))

    # c : (3, n), masque : (n, p+q+1) -> N sur la fenêtre constante masquée par le même cône que fenetres.
    # Le cône k = 1-q_loc .. q_loc ne dépend que de q_loc : noyaux sommés K_cum[q], q = 0..Q, par sommes cumulées
    def constant_masque(self, c, masque):
        q_loc = jnp.sum(masque, axis=-1) // 2                            # le masque garde 2 q_loc cellules
        q = jnp.arange(self.q + 1)
        a = []
        for kernel, bias in self._liftings():                            # kernel (p+q+1, 3, dv // 2), indice i = k + p
            S = jnp.concatenate([jnp.zeros_like(kernel[:1]), jnp.cumsum(kernel, axis=0)])   # S[i] = sum_{i' < i} kernel[i']
            K_cum = S[self.p + q + 1] - S[jnp.maximum(self.p + 1 - q, 0)]   # (Q+1, 3, dv // 2) : somme sur i = p+1-q .. p+q
            K_cum = K_cum.at[0].set(0.0)                                     # q = 0 : cône vide
            a.append(jnp.sum(c.T[:, :, None] * K_cum[q_loc], axis=1) + bias)
        return self._head(self._somme(*a))


model = stencil_conv1D(activation=nn.gelu, dv=320, n_blocks=8)   # blocs de largeur dv // 2 = 160 >= 3*(P+Q+1) : aucune direction de la fenêtre perdue

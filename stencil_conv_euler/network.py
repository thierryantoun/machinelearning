import flax.linen as nn
import jax.numpy as jnp

from network_parameters import P, Q

class stencil_conv1D_block(nn.Module):
    width: int
    activation: callable

    def setup(self):
        self.W = nn.Dense(features=self.width, use_bias=True)
        # conditionnement FiLM (décalage) par lam = lambda_loc / LAMBDA : biais effectif c + k_lam * lam. Init 0
        self.k_lam = self.param("k_lam", nn.initializers.zeros, (self.width,))

    # v : (n, width), lam : (n,) ou None (Burgers, advection : pas de conditionnement)
    def __call__(self, v, lam=None):
        z = self.W(v)
        if lam is not None:
            z = z + lam[:, None] * self.k_lam
        return v + self.activation(z)

class stencil_conv1D(nn.Module):
    activation: callable
    dv: int
    n_blocks: int
    p: int = P   # points à gauche du point central
    q: int = Q   # points à droite

    def setup(self):
        self.lifting = nn.Conv(features=self.dv, kernel_size=(self.p + self.q + 1,), padding="VALID", use_bias=True)
        self.blocks = [
            stencil_conv1D_block(width=self.dv, activation=self.activation)
            for _ in range(self.n_blocks)
        ]
        self.projection = nn.Dense(features=3, use_bias=True)
        # conditionnement FiLM du lifting : biais effectif b + k_lam * lam (Euler : fenetres, constant_masque). Init 0
        self.k_lam = self.param("k_lam", nn.initializers.zeros, (self.dv,))

    # couches ponctuelles après le lifting : (n, dv) -> (3, n). lam : (n,) transmis à chaque bloc, ou None.
    # Commun à N et N_bar, même lam -> N - N_bar = 0 sur une fenêtre constante
    def _head(self, x, lam=None):
        x = self.activation(x)
        for block in self.blocks:
            x = block(x, lam)
        return self.projection(x).T

    def __call__(self, U):
        U = jnp.pad(U, ((0, 0), (self.p, self.q)), mode="wrap")
        return self._head(self.lifting(U.T))   # U.T : (n+p+q, 3), canaux en dernier pour nn.Conv

    def constant(self, c):
        kernel = self.lifting.variables["params"]["kernel"]   # (p+q+1, 3, dv)
        bias   = self.lifting.variables["params"]["bias"]     # (dv,)
        return self._head(c.T @ jnp.sum(kernel, axis=0) + bias)

    # W : (n, p+q+1, 3) fenêtres normalisées et masquées, lam : (n,) lambda_loc / LAMBDA -> N, (3, n)
    def fenetres(self, W, lam):
        kernel = self.lifting.variables["params"]["kernel"]   # (p+q+1, 3, dv)
        bias   = self.lifting.variables["params"]["bias"]     # (dv,)
        return self._head(jnp.einsum("nkc,kcd->nd", W, kernel) + bias + lam[:, None] * self.k_lam, lam)

    # c : (3, n), masque : (n, p+q+1), lam : (n,) -> N sur la fenêtre constante masquée, même conditionnement que fenetres
    def constant_masque(self, c, masque, lam):
        kernel = self.lifting.variables["params"]["kernel"]   # (p+q+1, 3, dv), indice i = k + p
        bias   = self.lifting.variables["params"]["bias"]     # (dv,)
        S = jnp.concatenate([jnp.zeros_like(kernel[:1]), jnp.cumsum(kernel, axis=0)])   # S[i] = sum_{i' < i} kernel[i']
        q = jnp.arange(self.q + 1)
        K_cum = S[self.p + q + 1] - S[jnp.maximum(self.p + 1 - q, 0)]   # (Q+1, 3, dv) : somme sur i = p+1-q .. p+q
        K_cum = K_cum.at[0].set(0.0)                                     # q = 0 : cône vide
        q_loc = jnp.sum(masque, axis=-1) // 2                            # le masque garde 2 q_loc cellules
        return self._head(jnp.sum(c.T[:, :, None] * K_cum[q_loc], axis=1) + bias + lam[:, None] * self.k_lam, lam)


model = stencil_conv1D(activation=nn.gelu, dv=200, n_blocks=6)   # dv >= 3*(P+Q+1) = 156 : plus de directions de la fenêtre invisibles au lifting

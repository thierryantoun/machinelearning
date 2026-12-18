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
    activation: callable
    dv: int
    n_blocks: int
    n_lift: int = 2
    lift_activation: callable = nn.gelu
    p: int = P
    q: int = Q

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

    def _liftings(self):
        return [(l.variables["params"]["kernel"], l.variables["params"]["bias"]) for l in self.liftings]

    def _somme(self, a):
        return sum(self.lift_activation(a_l) for a_l in a)

    def _head(self, x):
        for block in self.blocks:
            x = block(x)
        return self.projection(x).T

    def __call__(self, U):
        U = jnp.pad(U, ((0, 0), (self.p, self.q)), mode="wrap").T
        return self._head(self._somme([l(U) for l in self.liftings]))

    def constant(self, c):
        return self._head(self._somme([c.T @ jnp.sum(k, axis=0) + b for k, b in self._liftings()]))

    def fenetres(self, W):
        return self._head(self._somme([jnp.einsum("nkc,kcd->nd", W, k) + b for k, b in self._liftings()]))

    def constant_masque(self, c, masque):
        q_loc = jnp.sum(masque, axis=-1) // 2
        q = jnp.arange(self.q + 1)
        a = []
        for kernel, bias in self._liftings():
            S = jnp.concatenate([jnp.zeros_like(kernel[:1]), jnp.cumsum(kernel, axis=0)])
            K_cum = S[self.p + q + 1] - S[jnp.maximum(self.p + 1 - q, 0)]
            K_cum = K_cum.at[0].set(0.0)
            a.append(jnp.sum(c.T[:, :, None] * K_cum[q_loc], axis=1) + bias)
        return self._head(self._somme(a))


model = stencil_conv1D(activation=nn.gelu, dv=64, n_blocks=4,
                       n_lift=1, lift_activation=nn.gelu)

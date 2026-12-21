import math
import jax.numpy as jnp
import flax.linen as nn

from network_parameters import LAMBDA

class cfl(nn.Module):
    width: int
    activation: callable
    size_conv: int

    def setup(self):
        self.conv = nn.Conv(features=self.width, kernel_size=(self.size_conv,), padding="CIRCULAR", use_bias=True)
        self.dense = nn.Dense(features=1, use_bias=True)

    def __call__(self, v):
        v = self.activation(self.conv(v.T))   # (n, width)
        return jnp.min(self.dense(v))         # dense : (n, 1), une valeur par cellule -> min sur les cellules

model_cfl = cfl(width=64, activation=nn.gelu, size_conv=2*math.ceil(LAMBDA)+1)

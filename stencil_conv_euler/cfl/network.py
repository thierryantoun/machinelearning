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
        self.dense = nn.Dense(features=2, use_bias=True)

    def __call__(self, v):
        h = self.dense(self.activation(self.conv(v.T)))   # (n, 2)
        log_r = jnp.min(h[:, 0])                          # scalaire : log(T_global / T_bloc)
        g     = nn.softplus(h[:, 1])                      # (n,) : log(Vmax_i / V_i(0)) >= 0, une valeur par face
        return log_r, g

# noyau +-LAMBDA : aucune onde ne parcourt plus de LAMBDA cellules pendant T_global
model_cfl = cfl(width=64, activation=nn.gelu, size_conv=2*math.ceil(LAMBDA)+1)

import jax
import jax.numpy as jnp
import optax
from cfl.network import model_cfl
from network_parameters import LAMBDA
from euler_solver import euler_solver_lambda, primitives, gamma


def V_max(U):
    rho, u, p = primitives(U)
    return jnp.max(jnp.abs(u) + jnp.sqrt(gamma * p / rho))

def R_max(U):
    return jnp.max(U[0])

def normalise(U, V, R):
    return jnp.stack([U[0] / R, U[1] / (R * V), U[2] / (R * V**2)])


def T_bloc(U):
    return LAMBDA / U.shape[-1] / V_max(U)


def log_r_cible(U0):
    _, _, T_star = euler_solver_lambda(U0, LAMBDA)
    return jnp.log(T_star / T_bloc(U0))

def predict_log_r(params, U0):
    return model_cfl.apply(params, normalise(U0, V_max(U0), R_max(U0)))

def T_cfl(params, U0):
    return T_bloc(U0) * jnp.exp(predict_log_r(params, U0))

def loss_cfl(params, U0s, log_r_cibles):
    log_r_pred = jax.vmap(lambda u: predict_log_r(params, u))(U0s)
    return jnp.mean(jnp.abs(log_r_pred - log_r_cibles))

loss_fn = jax.jit(loss_cfl)

def make_train_step(optimizer):
    @jax.jit
    def train_step(params, opt_state, u0s_batch, log_r_cibles_batch):
        loss, grads = jax.value_and_grad(loss_fn)(params, u0s_batch, log_r_cibles_batch)
        fini = jnp.isfinite(loss) & jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        garder = lambda nouveau, ancien: jax.tree_util.tree_map(lambda a, b: jnp.where(fini, a, b), nouveau, ancien)
        return garder(new_params, params), garder(new_opt_state, opt_state), (~fini).astype(jnp.int32)
    return train_step

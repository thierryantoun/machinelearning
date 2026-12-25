import jax
import jax.numpy as jnp
import optax
from cfl.network import model_cfl
from network_parameters import LAMBDA
from euler_solver import euler_solver_lambda, indices_cone, primitives, gamma

POIDS_SOUS = 5.0   # sous-estimer lambda_loc (masque trop étroit) coûte POIDS_SOUS fois plus que le surestimer


def V_max(U):
    rho, u, p = primitives(U)
    return jnp.max(jnp.abs(u) + jnp.sqrt(gamma * p / rho))

def R_max(U):
    return jnp.max(U[0])

def normalise(U, V, R):
    return jnp.stack([U[0] / R, U[1] / (R * V), U[2] / (R * V**2)])


def T_bloc(U):
    return LAMBDA / U.shape[-1] / V_max(U)


def cibles_cfl(U0):
    """log_r = log(T_star / T_bloc) ; g_i = log(Vmax_i / V_i(0)), max de |u| + c dans le cône de la face i, V_i(0) : sur +-LAMBDA à t=0 ;
    l0_i = LAMBDA * r * V_i(0) / max(a) : lambda_loc en cellules si rien n'accélère."""
    _, _, T_star, v_max = euler_solver_lambda(U0, LAMBDA, return_vmax=True)
    rho, u, p = primitives(U0)
    v0  = jnp.abs(u) + jnp.sqrt(gamma * p / rho)
    V0  = jnp.max(v0[indices_cone(U0.shape[-1])], axis=-1)
    r   = T_star / T_bloc(U0)
    return jnp.log(r), jnp.log(v_max / V0), LAMBDA * r * V0 / jnp.max(v0)

def predict_cfl(params, U0):
    return model_cfl.apply(params, normalise(U0, V_max(U0), R_max(U0)))   # (log_r, g)

def predict_log_r(params, U0):
    return predict_cfl(params, U0)[0]

def T_cfl(params, U0):
    return T_bloc(U0) * jnp.exp(predict_log_r(params, U0))

def lambda_loc(l0, g):
    return jnp.minimum(LAMBDA, l0 * jnp.exp(jnp.minimum(g, 6.0)))   # g borné : pas de débordement de l'exp

def loss_masque(g_pred, g_cib, l0):
    "Erreur sur lambda_loc, en cellules : sous-estimer coûte POIDS_SOUS fois plus."
    e = lambda_loc(l0, g_pred) - lambda_loc(l0, g_cib)
    return jnp.mean(jnp.where(e < 0, -POIDS_SOUS * e, e))

def loss_cfl(params, U0s, cibles):
    log_r_cib, g_cib, l0 = cibles
    log_r_pred, g_pred = jax.vmap(lambda u: predict_cfl(params, u))(U0s)
    loss_r = jnp.mean(jnp.abs(log_r_pred - log_r_cib))
    loss_g = loss_masque(g_pred, g_cib, l0)
    return loss_r + loss_g, {"loss_r": loss_r, "loss_g": loss_g}

loss_fn = jax.jit(loss_cfl)

def make_train_step(optimizer):
    @jax.jit
    def train_step(params, opt_state, u0s_batch, cibles_batch):
        (loss, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, u0s_batch, cibles_batch)
        fini = jnp.isfinite(loss) & jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        garder = lambda nouveau, ancien: jax.tree_util.tree_map(lambda a, b: jnp.where(fini, a, b), nouveau, ancien)
        return garder(new_params, params), garder(new_opt_state, opt_state), (~fini).astype(jnp.int32)
    return train_step

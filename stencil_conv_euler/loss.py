import jax
import jax.numpy as jnp
import optax
from network import model, stencil_conv1D
from network_parameters import cfl, MODEL, n, lambda_hf, lambda_phys, lambda_pos, EPS_POS, EPS_Q, PHYS_NORM, LAMBDA, P, Q, MARGE
from euler_solver import euler_solver as _solver, primitives, gamma
from cfl.loss_cfl import V_max, R_max, normalise, T_bloc, T_cfl, predict_log_r


def denormalise(U, V, R):
    return jnp.stack([U[0] * R, U[1] * (R * V), U[2] * (R * V**2)])


K_FEN = jnp.arange(-P, Q + 1)

def indices_fenetres(nx):
    return (jnp.arange(nx)[:, None] + K_FEN[None, :]) % nx

def vitesses(U):
    rho, u, p = primitives(U)
    return jnp.abs(u) + jnp.sqrt(gamma * p / rho)

def masque_cone(U, r):
    "r = T_cfl / T_bloc : le bloc dure r * T_bloc, la distance locale à vitesse V_fen est LAMBDA * r * V_fen / max(a)."
    idx   = indices_fenetres(U.shape[-1])
    a     = vitesses(U)
    V_fen = jnp.max(a[idx], axis=-1)
    lambda_loc = LAMBDA * r * V_fen / jnp.max(a)
    q_loc = jnp.clip(jnp.ceil(lambda_loc + MARGE), 1, Q).astype(jnp.int32)
    return (K_FEN[None, :] >= 1 - q_loc[:, None]) & (K_FEN[None, :] <= q_loc[:, None])

def V_R_loc(U, masque):
    idx = indices_fenetres(U.shape[-1])
    V_loc = jnp.max(jnp.where(masque, vitesses(U)[idx], 0.0), axis=-1)
    R_loc = jnp.max(jnp.where(masque, U[0][idx], 0.0), axis=-1)
    return V_loc, R_loc


def flux_physique(U):
    rho, u, p = primitives(U)
    return jnp.stack([rho * u, rho * u**2 + p, (U[2] + p) * u])

def predict_F(params_model, U0, r):
    idx    = indices_fenetres(U0.shape[-1])
    masque = masque_cone(U0, r)
    V, R   = V_R_loc(U0, masque)
    ech    = jnp.stack([R, R * V, R * V**2])
    W      = U0[:, idx]
    M      = masque.astype(U0.dtype)
    wb     = jnp.sum(W * M, axis=-1) / jnp.sum(M, axis=-1)
    W_loc  = W / ech[:, :, None] * M
    N      = model.apply(params_model, jnp.transpose(W_loc, (1, 2, 0)), method=stencil_conv1D.fenetres)
    N_bar  = model.apply(params_model, wb / ech, masque, method=stencil_conv1D.constant_masque)
    ech_F  = jnp.stack([R * V, R * V**2, R * V**3])
    return flux_physique(wb) + ech_F * (N - N_bar)


def bloc(params_model, params_cfl, U): #distingue les params cfl et params du modele principal
    V   = V_max(U)
    R   = R_max(U)
    U_t = normalise(U, V, R)
    T_k = T_cfl(params_cfl, U)
    r   = T_k / T_bloc(U)
    F_t = predict_F(params_model, U_t, r)
    U_t = U_t - LAMBDA * r * (F_t - jnp.roll(F_t, 1, axis=-1))
    return denormalise(U_t, V, R), T_k


@jax.jit
def rollout(params_model, params_cfl, U0, T_final):
    def cond_fn(carry):
        U, t, n_blocks = carry
        return t + T_cfl(params_cfl,U) <= T_final

    def body_fn(carry):
        U, t, n_blocks = carry
        U_new, T_k = bloc(params_model, params_cfl, U)
        return (U_new, t + T_k, n_blocks + 1)

    U, t, n_blocks = jax.lax.while_loop(cond_fn, body_fn, (U0, 0.0, 0))
    return _solver(U, T_final - t)[0], n_blocks


Ktot  = n // 2 + 1
kappa     = 0.8
k0        = int(kappa * Ktot)


def loss_positivite(u_pred, u_cible):
    def rho_q(U):
        return U[:, 0], U[:, 0] * U[:, 2] - 0.5 * U[:, 1]**2
    rho_pred, q_pred = rho_q(u_pred)
    rho_cib,  q_cib  = rho_q(u_cible)
    viol_rho = jax.nn.relu(EPS_POS * rho_cib - rho_pred) / jnp.mean(rho_cib, axis=-1, keepdims=True)
    viol_q   = jax.nn.relu(EPS_POS * q_cib - q_pred)     / (q_cib + EPS_Q * jnp.mean(q_cib, axis=-1, keepdims=True))
    return jnp.mean(jnp.sum(viol_rho + viol_q, axis=-1))


def _loss_stencil_conv1D(params_model, params_cfl, u0s_batch, u_finals_batch):
    Vs = jax.vmap(V_max)(u0s_batch)
    Rs = jax.vmap(R_max)(u0s_batch)
    u0s_batch      = jax.vmap(normalise)(u0s_batch, Vs, Rs)
    u_finals_batch = jax.vmap(normalise)(u_finals_batch, Vs, Rs)
    r_pred = jnp.exp(jax.vmap(lambda u: predict_log_r(params_cfl, u))(u0s_batch))
    F_pred = jax.vmap(lambda u, r: predict_F(params_model, u, r))(u0s_batch, r_pred)
    u_pred = u0s_batch - LAMBDA * r_pred.reshape(-1, 1, 1) * (F_pred - jnp.roll(F_pred, 1, axis=-1))

    erreur_vec = u_pred - u_finals_batch
    norme  = jnp.mean(jnp.sqrt(jnp.sum(u_finals_batch ** 2, axis=-1) + 1e-12), axis=0, keepdims=True)

    erreur   = jnp.sum(jnp.abs(erreur_vec), axis=-1)
    norme_l1 = jnp.mean(jnp.sum(jnp.abs(u_finals_batch), axis=-1), axis=0, keepdims=True) + 1e-12
    loss_phys = jnp.mean(erreur / norme_l1)
   
    e_hat   = jnp.fft.rfft(erreur_vec, axis=-1)
    e_hf    = e_hat[..., k0:Ktot]
    loss_hf = 1 / (Ktot- k0) * jnp.mean(jnp.sum(jnp.abs(e_hf), axis=-1) / norme)

    loss_pos = loss_positivite(u_pred, u_finals_batch)

    loss = lambda_phys * loss_phys + lambda_hf * loss_hf + lambda_pos * loss_pos
    return loss, {"loss": loss, "loss_phys": loss_phys, "loss_hf": loss_hf, "loss_pos": loss_pos}

loss_fn = jax.jit(_loss_stencil_conv1D)


def make_train_step(optimizer):
    @jax.jit
    def train_step(params, params_cfl, opt_state, u0s_batch, u_finals_batch):
        # gradient sur params (modèle principal) seulement : params_cfl est gelé
        (loss, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, params_cfl, u0s_batch, u_finals_batch)
        fini = jnp.isfinite(loss) & jnp.all(jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
        updates, new_opt_state = optimizer.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        garder = lambda nouveau, ancien: jax.tree_util.tree_map(lambda a, b: jnp.where(fini, a, b), nouveau, ancien)
        return garder(new_params, params), garder(new_opt_state, opt_state), (~fini).astype(jnp.int32)
    return train_step
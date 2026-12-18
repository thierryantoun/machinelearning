import math
import pickle

import jax
import jax.numpy as jnp
from jax import random
import flax.linen as nn
import optax


K      = 40
n      = 256
cfl    = 0.5
x      = jnp.linspace(0, 1, n, endpoint=False)
LAMBDA = 10

PAS_PAR_EPOCH = 293
N_VAL_TRAJ    = 10000
batch_size    = 1024
nb_epoch      = 200
PEAK_LR       = 1e-3
PARAMS_CFL_PATH = "params_cfl.pkl"


gamma = 5. / 3.
K_A = 1.1
ID, IU, IE = 0, 1, 2


def primitives(U):
    rho = U[ID]
    u   = U[IU] / rho
    p   = (U[IE] - 0.5 * u**2 * rho) * (gamma - 1.0)
    return rho, u, p


def flux(U_L, U_R):
    rho_L, u_L, p_L = primitives(U_L)
    rho_R, u_R, p_R = primitives(U_R)
    a_L = rho_L * jnp.sqrt(gamma * p_L / rho_L)
    a_R = rho_R * jnp.sqrt(gamma * p_R / rho_R)
    aface = K_A * jnp.maximum(a_L, a_R)
    ustar = 0.5 * (u_L + u_R) - 0.5 * (p_R - p_L) / aface
    pstar = 0.5 * (p_L + p_R) - 0.5 * (u_R - u_L) * aface
    F = ustar * jnp.where(ustar > 0, U_L, U_R)
    return F.at[IU].add(pstar).at[IE].add(pstar * ustar)


@jax.jit
def euler_solver_lambda(U, lam):
    dx = 1.0 / U.shape[-1]

    def cond_fn(carry):
        U, t, F, dist = carry
        return dist < lam * (1.0 - 1e-6)

    def body_fn(carry):
        U, t, F, dist = carry
        rho, u, p = primitives(U)
        a = rho * jnp.sqrt(gamma * p / rho)
        aface = K_A * jnp.maximum(a, jnp.roll(a, -1, axis=-1))
        s_ac = jnp.maximum(aface, jnp.roll(aface, 1, axis=-1)) / rho
        s_max = jnp.max(jnp.abs(u) + s_ac)
        s_phys = jnp.max(jnp.abs(u) + jnp.sqrt(gamma * p / rho))
        dt_cfl = cfl * dx / s_max
        dt_step = jnp.minimum(dt_cfl, (lam - dist) * dx / s_phys)
        f_face = flux(U, jnp.roll(U, -1, axis=-1))
        U_new = U - dt_step / dx * (f_face - jnp.roll(f_face, 1, axis=-1))
        return (U_new, t + dt_step, F + dt_step * f_face, dist + s_phys * dt_step / dx)

    U_final, T_star, F_final, _ = jax.lax.while_loop(
        cond_fn, body_fn, (U, 0.0, jnp.zeros_like(U), jnp.zeros((), U.dtype))
    )
    return U_final, F_final / T_star, T_star


def generate_initial_data(key, nb_frequences=K, x=x):
    key, subkey = random.split(key)
    ic_type = random.randint(subkey, (), 0, 10)

    key, subkey = random.split(key)

    def make_sinus(subkey):
        k1, k2, k3 = random.split(subkey, 3)
        k_max   = random.randint(k3, (), 1, K + 1)
        ks      = jnp.arange(1, K + 1)
        a_k     = random.uniform(k1, (K,), minval=-1.0, maxval=1.0) * (ks <= k_max)
        phase_k = random.uniform(k2, (K,), minval=0.0, maxval=2*jnp.pi)
        return jnp.sum(a_k[:, None] * jnp.sin(2*jnp.pi*ks[:, None]*x[None, :] + phase_k[:, None]), axis=0)

    def make_sinus_hf(subkey):
        k1, k2, k3 = random.split(subkey, 3)
        kc  = random.randint(k1, (), K + 1, x.shape[0] // 2)
        eps = random.uniform(k2, (), minval=0.3, maxval=0.9) / (2 * jnp.pi * kc * LAMBDA / x.shape[0])
        phi = random.uniform(k3, (), minval=0.0, maxval=2 * jnp.pi)
        return eps * jnp.sin(2 * jnp.pi * kc * x + phi)

    def make_gaussiennes(subkey):
        k1, k2, k3, k4 = random.split(subkey, 4)
        MAX_G   = 6
        N       = x.shape[0]
        n_g     = random.randint(k4, (), 1, MAX_G + 1)
        centers = random.uniform(k1, (MAX_G,), minval=0.0, maxval=1.0)
        widths  = jnp.exp(random.uniform(k2, (MAX_G,), minval=jnp.log(1.0 / N), maxval=jnp.log(0.3)))
        amps    = random.uniform(k3, (MAX_G,), minval=-1.0, maxval=1.0) * (jnp.arange(MAX_G) < n_g)
        d = x[None, :] - centers[:, None]
        d = d - jnp.round(d)
        return jnp.sum(amps[:, None] * jnp.exp(-d**2 / (2 * widths[:, None]**2)), axis=0)

    def make_polynomes(subkey):
        k1, k2 = random.split(subkey)
        degree = 5
        coeffs = random.uniform(k1, (degree+1,), minval=-5.0, maxval=5.0)
        u = jnp.polyval(coeffs, x)
        u = u - (u[-1] - u[0]) * x - u[0]
        return u

    def make_constante(subkey):
        c = random.uniform(subkey, (), minval=-5.0, maxval=5.0)
        return jnp.ones_like(x) * c

    def make_rampe(subkey):
        k1, k2, k3, k4 = random.split(subkey, 4)
        N         = x.shape[0]
        center    = random.uniform(k1, (), minval=0.0, maxval=1.0)
        steepness = jnp.exp(random.uniform(k2, (), minval=jnp.log(4.0), maxval=jnp.log(1.0 * N)))
        amp       = random.uniform(k3, (), minval=-1.0, maxval=1.0)
        sign      = jnp.sign(random.uniform(k4, (), minval=-1.0, maxval=1.0))
        d = x - center
        d = d - jnp.round(d)
        return amp * jnp.tanh(sign * steepness * d)

    def make_marches(subkey):
        k1, k2, k3 = random.split(subkey, 3)
        MAX_SEG = 10
        n_seg  = random.randint(k3, (), 2, MAX_SEG + 1)
        edges  = random.uniform(k1, (MAX_SEG - 1,), minval=0.0, maxval=1.0)
        edges  = jnp.sort(jnp.where(jnp.arange(MAX_SEG - 1) < n_seg - 1, edges, 2.0))
        levels = random.uniform(k2, (MAX_SEG,), minval=-1.0, maxval=1.0)
        seg = jnp.sum(x[:, None] >= edges[None, :], axis=1)
        return levels[seg]

    def make_creneau(subkey):
        k1, k2, k3 = random.split(subkey, 3)
        center = random.uniform(k1, (), minval=0.0, maxval=1.0)
        width  = random.uniform(k2, (), minval=0.02, maxval=0.9)
        amp    = random.uniform(k3, (), minval=-1.0, maxval=1.0)
        d = x - center
        d = d - jnp.round(d)
        return amp * (jnp.abs(d) < 0.5 * width).astype(x.dtype)

    def make_riemann(subkey):
        k1, k2, k3, k4 = random.split(subkey, 4)
        split = random.uniform(k1, (), minval=0.0, maxval=1.0)
        hi    = random.uniform(k2, (), minval=-0.9, maxval=1.0)
        lo    = random.uniform(k3, (), minval=-1.0, maxval=hi - 0.1)
        choc  = random.bernoulli(k4)
        levelL = jnp.where(choc, hi, lo)
        levelR = jnp.where(choc, lo, hi)
        return jnp.where(x < split, levelL, levelR)

    def make_champ_gaussien(subkey):
        k1, k2, k3 = random.split(subkey, 3)
        N  = x.shape[0]
        l  = jnp.exp(random.uniform(k1, (), minval=jnp.log(2.0 / N), maxval=jnp.log(0.5)))
        ks = jnp.arange(N // 2 + 1)
        amp = jnp.exp(-(2 * jnp.pi * ks * l) ** 2 / 4).at[0].set(0.0)
        coeffs = amp * (random.normal(k2, ks.shape) + 1j * random.normal(k3, ks.shape))
        return jnp.fft.irfft(coeffs, n=N)

    u = jax.lax.switch(
        ic_type,
        [make_sinus, make_gaussiennes, make_polynomes, make_constante, make_rampe,
         make_marches, make_creneau, make_riemann, make_sinus_hf, make_champ_gaussien],
        subkey,
    )
    skip_normalize = (ic_type == 3) | (ic_type == 8)
    u = jnp.where(skip_normalize, u, u / jnp.max(jnp.abs(u)))

    return u


P_RIEMANN = 0.25
P_CONST   = 0.3
P_U_ZERO  = 0.5
AMP_MIN   = 0.05


def generate_initial_data_euler(key):
    RHO_REF = 1.0
    P_REF   = 1.0
    U_MAX   = 1.0

    k_rho, k_u, k_p, k_mode, k_split, k_L, k_R = random.split(key, 7)
    f_rho = jnp.clip(generate_initial_data(k_rho), -1.0, 1.0)
    f_u   = jnp.clip(generate_initial_data(k_u), -1.0, 1.0)
    f_p   = jnp.clip(generate_initial_data(k_p), -1.0, 1.0)

    k_A, k_c, k_const, k_lvl, k_u0 = random.split(random.fold_in(key, 1), 5)
    A = jnp.exp(random.uniform(k_A, (3, 1), minval=jnp.log(AMP_MIN), maxval=0.0))
    c = random.uniform(k_c, (3, 1), minval=-1.0, maxval=1.0) * (1.0 - A)
    f_rho, f_u, f_p = c + A * jnp.stack([f_rho, f_u, f_p])

    AMP_RIEMANN = jnp.array([[1.5], [1.0], [6]])
    split     = random.uniform(k_split, (), minval=0.5 * (x[1] - x[0]), maxval=x[-1])
    f_L       = AMP_RIEMANN * random.uniform(k_L, (3, 1), minval=-1.0, maxval=1.0)
    f_R       = AMP_RIEMANN * random.uniform(k_R, (3, 1), minval=-1.0, maxval=1.0)
    k_d, k_m, k_s = random.split(random.fold_in(key, 2), 3)
    A_p   = AMP_RIEMANN[2, 0]
    d     = random.uniform(k_d, (), minval=0.0, maxval=2.0 * A_p)
    m     = random.uniform(k_m, (), minval=-A_p + 0.5 * d, maxval=A_p - 0.5 * d)
    signe = jnp.where(random.bernoulli(k_s), 1.0, -1.0)
    f_L   = f_L.at[2, 0].set(m + 0.5 * signe * d)
    f_R   = f_R.at[2, 0].set(m - 0.5 * signe * d)
    f_riemann = jnp.where(x < split, f_L, f_R)
    f_rho, f_u, f_p = jnp.where(random.bernoulli(k_mode, P_RIEMANN), f_riemann, jnp.stack([f_rho, f_u, f_p]))

    const = random.bernoulli(k_const, P_CONST, (3, 1))
    lvl   = random.uniform(k_lvl, (3, 1), minval=-1.0, maxval=1.0)
    lvl   = lvl.at[1].set(jnp.where(random.bernoulli(k_u0, P_U_ZERO), 0.0, lvl[1]))
    f_rho, f_u, f_p = jnp.where(const, lvl, jnp.stack([f_rho, f_u, f_p]))

    rho = RHO_REF * jnp.exp(f_rho)
    u   = U_MAX * f_u
    p   = P_REF * jnp.exp(f_p)
    return jnp.stack([rho, rho * u, p / (gamma - 1.0) + 0.5 * rho * u**2])


class cfl_net(nn.Module):
    width: int
    activation: callable
    size_conv: int

    def setup(self):
        self.conv = nn.Conv(features=self.width, kernel_size=(self.size_conv,), padding="CIRCULAR", use_bias=True)
        self.dense = nn.Dense(features=1, use_bias=True)

    def __call__(self, v):
        v = self.activation(self.conv(v.T))
        v = (jnp.max(v, axis=0))
        return self.dense(v)[0]

model_cfl = cfl_net(width=64, activation=nn.gelu, size_conv=math.ceil(LAMBDA))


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


print(jax.devices())


def generate_batch(key, n_traj):
    u0s = jax.vmap(generate_initial_data_euler)(random.split(key, n_traj))
    return u0s, jax.vmap(log_r_cible)(u0s)

generate_batch_jit = jax.jit(generate_batch, static_argnums=1)


key = random.PRNGKey(0)
key_init, key_train, key_val = random.split(key, 3)

u0s_val, log_r_val = generate_batch_jit(key_val, N_VAL_TRAJ)
r_val = jnp.exp(log_r_val)
print(f"Validation : {N_VAL_TRAJ} CI, r = T*/T0 : min={float(r_val.min()):.3f}, moyenne={float(r_val.mean()):.3f}, "
      f"max={float(r_val.max()):.3f}")

params = model_cfl.init(key_init, jnp.ones((3, x.shape[0])))
print(f"Nombre de paramètres : {sum(p.size for p in jax.tree_util.tree_leaves(params)):,}")

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(optax.cosine_decay_schedule(PEAK_LR, nb_epoch * PAS_PAR_EPOCH)),
)
opt_state  = optimizer.init(params)
train_step = make_train_step(optimizer)

print(f"[init] val={float(loss_fn(params, u0s_val, log_r_val)):.5f}")

best_val, best_params, n_sautes = float("inf"), params, 0
for epoch in range(nb_epoch):
    key_epoch = random.fold_in(key_train, epoch)
    for pas in range(PAS_PAR_EPOCH):
        u0s, log_r = generate_batch_jit(random.fold_in(key_epoch, pas), batch_size)
        params, opt_state, saute = train_step(params, opt_state, u0s, log_r)
        n_sautes += int(saute)

    if epoch % 10 == 0 or epoch == nb_epoch - 1:
        loss_train = float(loss_fn(params, u0s, log_r))
        loss_val   = float(loss_fn(params, u0s_val, log_r_val))
        marker = ""
        if loss_val < best_val:
            best_val, best_params, marker = loss_val, params, " *"
        print(f"Epoch {epoch} | train={loss_train:.5f} | val={loss_val:.5f}{marker}"
              + (f" | {n_sautes} pas sautés" if n_sautes else ""))

with open(PARAMS_CFL_PATH, "wb") as f:
    pickle.dump(best_params, f)
print(f"Meilleure val : {best_val:.5f} (erreur moyenne sur log r) ; params sauvegardés dans {PARAMS_CFL_PATH}")

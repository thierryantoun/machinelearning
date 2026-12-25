import os
import sys
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # network, initial_data, ... sont dans stencil_conv_euler/

import jax
import jax.numpy as jnp
from jax import random
import optax

from cfl.network import model_cfl
from network_parameters import x, PAS_PAR_EPOCH, N_VAL_TRAJ, batch_size, nb_epoch
from initial_data import generate_initial_data_euler
from loss_cfl import cibles_cfl, loss_fn, loss_masque, make_train_step

# mêmes réglages que le modèle de flux (network_parameters.py)
N_TRAJ    = batch_size                 # CI neuves par pas
N_VAL     = N_VAL_TRAJ                 # jeu de validation fixe
N_STEPS   = nb_epoch * PAS_PAR_EPOCH   # nombre total de pas (cosine sur N_STEPS)
PEAK_LR   = 1e-3
PARAMS_CFL_PATH = os.path.join(HERE, "params_cfl.pkl")

print(jax.devices())


def generate_batch(key, n_traj):
    u0s = jax.vmap(generate_initial_data_euler)(random.split(key, n_traj))
    return u0s, jax.vmap(cibles_cfl)(u0s)

generate_batch_jit = jax.jit(generate_batch, static_argnums=1)


key = random.PRNGKey(0)
key_init, key_train, key_val = random.split(key, 3)

u0s_val, cibles_val = generate_batch_jit(key_val, N_VAL)
r_val = jnp.exp(cibles_val[0])
print(f"Validation : {N_VAL} CI, r = T*/T0 : min={float(r_val.min()):.3f}, moyenne={float(r_val.mean()):.3f}, "
      f"max={float(r_val.max()):.3f}")
_, g_val, l0_val = cibles_val
print(f"Repère : loss g si g = 0 partout = {float(loss_masque(0.0 * g_val, g_val, l0_val)):.5f}")

params = model_cfl.init(key_init, jnp.ones((3, x.shape[0])))
print(f"Nombre de paramètres : {sum(p.size for p in jax.tree_util.tree_leaves(params)):,}")

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(optax.cosine_decay_schedule(PEAK_LR, N_STEPS)),
)
opt_state  = optimizer.init(params)
train_step = make_train_step(optimizer)

print(f"[init] val={float(loss_fn(params, u0s_val, cibles_val)[0]):.5f}")

best_val, best_params, n_sautes = float("inf"), params, 0
for epoch in range(nb_epoch):
    for pas in range(PAS_PAR_EPOCH):
        step = epoch * PAS_PAR_EPOCH + pas
        u0s, cibles = generate_batch_jit(random.fold_in(key_train, step), N_TRAJ)
        params, opt_state, saute = train_step(params, opt_state, u0s, cibles)
        n_sautes += int(saute)

    # fin d'epoch : train sur le dernier batch, val sur le jeu fixe, meilleur modèle gardé
    loss_train = float(loss_fn(params, u0s, cibles)[0])
    loss_val, aux = loss_fn(params, u0s_val, cibles_val)
    loss_val   = float(loss_val)
    marker = ""
    if loss_val < best_val:
        best_val, best_params, marker = loss_val, params, " *"
    print(f"Epoch {epoch} | train={loss_train:.5f} | val={loss_val:.5f} (log_r={float(aux['loss_r']):.5f}, g={float(aux['loss_g']):.5f}){marker}"
          + (f" | {n_sautes} pas sautés" if n_sautes else ""), flush=True)

with open(PARAMS_CFL_PATH, "wb") as f:
    pickle.dump(best_params, f)
print(f"Meilleure val : {best_val:.5f} (loss_r + loss_g) ; params sauvegardés dans {PARAMS_CFL_PATH}")

"""Chronométrage d'un pas d'entraînement, morceau par morceau, à lancer sur le GPU du training.

Même modèle, même loss, même optimiseur que training.py, sur un petit jeu (N_BENCH paires) : pas de génération
du dataset complet. Chaque fonction est compilée une fois (temps affiché à part), puis chronométrée (min de REPEAT).
Usage : python bench_step.py [N_BENCH]      (défaut 20 * batch_size)
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
from jax import random
import optax

from network_parameters import batch_size, LAMBDA, P, Q, n
from initial_data import keys_non_constantes, generate_initial_data_euler
from euler_solver import euler_solver
from network import stencil_conv1D
from loss import (model, loss_fn, make_train_step, predict_F, V_max, R_max, normalise, T_bloc,
                  indices_fenetres, masque_cone, V_R_loc, bloc)

batch_size = int(os.environ.get("BENCH_BATCH", batch_size))   # BENCH_BATCH=8 pour un test local léger
N_BENCH = int(sys.argv[1]) if len(sys.argv) > 1 else 20 * batch_size
REPEAT  = 5
print(jax.devices(), f"| batch_size={batch_size}, n={n}, LAMBDA={LAMBDA:g}, P={P}, Q={Q}, "
      f"dv={model.dv}, n_blocks={model.n_blocks}")


def chrono(nom, f, *args, flop=None):
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    t_comp = time.perf_counter() - t0
    best = float("inf")
    for _ in range(REPEAT):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        best = min(best, time.perf_counter() - t0)
    debit = f", {flop / best / 1e12:5.1f} TFLOP/s" if flop else ""
    print(f"  {nom:<46} {1e3 * best:9.2f} ms   (1er appel, compilation comprise : {t_comp:6.1f} s){debit}")
    return best


# petit jeu de paires (u0, u_final) comme generate_trajectory, MULTIPLE_STEPS = 1
keys = keys_non_constantes(random.PRNGKey(0), N_BENCH)
u0s  = jax.jit(jax.vmap(generate_initial_data_euler))(keys)
ufs  = jax.jit(jax.vmap(lambda u: euler_solver(u, T_bloc(u))[0]))(u0s)
u0b, ufb = u0s[:batch_size], ufs[:batch_size]

optimizer = optax.chain(optax.clip_by_global_norm(1.0),
                        optax.inject_hyperparams(optax.adamw)(learning_rate=5e-4, weight_decay=1e-3))
params    = model.init(random.PRNGKey(1), jnp.ones((3, n)))
opt_state = optimizer.init(params)
train_step = make_train_step(optimizer)

# BENCH_BLOC=1 : seulement un bloc du réseau à l'inférence (bloc de loss.py) sur batch_size états, puis arrêt.
# Ligne "TEMPS_BLOC_MS <ms>" lue par bilan_grille.py --temps (lancer avec N_BENCH = batch_size)
if os.environ.get("BENCH_BLOC") == "1":
    bloc_b = jax.jit(jax.vmap(lambda u: bloc(params, u)[0]))
    t_bloc = chrono(f"un bloc du réseau (inférence, {batch_size} états)", bloc_b, u0b)
    print(f"TEMPS_BLOC_MS {1e3 * t_bloc:.6f}")
    sys.exit(0)

# estimation du coût : têtes denses appliquées 2 fois (N et N_bar), lifting sur la fenêtre ; x3 avec la rétropropagation
faces = batch_size * n
L = P + Q + 1
flop_fwd_reseau = faces * 2 * (3 * L * model.dv + 2 * model.n_blocks * model.dv**2 + 2 * 3 * model.dv)
print(f"Estimation : {flop_fwd_reseau / 1e9:.0f} GFLOP passe avant du réseau, "
      f"{3 * flop_fwd_reseau / 1e12:.2f} TFLOP par pas d'entraînement")

# entrées normalisées par V, R globaux, comme _loss_stencil_conv1D
Vs, Rs = jax.vmap(V_max)(u0b), jax.vmap(R_max)(u0b)
u0n = jax.vmap(normalise)(u0b, Vs, Rs)


# morceaux de predict_F_local (loss.py), séparés
@jax.jit
def preparation(U0s):
    def un(U0):
        idx = indices_fenetres(U0.shape[-1]); masque = masque_cone(U0); V, R = V_R_loc(U0, masque)
        ech = jnp.stack([R, R * V, R * V**2]); W = U0[:, idx]; M = masque.astype(U0.dtype)
        wb = jnp.sum(W * M, axis=-1) / jnp.sum(M, axis=-1)
        return jnp.transpose(W / ech[:, :, None] * M, (1, 2, 0)), wb / ech, masque
    return jax.vmap(un)(U0s)

W_loc, c, masque = preparation(u0n)
reseau_N    = jax.jit(jax.vmap(lambda W: model.apply(params, W, method=stencil_conv1D.fenetres)))
reseau_Nbar = jax.jit(jax.vmap(lambda c, m: model.apply(params, c, m, method=stencil_conv1D.constant_masque)))
grad_N      = jax.jit(jax.grad(lambda p, W: jnp.sum(jax.vmap(
                  lambda w: model.apply(p, w, method=stencil_conv1D.fenetres))(W) ** 2)))
predict_b   = jax.jit(jax.vmap(lambda u: predict_F(params, u)))

print(f"\nUn batch de {batch_size} :")
t_step = chrono("pas d'entraînement complet (train_step)", train_step, params, opt_state, u0b, ufb, flop=3 * flop_fwd_reseau)
chrono("passe avant de la loss (loss_fn)", loss_fn, params, u0b, ufb, flop=flop_fwd_reseau)
chrono("predict_F seul", predict_b, u0n, flop=flop_fwd_reseau)
chrono("  préparation : fenêtres, masque, V_loc, R_loc", preparation, u0n)
chrono("  réseau N (fenetres)", reseau_N, W_loc, flop=flop_fwd_reseau / 2)
chrono("  réseau N_bar (constant_masque)", reseau_Nbar, c, masque, flop=flop_fwd_reseau / 2)
chrono("gradient du réseau N seul", grad_N, params, W_loc, flop=1.5 * flop_fwd_reseau)

# apprentissage en ligne : coût de la génération d'un batch neuf (CI + 1 bloc du vrai solveur) à chaque pas
gen_ci     = jax.jit(lambda k: jax.vmap(generate_initial_data_euler)(random.split(k, batch_size)))
gen_solv   = jax.jit(jax.vmap(lambda u: euler_solver(u, T_bloc(u))[0]))
gen_batch  = jax.jit(lambda k: (lambda u: (u, jax.vmap(lambda v: euler_solver(v, T_bloc(v))[0])(u)))(
                 jax.vmap(generate_initial_data_euler)(random.split(k, batch_size))))

@jax.jit
def pas_en_ligne(params, opt_state, k):   # génération + pas d'entraînement dans le même programme compilé
    u0, uf = gen_batch(k)
    return train_step(params, opt_state, u0, uf)

k_gen = random.PRNGKey(3)
print(f"\nApprentissage en ligne (batch neuf de {batch_size} à chaque pas) :")
t_ci   = chrono("  génération des CI", gen_ci, k_gen)
t_solv = chrono("  1 bloc du vrai solveur (cibles)", gen_solv, gen_ci(k_gen))
t_gen  = chrono("  génération complète (CI + solveur)", gen_batch, k_gen)
t_enl  = chrono("pas en ligne (génération + train_step)", pas_en_ligne, params, opt_state, k_gen)
print(f"  -> génération = {100 * t_gen / t_step:.0f} % d'un train_step ; pas en ligne {1e3 * t_enl:.2f} ms "
      f"contre {1e3 * t_step:.2f} ms (surcoût {100 * (t_enl / t_step - 1):.0f} %)")

# epoch en scan, comme run_epoch : détecte un surcoût du scan ou de l'indexation du jeu
n_b = N_BENCH // batch_size

@jax.jit
def epoch(params, opt_state, perm, u0s, ufs):   # jeu passé en argument comme dans run_epoch (pas en constante)
    def body(carry, idx):
        return train_step(*carry, u0s[idx], ufs[idx])[:2], None   # [:2] : sans l'indicateur de pas sauté
    return jax.lax.scan(body, (params, opt_state), perm[: n_b * batch_size].reshape(n_b, batch_size))[0]

perm = random.permutation(random.PRNGKey(2), N_BENCH)
print(f"\nEpoch en scan sur {n_b} batches :")
t_ep = chrono(f"run_epoch ({n_b} pas)", epoch, params, opt_state, perm, u0s, ufs)
print(f"  -> {1e3 * t_ep / n_b:.2f} ms par pas dans le scan (contre {1e3 * t_step:.2f} ms pour un train_step isolé)")
print(f"  -> extrapolation : {t_ep / n_b * 600000 / batch_size:.0f} s pour une epoch de 600 000 paires")

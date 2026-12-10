"""Genetic algorithm (neuroevolution) that learns to play Super Mario Bros 1-1 - no gradients, CPU only.

    python train.py --generations 100 --population 20 --workers 3 --until_clear
    python train.py --resume --generations 30          # continue from models\\population.npy

Every generation a whole population of Marios (default 20) plays the level at the same time (one emulator per worker process).
Fitness = furthest x distance reached (+ a big bonus for reaching the flag). Only the TOP 5 (--top_k) by distance breed:

    next generation = the 5 elites, unchanged
                    + children: crossover of two random top-5 parents + Gaussian mutation (some are mutated clones of one parent)
                    + a few brand-new random Marios

Every generation is saved as ONE scene, gifs\\gen_NNN.gif: the best Mario's screen is the background and the camera, all other
Marios of the population are drawn into it at their real position in the level (top 5 as coloured ghosts with a "#rank" label,
the rest as lighter pastel ghosts).
After the last generation the best Mario ever found plays once, alone: gifs\\final_single_play.gif.

Outputs (all inside this folder): models\\best_genome.npy, models\\population.npy, models\\ga_state.json,
history.csv, gifs\\*.gif. A fresh run (without --resume) first moves older results to archive\\run_<time>\\.
"""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):    # tiny matrices: one BLAS thread per process
    _os.environ.setdefault(_v, "1")                                          # (saves ~230 MB of commit memory per process)

import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import time

import numpy as np

import ga_env as g
import gif_tools


# --------------------------------------------------------------------------------------------------
# Genetic operators
# --------------------------------------------------------------------------------------------------
def crossover(rng, a, b):
    """Unit-wise crossover: every hidden unit (its incoming AND outgoing weights) comes from parent a or b.

    Keeping a unit's weights together preserves the little 'feature detectors' that evolved; mixing single
    weights would mostly destroy them.
    """
    child = a.copy()
    w1c = child[: g.W1_SIZE].reshape(g.N_HIDDEN, g.N_INPUTS + 1)
    w2c = child[g.W1_SIZE:].reshape(g.N_OUTPUTS, g.N_HIDDEN + 1)
    w1b = b[: g.W1_SIZE].reshape(g.N_HIDDEN, g.N_INPUTS + 1)
    w2b = b[g.W1_SIZE:].reshape(g.N_OUTPUTS, g.N_HIDDEN + 1)
    take = rng.random(g.N_HIDDEN) < 0.5
    w1c[take] = w1b[take]
    hidden_part = w2c[:, : g.N_HIDDEN]                       # a view: assigning through it edits `child`
    hidden_part[:, take] = w2b[:, : g.N_HIDDEN][:, take]
    if rng.random() < 0.5:
        w2c[:, -1] = w2b[:, -1]                              # output biases
    return child


def mutate(rng, genome, rate, sigma):
    """Add Gaussian noise to a random subset of the genes (in place)."""
    mask = rng.random(genome.size) < rate
    genome[mask] += rng.normal(0.0, sigma, int(mask.sum())).astype(np.float32)
    np.clip(genome, -8.0, 8.0, out=genome)
    return genome


def next_generation(rng, pop, fit, xs, flags, order, args, n_random, sigma, rate_mult=1.0, extra_parents=0, n_elite=None):
    """Breed the next population from the TOP-K Marios only (`order` = indices sorted best first).

    * the first `elite` Marios are copied unchanged and keep their known results (a run is deterministic: no re-evaluation)
    * children: crossover of two different random top-K parents (or, with probability 1-crossover_prob, a clone of one random
      top-K parent), then Gaussian mutation whose strength is drawn between 0.5x and 2x of the current setting
    * `n_random` brand-new random Marios keep a little diversity
    """
    size = len(pop)
    k = min(args.top_k, size)
    parents = [pop[i] for i in order[:k]]
    rest = list(order[k:])
    if extra_parents and rest:          # shake-up: a few Marios from outside the top K may also breed (more variety)
        parents += [pop[i] for i in rng.choice(rest, size=min(extra_parents, len(rest)), replace=False)]
        k = len(parents)
    elites = list(order[: (args.elite if n_elite is None else n_elite)])
    new = [pop[i].copy() for i in elites]
    new_fit = [fit[i] for i in elites]
    new_xs = [xs[i] for i in elites]
    new_flags = [flags[i] for i in elites]
    for _ in range(size - len(elites) - n_random):
        if k >= 2 and rng.random() < args.crossover_prob:
            a, b = rng.choice(k, size=2, replace=False)
            child = crossover(rng, parents[a], parents[b])
        else:
            child = parents[int(rng.integers(k))].copy()
        mutate(rng, child, min(0.6, args.mutation_rate * rate_mult * 2.0 ** rng.uniform(-1.0, 1.0)), sigma * 2.0 ** rng.uniform(-1.0, 1.0))
        new.append(child)
        new_fit.append(np.nan)
        new_xs.append(0.0)
        new_flags.append(False)
    for _ in range(n_random):
        new.append(g.random_genome(rng, right_bias=args.right_bias))
        new_fit.append(np.nan)
        new_xs.append(0.0)
        new_flags.append(False)
    return (np.stack(new).astype(np.float32), np.array(new_fit, dtype=np.float64),
            np.array(new_xs, dtype=np.float64), np.array(new_flags, dtype=bool))


# --------------------------------------------------------------------------------------------------
# Saving / loading
# --------------------------------------------------------------------------------------------------
def save_population(pop, fit, xs, flags, state):
    """models\\population.npy: one row per Mario = genome | fitness | furthest x | reached-the-flag (0/1)."""
    extra = np.stack([fit, xs, flags.astype(np.float64)], axis=1)
    np.save("models/population.npy", np.concatenate([pop, extra.astype(np.float32)], axis=1))
    with open("models/ga_state.json", "w") as fh:
        json.dump(state, fh, indent=2)


def load_population():
    if not os.path.exists("models/population.npy"):
        raise SystemExit("Nothing to resume: models\\population.npy does not exist. Start without --resume.")
    data = np.load("models/population.npy")
    with open("models/ga_state.json") as fh:
        state = json.load(fh)
    pop = data[:, : g.GENOME_SIZE].astype(np.float32)
    return pop, data[:, -3].astype(np.float64), data[:, -2].astype(np.float64), data[:, -1] > 0.5, state


def archive_previous_run(gif_dir):
    """A fresh run never overwrites an older one: its models, GIFs and history are moved to archive\\run_<time>\\."""
    parts = os.path.normpath(gif_dir).split(os.sep)
    inside = not os.path.isabs(gif_dir) and ".." not in parts          # only touch folders that live in this project folder
    old = [p for p in ("models", gif_dir if inside else None, "history.csv")
           if p and os.path.exists(p) and (not os.path.isdir(p) or os.listdir(p))]
    if not old:
        return
    dest = os.path.join("archive", "run_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(dest)
    for p in old:
        shutil.move(p, os.path.join(dest, os.path.basename(os.path.normpath(p))))
    print(f"Previous results moved to {dest}\\ (use --resume to continue them instead).", flush=True)


def lower_priority():
    """Below-normal CPU priority; the worker processes inherit it, so the GA yields to other jobs on a busy machine."""
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(5)


# --------------------------------------------------------------------------------------------------
# GIFs
# --------------------------------------------------------------------------------------------------
def generation_gif(pool, gen, pop, order, xs, tracks, args):
    """ONE scene with the whole generation: the best Mario's screen and camera, every other Mario drawn at its real position."""
    n_pop = len(pop)
    missing = [i for i in range(n_pop) if tracks[i] is None]       # elites carried over by --resume: replay them (runs are deterministic)
    if missing:
        replays = pool.map(g.worker_replay, [(pop[i], args.max_steps, args.stuck, None, True) for i in missing], chunksize=1)
        for i, (_, _, track) in zip(missing, replays):
            tracks[i] = track
    hero = int(order[0])
    result, clip, hero_track = pool.apply(g.worker_replay, ((pop[hero], args.max_steps, args.stuck, dict(step=4, cap=args.gif_max_frames), True),))
    if int(result["x"]) != int(xs[hero]):
        print(f"[warn] replay of the best Mario reached x={result['x']} but the evaluation said {int(xs[hero])}", flush=True)
    scene = list(tracks)
    scene[hero] = hero_track
    ranks = np.empty(n_pop, dtype=int)
    ranks[order] = np.arange(1, n_pop + 1)
    path = os.path.join(args.gif_dir, f"gen_{gen:03d}.gif")
    gif_tools.write_crowd_gif(path, clip, scene, ranks, hero, min(args.top_k, n_pop), f"gen {gen}  best {int(xs[hero])}")
    return path


def main():
    _os.chdir(_HERE)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--generations", type=int, default=40, help="generations to run in this invocation")
    p.add_argument("--population", type=int, default=20, help="Marios per generation (all play at the same time, all drawn into one scene)")
    p.add_argument("--top_k", type=int, default=5, help="only the K Marios with the furthest distance breed")
    p.add_argument("--elite", type=int, default=5, help="best Marios copied unchanged into the next generation")
    p.add_argument("--random", type=int, default=None, help="brand-new random Marios per generation (default population/10)")
    p.add_argument("--crossover_prob", type=float, default=0.8, help="share of children made by crossover (the rest are mutated clones)")
    p.add_argument("--workers", type=int, default=3, help="parallel emulators")
    p.add_argument("--low_priority", action="store_true", help="run at below-normal CPU priority (nice when other jobs are running)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", default=g.LEVEL)
    p.add_argument("--mutation_rate", type=float, default=0.08, help="probability that a gene is perturbed")
    p.add_argument("--sigma", type=float, default=0.25, help="initial std of the mutation noise")
    p.add_argument("--sigma_decay", type=float, default=0.985, help="sigma is multiplied by this every generation (min 0.05)")
    p.add_argument("--right_bias", type=float, default=0.5, help="initial bonus for the 'right' outputs of random networks")
    p.add_argument("--stagnation", type=int, default=15, help="shake-up when the best distance did not improve for this many generations (0 = never)")
    p.add_argument("--shake_random", type=float, default=0.4, help="shake-up: share of the new generation that is brand-new random Marios")
    p.add_argument("--shake_rate", type=float, default=2.5, help="shake-up: mutation rate multiplier (sigma is reset to its initial value, doubled for children)")
    p.add_argument("--shake_parents", type=int, default=6, help="shake-up: this many Marios from OUTSIDE the top K may also breed")
    p.add_argument("--max_steps", type=int, default=1500, help="decisions per run (4 emulator frames each)")
    p.add_argument("--stuck", type=int, default=100, help="end a run when the furthest x did not improve for this many decisions")
    p.add_argument("--gif_dir", default="gifs")
    p.add_argument("--gif_every", type=int, default=1, help="save the generation GIF every N generations")
    p.add_argument("--gif_max_frames", type=int, default=700, help="max frames of a generation GIF (a longer run is thinned to fit)")
    p.add_argument("--no_gifs", action="store_true", help="skip the per-generation GIFs (the final single-play GIF is still saved)")
    p.add_argument("--until_clear", action="store_true", help="stop as soon as a Mario reaches the flag")
    p.add_argument("--resume", action="store_true", help="continue from models\\population.npy")
    p.add_argument("--single_max_steps", type=int, default=4000, help="decision cap for the final single play")
    p.add_argument("--single_stuck", type=int, default=300, help="the final single play also ends after this many decisions without progress")
    p.add_argument("--single_gif_frames", type=int, default=1000, help="max GIF frames of the final single play (longer runs are thinned)")
    args = p.parse_args()
    args.top_k = max(1, min(args.top_k, args.population))
    args.elite = max(0, min(args.elite, args.population))

    if args.low_priority:
        lower_priority()
    if not args.resume:
        archive_previous_run(args.gif_dir)
    os.makedirs("models", exist_ok=True)
    os.makedirs(args.gif_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    def n_random_for(size):
        n = args.random if args.random is not None else max(1, size // 10)
        return max(0, min(n, size - args.elite))

    if args.resume:
        pop, fit, xs, flags, state = load_population()      # the saved population is the last *evaluated* generation
        sigma, start_gen, best_ever_fit = state["sigma"], state["generation"] + 1, state["best_ever_fitness"]
        best_genome = np.load("models/best_genome.npy")
        rng = np.random.default_rng(state["seed"] + start_gen)
        n_random = n_random_for(len(pop))
        pop, fit, xs, flags = next_generation(rng, pop, fit, xs, flags, np.argsort(-fit, kind="stable"), args, n_random, sigma)
        sigma = max(0.05, sigma * args.sigma_decay)
        print(f"Resuming at generation {start_gen}: population {len(pop)}, best so far {best_ever_fit:.0f}", flush=True)
    else:
        n_random = n_random_for(args.population)
        pop = np.stack([g.random_genome(rng, right_bias=args.right_bias) for _ in range(args.population)])
        fit = np.full(args.population, np.nan)
        xs, flags = np.zeros(args.population), np.zeros(args.population, dtype=bool)
        sigma, start_gen, best_ever_fit, best_genome = args.sigma, 1, -1.0, None
    n_pop = len(pop)
    k = min(args.top_k, n_pop)
    best_x_seen, last_improve = (float(np.nanmax(xs)) if args.resume else -1.0), start_gen

    print(f"genome = {g.GENOME_SIZE} weights (MLP {g.N_INPUTS}-{g.N_HIDDEN}-{g.N_OUTPUTS}) | population {n_pop} | top {k} breed | "
          f"elite {args.elite}, random {n_random} | workers {args.workers}", flush=True)
    pool = mp.get_context("spawn").Pool(args.workers, initializer=g.worker_init,
                                        initargs=(args.level, args.max_steps, args.stuck, not args.no_gifs))
    tracks = [None] * n_pop                                     # where each Mario was during its run (for the generation GIF)
    history_new = not os.path.exists("history.csv")
    try:
        for gen in range(start_gen, start_gen + args.generations):
            t0 = time.time()
            todo = np.where(np.isnan(fit))[0]
            for i, (r, track) in zip(todo, pool.map(g.worker_eval, [pop[i] for i in todo], chunksize=1)):
                fit[i], xs[i], flags[i], tracks[i] = r["fitness"], r["x"], r["flag"], track
            order = np.argsort(-fit, kind="stable")             # best first; ties keep the older (elite) Mario in front
            best = int(order[0])
            top_x = [int(xs[i]) for i in order[:k]]
            if fit[best] > best_ever_fit:
                best_ever_fit, best_genome = float(fit[best]), pop[best].copy()
                np.save("models/best_genome.npy", best_genome)

            gif_name = ""
            if not args.no_gifs and (gen - start_gen) % args.gif_every == 0:
                gif_name = os.path.basename(generation_gif(pool, gen, pop, order, xs, tracks, args))

            seconds = time.time() - t0
            print(f"gen {gen:03d} | best fitness {fit[best]:.0f} (x_pos {int(xs[best])}, flag {bool(flags[best])}) | "
                  f"top{k} x {top_x} | mean {np.mean(fit):.0f} | time {seconds:.0f}s", flush=True)
            with open("history.csv", "a", newline="") as fh:
                w = csv.writer(fh)
                if history_new:
                    w.writerow(["generation", "best_fitness", "best_x", "best_flag"] + [f"top{n + 1}_x" for n in range(k)] +
                               ["mean_fitness", "median_fitness", "best_ever_fitness", "sigma", "seconds", "gif"])
                    history_new = False
                w.writerow([gen, f"{fit[best]:.0f}", int(xs[best]), bool(flags[best])] + top_x +
                           [f"{np.mean(fit):.1f}", f"{np.median(fit):.1f}", f"{best_ever_fit:.0f}", f"{sigma:.4f}", f"{seconds:.1f}", gif_name])
            save_population(pop, fit, xs, flags, {"generation": gen, "sigma": sigma, "seed": args.seed,
                                                  "best_ever_fitness": best_ever_fit, "population": n_pop})

            if args.until_clear and flags.any():
                print(f"[clear] generation {gen}: a Mario reached the flag - stopping.", flush=True)
                break
            if xs[best] > best_x_seen + 8:
                best_x_seen, last_improve = float(xs[best]), gen
            if gen < start_gen + args.generations - 1:
                shake = args.stagnation > 0 and gen - last_improve >= args.stagnation
                n_el, n_rand, rate_mult, extra = args.elite, n_random, 1.0, 0
                if shake:                                       # stuck: more randomness for this one generation
                    sigma = max(sigma, args.sigma)
                    n_el = min(args.elite, 2)
                    n_rand = max(n_random, int(args.shake_random * (n_pop - n_el)))
                    rate_mult, extra = args.shake_rate, args.shake_parents
                    last_improve = gen
                    print(f"[shake-up] no progress for {args.stagnation} generations (best x {int(best_x_seen)}): "
                          f"sigma {sigma:.2f}, mutation x{rate_mult}, {n_rand} random Marios, {extra} extra parents", flush=True)
                tracks = [tracks[i] for i in order[:n_el]] + [None] * (n_pop - n_el)      # the elites keep theirs
                pop, fit, xs, flags = next_generation(rng, pop, fit, xs, flags, order, args, n_rand, sigma,
                                                      rate_mult=rate_mult, extra_parents=extra, n_elite=n_el)
                sigma = max(0.05, sigma * args.sigma_decay)

        # ---- "play for single": the best Mario ever plays once, alone ----
        rec = dict(step=4, cap=args.single_gif_frames)
        single, clip, _ = pool.apply(g.worker_replay, ((best_genome, args.single_max_steps, args.single_stuck, rec, False),))
        path = os.path.join(args.gif_dir, "final_single_play.gif")
        gif_tools.write_single_gif(clip, path)
        print(f"[single] best Mario played alone: x_pos={single['x']} flag={single['flag']} steps={single['steps']} "
              f"fitness={single['fitness']:.0f} -> {path}", flush=True)
        print(f"Done. Best fitness {best_ever_fit:.0f}. Genome: models\\best_genome.npy  History: history.csv  GIFs: {args.gif_dir}\\", flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted - the last finished generation is saved (models\\population.npy, models\\best_genome.npy).", flush=True)
        pool.terminate()
        return
    finally:
        pool.close()
    pool.join()


if __name__ == "__main__":
    main()

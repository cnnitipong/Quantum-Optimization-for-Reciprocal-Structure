"""genetic.py -- genetic algorithm for categorical variables with a fixed number of evaluations."""
import numpy as np


def genetic_algorithm(objective_fn, cat_counts, n_evals, pop_size=40,
                       seed=0, mutation_rate=0.15, elite_frac=0.1):
    rng = np.random.default_rng(seed)
    dims = len(cat_counts)
    n_generations = max(int(np.ceil(n_evals / pop_size)), 1)

    def rand_ind():
        return [int(rng.integers(0, c)) for c in cat_counts]

    pop = [rand_ind() for _ in range(pop_size)]
    fitness = [objective_fn(ind) for ind in pop]
    n_calls = pop_size
    best_idx = int(np.argmin(fitness))
    best_x, best_f = list(pop[best_idx]), fitness[best_idx]
    history = [best_f] * pop_size
    n_elite = max(1, int(elite_frac * pop_size))

    while n_calls < n_evals:
        order = np.argsort(fitness)
        elites = [pop[i] for i in order[:n_elite]]
        new_pop = [list(e) for e in elites]
        while len(new_pop) < pop_size:
            i1, i2 = rng.integers(0, pop_size, size=2)
            p1 = pop[i1] if fitness[i1] < fitness[i2] else pop[i2]
            i3, i4 = rng.integers(0, pop_size, size=2)
            p2 = pop[i3] if fitness[i3] < fitness[i4] else pop[i4]
            child = [p1[d] if rng.random() < 0.5 else p2[d] for d in range(dims)]
            for d in range(dims):
                if rng.random() < mutation_rate:
                    child[d] = int(rng.integers(0, cat_counts[d]))
            new_pop.append(child)
        pop = new_pop[:pop_size]
        fitness = []
        for ind in pop:
            if n_calls >= n_evals:
                fitness.append(np.inf)
                continue
            f = objective_fn(ind)
            fitness.append(f)
            n_calls += 1
            if f < best_f:
                best_f, best_x = f, list(ind)
            history.append(best_f)
    history = np.array(history[:n_evals])
    return dict(best_x=best_x, best_f=best_f, history=history)

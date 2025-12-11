import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List

class DifferentialEvolution:
    def __init__(self, objective_func: Callable, bounds: List[Tuple[float, float]],
                 pop_size: int = 50, max_iter: int = 200):
        self.func = objective_func
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
      
    def initialize_population(self) -> np.ndarray:
        return np.random.uniform(self.lower, self.upper, (self.pop_size, self.dim))
   
    def rand_1(self, population: np.ndarray, F: float, CR: float) -> Tuple[np.ndarray, List[float], float]:
        history = []
        pop = population.copy()
        fitness = np.array([self.func(ind) for ind in pop])
      
        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                indices = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2, r3 = np.random.choice(indices, 3, replace=False)
                mutant = pop[r1] + F * (pop[r2] - pop[r3])
                mutant = np.clip(mutant, self.lower, self.upper)
                
                trial = pop[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR or j == j_rand:
                        trial[j] = mutant[j]
              
                trial_fitness = self.func(trial)
                if trial_fitness < fitness[i]:
                    pop[i] = trial
                    fitness[i] = trial_fitness
          
            history.append(np.min(fitness))
      
        best_idx = np.argmin(fitness)
        return pop[best_idx], history, fitness[best_idx]
   
    def best_1(self, population: np.ndarray, F: float, CR: float) -> Tuple[np.ndarray, List[float], float]:
        history = []
        pop = population.copy()
        fitness = np.array([self.func(ind) for ind in pop])
      
        for _ in range(self.max_iter):
            best_idx = np.argmin(fitness)
            x_best = pop[best_idx]
          
            for i in range(self.pop_size):
                indices = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2 = np.random.choice(indices, 2, replace=False)
                mutant = x_best + F * (pop[r1] - pop[r2])
                mutant = np.clip(mutant, self.lower, self.upper)
                
                trial = pop[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR or j == j_rand:
                        trial[j] = mutant[j]
              
                trial_fitness = self.func(trial)
                if trial_fitness < fitness[i]:
                    pop[i] = trial
                    fitness[i] = trial_fitness
          
            history.append(np.min(fitness))
      
        best_idx = np.argmin(fitness)
        return pop[best_idx], history, fitness[best_idx]
   
    def jDE(self, population: np.ndarray, tau1: float = 0.1, tau2: float = 0.1,
            F_init: float = 0.5, CR_init: float = 0.9) -> Tuple[np.ndarray, List[float], float]:
        history = []
        pop = population.copy()
        fitness = np.array([self.func(ind) for ind in pop])
      
        F_values = np.full(self.pop_size, F_init)
        CR_values = np.full(self.pop_size, CR_init)
      
        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                if np.random.rand() < tau1:
                    F_values[i] = 0.1 + 0.8 * np.random.rand()
                if np.random.rand() < tau2:
                    CR_values[i] = np.random.rand()
              
                F_i = F_values[i]
                CR_i = CR_values[i]
              
                indices = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2, r3 = np.random.choice(indices, 3, replace=False)
                mutant = pop[r1] + F_i * (pop[r2] - pop[r3])
                mutant = np.clip(mutant, self.lower, self.upper)
                
                trial = pop[i].copy()
                j_rand = np.random.randint(self.dim)
                for j in range(self.dim):
                    if np.random.rand() < CR_i or j == j_rand:
                        trial[j] = mutant[j]
              
                trial_fitness = self.func(trial)
                if trial_fitness < fitness[i]:
                    pop[i] = trial
                    fitness[i] = trial_fitness
          
            history.append(np.min(fitness))
      
        best_idx = np.argmin(fitness)
        return pop[best_idx], history, fitness[best_idx]


def sphere(x: np.ndarray) -> float:
    return np.sum(x**2)

def rastrigin(x: np.ndarray) -> float:
    n = len(x)
    return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def rosenbrock(x: np.ndarray) -> float:
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

def run_experiments(n_runs: int = 30):
    test_configs = [
        {"name": "Sphere", "func": sphere, "dim": 10, "bounds": (-5.12, 5.12)},
        {"name": "Sphere", "func": sphere, "dim": 30, "bounds": (-5.12, 5.12)},
        {"name": "Rastrigin", "func": rastrigin, "dim": 10, "bounds": (-5.12, 5.12)},
        {"name": "Rastrigin", "func": rastrigin, "dim": 30, "bounds": (-5.12, 5.12)},
        {"name": "Rosenbrock", "func": rosenbrock, "dim": 10, "bounds": (-5.12, 5.12)},
        {"name": "Rosenbrock", "func": rosenbrock, "dim": 30, "bounds": (-5.12, 5.12)},
    ]
    
    algorithms = [
        {"name": "Rand/1", "method": "rand_1", "F": 0.5, "CR": 0.8},
        {"name": "Best/1", "method": "best_1", "F": 0.5, "CR": 0.8},
        {"name": "jDE", "method": "jDE", "tau1": 0.1, "tau2": 0.1},
    ]
    
    pop_size = 50
    max_iter = 200
    
    results = []
    all_histories = {}
    
    print("=" * 80)
    print("DIFERENCIÁLNÍ EVOLUCE - EXPERIMENTÁLNÍ VYHODNOCENÍ")
    print("=" * 80)
    print(f"Počet běhů: {n_runs}")
    print(f"Velikost populace: {pop_size}")
    print(f"Maximální iterace: {max_iter}")
    print("=" * 80)
    
    for config in test_configs:
        func_name = config["name"]
        func = config["func"]
        dim = config["dim"]
        bounds = [(config["bounds"][0], config["bounds"][1])] * dim
        
        print(f"\n>>> Testovací funkce: {func_name} (D={dim})")
        print("-" * 80)
        
        for algo in algorithms:
            algo_name = algo["name"]
            method_name = algo["method"]
            
            de = DifferentialEvolution(func, bounds, pop_size, max_iter)
            
            fitness_results = []
            histories = []
            
            for run in range(n_runs):
                init_pop = de.initialize_population()
                
                if method_name == "jDE":
                    _, history, final_fitness = de.jDE(
                        init_pop, algo["tau1"], algo["tau2"]
                    )
                else:
                    method = getattr(de, method_name)
                    _, history, final_fitness = method(init_pop, algo["F"], algo["CR"])
                                
                fitness_results.append(final_fitness)
                histories.append(history)
            
            # Statistiky
            best = np.min(fitness_results)
            worst = np.max(fitness_results)
            mean = np.mean(fitness_results)
            median = np.median(fitness_results)
            std = np.std(fitness_results)
            
            results.append({
                "Function": func_name,
                "Algorithm": algo_name,
                "Dimension": dim,
                "Best": best,
                "Worst": worst,
                "Mean": mean,
                "Median": median,
                "Std": std
            })
            
            key = f"{func_name}_D{dim}_{algo_name}"
            all_histories[key] = np.array(histories)
            
            print(f"{algo_name:10s} | Best: {best:.6e} | Worst: {worst:.6e} | "
                  f"Mean: {mean:.6e} | Std: {std:.6e}")
    
    plot_convergence(all_histories, test_configs, algorithms)
    
    print("\n" + "=" * 80)
    print("SOUHRNNÉ STATISTIKY")
    print("=" * 80)
    print(f"{'Funkce':<12} {'Algoritmus':<10} {'Dim':<5} {'Nejlepší':<12} "
          f"{'Nejhorší':<12} {'Průměr':<12} {'Medián':<12} {'Std. dev.':<12}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['Function']:<12} {r['Algorithm']:<10} {r['Dimension']:<5} "
              f"{r['Best']:<12.6e} {r['Worst']:<12.6e} {r['Mean']:<12.6e} "
              f"{r['Median']:<12.6e} {r['Std']:<12.6e}")
    
    print("=" * 80)
    
    return results, all_histories


def plot_convergence(histories, test_configs, algorithms):
    unique_functions = list(set([f"{c['name']}_D{c['dim']}" for c in test_configs]))
    
    n_funcs = len(unique_functions)
    _, axes = plt.subplots(1, n_funcs, figsize=(6*n_funcs, 5))
    if n_funcs == 1:
        axes = [axes]
    
    for idx, func_key in enumerate(unique_functions):
        ax = axes[idx]
        
        for algo in algorithms:
            algo_name = algo["name"]
            key = f"{func_key}_{algo_name}"
            
            if key in histories:
                hist_array = histories[key]
                mean_hist = np.mean(hist_array, axis=0)
                std_hist = np.std(hist_array, axis=0)
                
                iterations = range(len(mean_hist))
                ax.semilogy(iterations, mean_hist, label=algo_name, linewidth=2)
                ax.fill_between(iterations, 
                               mean_hist - std_hist, 
                               mean_hist + std_hist, 
                               alpha=0.2)
        
        ax.set_xlabel('Iterace', fontsize=11)
        ax.set_ylabel('Fitness (log škála)', fontsize=11)
        ax.set_title(f'{func_key}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('de_convergence_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Graf uložen jako 'de_convergence_comparison.png'")
    plt.show()


if __name__ == "__main__":
    np.random.seed(42)
    results, histories = run_experiments(n_runs=30)
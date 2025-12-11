import numpy as np
import matplotlib.pyplot as plt

class PSO:
    def __init__(self, func, dim, bounds, np_size, maxfes, variant_config):
        """
        Inicializace PSO algoritmu
        
        Args:
            func: optimalizační funkce
            dim: dimenze problému
            bounds: hranice (tuple: (min, max))
            np_size: velikost populace
            maxfes: maximální počet evaluací
            variant_config: dict s konfigurací varianty
        """
        self.func = func
        self.dim = dim
        self.bounds = bounds
        self.np = np_size
        self.maxfes = maxfes
        self.config = variant_config
        
        self.range = bounds[1] - bounds[0]
        self.vmax = 0.2 * self.range
        self.fes = 0
        self.convergence = []
        
        # Inicializace roje
        self.initialize_swarm()
    
    def initialize_swarm(self):
        """Inicializace částic"""
        # Pozice a rychlosti
        self.positions = np.random.uniform(
            self.bounds[0], self.bounds[1], (self.np, self.dim)
        )
        self.velocities = np.random.uniform(
            -self.vmax, self.vmax, (self.np, self.dim)
        )
        
        # Evaluace počátečních pozic
        self.fitness = np.array([self.func(p) for p in self.positions])
        self.fes += self.np
        
        # Osobní nejlepší
        self.p_best = self.positions.copy()
        self.p_best_fitness = self.fitness.copy()
        
        # Globální nejlepší
        self.g_best_idx = np.argmin(self.p_best_fitness)
        self.g_best = self.p_best[self.g_best_idx].copy()
        self.g_best_fitness = self.p_best_fitness[self.g_best_idx]
        
        # Pro kruhovou topologii
        if self.config['topology'] == 'ring':
            self.initialize_ring_topology()
        
        self.convergence.append((0, self.g_best_fitness))
    
    def initialize_ring_topology(self):
        """Inicializace kruhové topologie"""
        self.l_best = self.p_best.copy()
        self.l_best_fitness = self.p_best_fitness.copy()
        
        # Definice sousedů pro každou částici
        neighborhood_size = self.config['neighborhood_size']
        self.neighbors = []
        for i in range(self.np):
            neighbors = []
            for j in range(-neighborhood_size, neighborhood_size + 1):
                if j != 0:
                    neighbors.append((i + j) % self.np)
            self.neighbors.append(neighbors)
    
    def update_ring_topology(self):
        """Aktualizace lokálních nejlepších pro kruhovou topologii"""
        for i in range(self.np):
            # Najdi nejlepšího v sousedství
            best_idx = i
            best_fitness = self.p_best_fitness[i]
            
            for neighbor_idx in self.neighbors[i]:
                if self.p_best_fitness[neighbor_idx] < best_fitness:
                    best_idx = neighbor_idx
                    best_fitness = self.p_best_fitness[neighbor_idx]
            
            self.l_best[i] = self.p_best[best_idx].copy()
            self.l_best_fitness[i] = best_fitness
    
    def get_inertia_weight(self):
        """Výpočet setrvačnosti"""
        if self.config['inertia_type'] == 'linear':
            # Lineární pokles z 0.8 na 0.3
            progress = self.fes / self.maxfes
            return 0.8 - (0.8 - 0.3) * progress
        else:
            return self.config['w']
    
    def optimize(self):
        """Hlavní optimalizační cyklus"""
        while self.fes < self.maxfes:
            w = self.get_inertia_weight()
            
            # Aktualizace lokálních nejlepších pro ring topologii
            if self.config['topology'] == 'ring':
                self.update_ring_topology()
            
            # Pro každou částici
            for i in range(self.np):
                # Určení atraktoru (gBest nebo lBest)
                if self.config['topology'] == 'star':
                    attractor = self.g_best
                else:  # ring
                    attractor = self.l_best[i]
                
                # Aktualizace rychlosti
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)
                
                self.velocities[i] = (
                    w * self.velocities[i] +
                    self.config['c1'] * r1 * (self.p_best[i] - self.positions[i]) +
                    self.config['c2'] * r2 * (attractor - self.positions[i])
                )
                
                # Omezení rychlosti
                self.velocities[i] = np.clip(self.velocities[i], -self.vmax, self.vmax)
                
                # Aktualizace pozice
                self.positions[i] += self.velocities[i]
                
                # Ošetření hranic (odraz)
                for d in range(self.dim):
                    if self.positions[i, d] < self.bounds[0]:
                        self.positions[i, d] = self.bounds[0]
                        self.velocities[i, d] *= -0.5
                    elif self.positions[i, d] > self.bounds[1]:
                        self.positions[i, d] = self.bounds[1]
                        self.velocities[i, d] *= -0.5
                
                # Evaluace
                self.fitness[i] = self.func(self.positions[i])
                self.fes += 1
                
                # Aktualizace pBest
                if self.fitness[i] < self.p_best_fitness[i]:
                    self.p_best[i] = self.positions[i].copy()
                    self.p_best_fitness[i] = self.fitness[i]
                
                # Aktualizace gBest
                if self.fitness[i] < self.g_best_fitness:
                    self.g_best = self.positions[i].copy()
                    self.g_best_fitness = self.fitness[i]
                
                if self.fes >= self.maxfes:
                    break
            
            # Zaznamenání konvergence
            if self.fes % 100 == 0 or self.fes >= self.maxfes:
                self.convergence.append((self.fes, self.g_best_fitness))
        
        return self.g_best, self.g_best_fitness, self.convergence


# Testovací funkce
def sphere(x):
    """Sphere funkce - optimum: f(0,...,0) = 0"""
    return np.sum(x**2)

def rosenbrock(x):
    """Rosenbrock funkce - optimum: f(1,...,1) = 0"""
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

def rastrigin(x):
    """Rastrigin funkce - optimum: f(0,...,0) = 0"""
    A = 10
    return A * len(x) + np.sum(x**2 - A * np.cos(2 * np.pi * x))

def ackley(x):
    """Ackley funkce - optimum: f(0,...,0) = 0"""
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e


# Definice variant PSO
variants = [
    {
        'name': 'Varianta 1: Lineární setrvačnost (0.8→0.3), c1=c2=2, hvězda',
        'inertia_type': 'linear',
        'w': None,
        'c1': 2.0,
        'c2': 2.0,
        'topology': 'star'
    },
    {
        'name': 'Varianta 2: Konstantní w=0.7, c1=c2=1.49618, hvězda',
        'inertia_type': 'constant',
        'w': 0.7,
        'c1': 1.49618,
        'c2': 1.49618,
        'topology': 'star'
    },
    {
        'name': 'Varianta 3: Konstantní w=0.6, c1=c2=1.49618, kruh',
        'inertia_type': 'constant',
        'w': 0.6,
        'c1': 1.49618,
        'c2': 1.49618,
        'topology': 'ring',
        'neighborhood_size': 1
    }
]

# Testovací funkce s jejich parametry
test_functions = {
    'Sphere': {
        'func': sphere,
        'dim': 30,
        'bounds': (-100, 100),
        'optimum': 0
    },
    'Rosenbrock': {
        'func': rosenbrock,
        'dim': 30,
        'bounds': (-5, 10),
        'optimum': 0
    },
    'Rastrigin': {
        'func': rastrigin,
        'dim': 30,
        'bounds': (-5.12, 5.12),
        'optimum': 0
    },
    'Ackley': {
        'func': ackley,
        'dim': 30,
        'bounds': (-32.768, 32.768),
        'optimum': 0
    }
}


def run_experiments(np_size=30, maxfes=10000, n_runs=10):
    """
    Spuštění experimentů pro všechny varianty a funkce
    
    Args:
        np_size: velikost populace
        maxfes: maximální počet evaluací
        n_runs: počet nezávislých běhů
    """
    results = {}
    
    print(f"Nastavení: NP={np_size}, MAXFES={maxfes}, Počet běhů={n_runs}\n")
    print("="*80)
    
    for func_name, func_config in test_functions.items():
        print(f"\n{func_name} funkce (dim={func_config['dim']}, optimum={func_config['optimum']})")
        print("-"*80)
        
        results[func_name] = {}
        
        for variant in variants:
            print(f"\n{variant['name']}")
            
            best_fitness_list = []
            convergence_data = []
            
            # Spuštění n_runs nezávislých běhů
            for run in range(n_runs):
                pso = PSO(
                    func=func_config['func'],
                    dim=func_config['dim'],
                    bounds=func_config['bounds'],
                    np_size=np_size,
                    maxfes=maxfes,
                    variant_config=variant
                )
                
                best_pos, best_fit, convergence = pso.optimize()
                best_fitness_list.append(best_fit)
                convergence_data.append(convergence)
                
                print(f"  Běh {run+1}: {best_fit:.6e}")
            
            # Statistiky
            best_fitness_array = np.array(best_fitness_list)
            mean_fitness = np.mean(best_fitness_array)
            std_fitness = np.std(best_fitness_array)
            min_fitness = np.min(best_fitness_array)
            max_fitness = np.max(best_fitness_array)
            
            print(f"\n  Průměr: {mean_fitness:.6e}")
            print(f"  Std:    {std_fitness:.6e}")
            print(f"  Min:    {min_fitness:.6e}")
            print(f"  Max:    {max_fitness:.6e}")
            
            results[func_name][variant['name']] = {
                'mean': mean_fitness,
                'std': std_fitness,
                'min': min_fitness,
                'max': max_fitness,
                'all_results': best_fitness_list,
                'convergence': convergence_data
            }
    
    return results


def plot_convergence(results, func_name):
    """Vykreslení konvergenčních křivek"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Konvergence pro {func_name} funkci', fontsize=16)
    
    for idx, variant in enumerate(variants):
        ax = axes[idx]
        variant_name = variant['name']
        convergence_data = results[func_name][variant_name]['convergence']
        
        # Vykreslení všech běhů
        for conv in convergence_data:
            fes_values = [c[0] for c in conv]
            fitness_values = [c[1] for c in conv]
            ax.semilogy(fes_values, fitness_values, alpha=0.3, color='blue')
        
        # Průměrná křivka
        max_len = max(len(conv) for conv in convergence_data)
        avg_fes = [conv[0][0] for conv in convergence_data if len(conv) > 0]
        
        ax.set_xlabel('Počet evaluací (FES)')
        ax.set_ylabel('Fitness (log scale)')
        ax.set_title(f'Varianta {idx+1}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# Spuštění experimentů
if __name__ == "__main__":
    # Parametry
    NP_SIZE = 30
    MAXFES = 10000
    N_RUNS = 10
    
    # Spuštění experimentů
    results = run_experiments(NP_SIZE, MAXFES, N_RUNS)
    
    # Vykreslení konvergenčních grafů
    for func_name in test_functions.keys():
        fig = plot_convergence(results, func_name)
        plt.savefig(f'convergence_{func_name.lower()}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print("\n" + "="*80)
    print("Experimenty dokončeny! Grafy uloženy jako PNG soubory.")
    print("="*80)
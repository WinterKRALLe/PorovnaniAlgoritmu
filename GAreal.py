import numpy as np
import matplotlib.pyplot as plt
import struct

BOUNDS = {
    'schwefel': (-500, 500),
    'sphere': (-100, 100),
    'rosenbrock': (-30, 30)
}

def schwefel(x):
    """Mnoho lokálních minim, globální je daleko od středu."""
    d = len(x)
    return 418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x))))

def sphere(x):
    """Jednoduchá "miska", globální minimum v [0,0...]."""
    return np.sum(x**2)

def rosenbrock(x):
    """Úzké údolí, těžké na trefení dna."""
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

FUNCTIONS = {
    'schwefel': schwefel,
    'sphere': sphere,
    'rosenbrock': rosenbrock
}

def real_to_ieee754(x):
    bits = struct.pack('>f', x)
    return ''.join(f'{b:08b}' for b in bits)

def ieee754_to_real(bits):
    bytes_val = int(bits, 2).to_bytes(4, byteorder='big')
    return struct.unpack('>f', bytes_val)[0]

def real_to_fixed(x, min_val, max_val, n_bits=32):
    norm = (x - min_val) / (max_val - min_val)
    max_int = (2**n_bits) - 1
    int_val = int(norm * max_int)
    int_val = max(0, min(int_val, max_int))
    return format(int_val, f'0{n_bits}b')

def fixed_to_real(bits, min_val, max_val):
    int_val = int(bits, 2)
    max_int = (2**len(bits)) - 1
    norm = int_val / max_int
    return min_val + norm * (max_val - min_val)

def real_to_bcd(x, min_val, max_val, n_bits=32):
    norm = (x - min_val) / (max_val - min_val)
    val = int(norm * 9999999)
    
    bcd_str = ""
    for _ in range(n_bits // 4):
        digit = val % 10
        bcd_str = format(digit, '04b') + bcd_str
        val //= 10
    return bcd_str

def bcd_to_real(bits, min_val, max_val):
    val = 0
    for i in range(0, len(bits), 4):
        chunk = bits[i:i+4]
        digit = int(chunk, 2)
        val = val * 10 + (digit % 10)
    norm = val / 9999999
    return min_val + norm * (max_val - min_val)

class GeneticAlgorithm:
    def __init__(self, func, bounds, dim, pop_size=100, mode='real_normal'):
        self.func = func
        self.bounds = bounds 
        self.dim = dim
        self.pop_size = pop_size
        self.mode = mode 
        
        # Parametry
        self.mutation_rate = 0.1 
        self.sigma = 1.0         
        self.history = []
        self.fes_history = []  # NOVÉ: přesné FES hodnoty
        self.fes = 0  # NOVÉ: počítadlo evaluací

    def initialize_pop(self):
        min_v, max_v = self.bounds
        return np.random.uniform(min_v, max_v, (self.pop_size, self.dim))

    def encode(self, individual):
        bits = ""
        min_v, max_v = self.bounds
        for val in individual:
            if self.mode == 'ieee754':
                bits += real_to_ieee754(val)
            elif self.mode == 'fixed':
                bits += real_to_fixed(val, min_v, max_v)
            elif self.mode == 'bcd':
                bits += real_to_bcd(val, min_v, max_v)
        return bits

    def decode(self, bits):
        values = []
        min_v, max_v = self.bounds
        step = 32 
        
        for i in range(0, len(bits), step):
            chunk = bits[i:i+step]
            val = 0.0
            try:
                if self.mode == 'ieee754':
                    val = ieee754_to_real(chunk)
                    if not np.isfinite(val):
                        val = np.random.uniform(min_v, max_v)
                elif self.mode == 'fixed':
                    val = fixed_to_real(chunk, min_v, max_v)
                elif self.mode == 'bcd':
                    val = bcd_to_real(chunk, min_v, max_v)
            except:
                val = np.random.uniform(min_v, max_v)
            
            values.append(np.clip(val, min_v, max_v))
        return np.array(values)

    def mutate_bits(self, bits):
        bits_list = list(bits)
        if len(bits_list) > 0:
            prob = 1.0 / len(bits_list)
            for i in range(len(bits_list)):
                if np.random.random() < prob:
                    bits_list[i] = '1' if bits_list[i] == '0' else '0'
        return "".join(bits_list)

    def evaluate_safe(self, individual):
        """Bezpečná evaluace s počítáním FES"""
        self.fes += 1
        return self.func(individual)

    def run(self, max_evals=10000):
        population = self.initialize_pop()
        self.fes = 0
        self.history = []
        self.fes_history = []

        # Počáteční evaluace populace
        fitness = np.array([self.evaluate_safe(ind) for ind in population])
        
        min_fit = np.min(fitness)
        if not np.isfinite(min_fit):
            min_fit = 1e9
        self.history.append(min_fit)
        self.fes_history.append(self.fes)

        while self.fes < max_evals:
            new_pop = []
            
            while len(new_pop) < self.pop_size and self.fes < max_evals:
                # Turnajová selekce
                idx1 = np.random.choice(len(population), 3)
                p1 = population[idx1[np.argmin(fitness[idx1])]]
                
                idx2 = np.random.choice(len(population), 3)
                p2 = population[idx2[np.argmin(fitness[idx2])]]

                # Křížení a Mutace
                if 'real' in self.mode:
                    point = np.random.randint(1, self.dim)
                    c1 = np.concatenate([p1[:point], p2[point:]])
                    
                    if np.random.random() < self.mutation_rate:
                        idx = np.random.randint(0, self.dim)
                        if self.mode == 'real_normal':
                            c1[idx] += np.random.normal(0, self.sigma)
                        else: 
                            c1[idx] = np.random.uniform(self.bounds[0], self.bounds[1])
                        c1 = np.clip(c1, self.bounds[0], self.bounds[1])
                    new_pop.append(c1)

                else: # Binární režimy
                    b1 = self.encode(p1)
                    b2 = self.encode(p2)
                    
                    cut = np.random.randint(1, len(b1))
                    child_bits = b1[:cut] + b2[cut:]
                    child_bits = self.mutate_bits(child_bits)
                    
                    child = self.decode(child_bits)
                    new_pop.append(child)

            # Oříznutí na pop_size (pokud jsme překročili)
            new_pop = new_pop[:self.pop_size]
            population = np.array(new_pop)
            
            # Evaluace nové populace (kontrola limitu)
            fitness = []
            for ind in population:
                if self.fes >= max_evals:
                    break
                fitness.append(self.evaluate_safe(ind))
            
            if len(fitness) > 0:
                fitness = np.array(fitness)
                min_fit = np.min(fitness)
                if not np.isfinite(min_fit):
                    min_fit = self.history[-1] if self.history else 1e9
                self.history.append(min_fit)
                self.fes_history.append(self.fes)
            
        # Vrátíme výsledky ve formátu kompatibilním s main.py
        # main.py očekává: final_fitness, history_for_plot [(fes, fitness), ...]
        history_for_plot = list(zip(self.fes_history, self.history))
        final_fitness = self.history[-1] if self.history else 1e9
        
        return final_fitness, history_for_plot
    
def run_all():
    variants = ['ieee754', 'fixed', 'bcd', 'real_normal', 'real_uniform']
    n_runs = 10
    
    _, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    print("Spouštím výpočty...")

    for i, (func_name, func) in enumerate(FUNCTIONS.items()):
        print(f"\n--- {func_name.upper()} ---")
        ax = axes[i]
        bounds = BOUNDS[func_name]
        
        for variant in variants:
            results = []
            histories = []
            
            for _ in range(n_runs):
                ga = GeneticAlgorithm(func, bounds, dim=10, mode=variant)
                best_val, hist = ga.run()
                results.append(best_val)
                
                # Konverze historie pro průměrování
                fes_vals = [h[0] for h in hist]
                fit_vals = [h[1] for h in hist]
                histories.append((fes_vals, fit_vals))
            
            # Průměrná historie (zjednodušená verze)
            max_fes = max([h[0][-1] for h in histories])
            avg_history = []
            for fes_val in range(0, int(max_fes), 100):
                fits_at_fes = []
                for fes_vals, fit_vals in histories:
                    # Najdi nejbližší hodnotu
                    idx = np.searchsorted(fes_vals, fes_val)
                    if idx < len(fit_vals):
                        fits_at_fes.append(fit_vals[idx])
                if fits_at_fes:
                    avg_history.append(np.mean(fits_at_fes))
            
            print(f"{variant:<15}: Mean={np.mean(results):.4f}, Min={np.min(results):.4f}")
            
            ax.plot(range(0, len(avg_history)*100, 100), avg_history, label=variant, linewidth=2)

        ax.set_title(func_name.upper())
        ax.set_yscale('log')
        ax.set_xlabel('FES (Function Evaluations)')
        ax.set_ylabel('Fitness')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig('vysledky_ga.png')
    print("\nGraf uložen jako 'vysledky_ga.png'")
    plt.show()

if __name__ == "__main__":
    run_all()
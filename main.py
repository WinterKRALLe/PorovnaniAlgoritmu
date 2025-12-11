import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
from scipy.interpolate import interp1d

# Import algoritmů z vašich souborů
try:
    from GAreal import GeneticAlgorithm
    from PSO import PSO, variants as pso_variants
    from DE import DifferentialEvolution
except ImportError as e:
    print("CHYBA IMPORTU: Ujistěte se, že soubory GAreal.py, PSO.py a DE.py jsou ve stejné složce.")
    print(f"Detail chyby: {e}")
    exit()

# --- DEFINICE TESTOVACÍCH FUNKCÍ ---
def sphere(x):
    return np.sum(x**2)

def rosenbrock(x):
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

# UNIFIKOVANÉ BOUNDS pro všechny funkce
FUNCTIONS = {
    'Sphere': {'func': sphere, 'bounds': (-100, 100)},
    'Rosenbrock': {'func': rosenbrock, 'bounds': (-30, 30)},
    'Rastrigin': {'func': rastrigin, 'bounds': (-5.12, 5.12)}
}

DIMS = [10, 20]
N_RUNS = 11
MAX_FES_FACTOR = 10000

# --- POMOCNÉ FUNKCE PRO ZPRACOVÁNÍ DAT ---

def normalize_history(history_data, max_fes, num_points=200):
    """
    Interpoluje historii průběhu na fixní počet bodů na ose X (FES).
    history_data: list of tuples (fes, fitness)
    """
    if len(history_data) == 0:
        common_x = np.linspace(0, max_fes, num_points)
        return common_x, np.full_like(common_x, 1e9)
    
    fes_vals = np.array([h[0] for h in history_data])
    fit_vals = np.array([h[1] for h in history_data])
    
    # Odstranění duplicit
    _, unique_indices = np.unique(fes_vals, return_index=True)
    fes_vals = fes_vals[unique_indices]
    fit_vals = fit_vals[unique_indices]
    
    # Vytvoření společné osy X
    common_x = np.linspace(0, max_fes, num_points)
    
    if len(fes_vals) < 2:
        return common_x, np.full_like(common_x, fit_vals[-1] if len(fit_vals) > 0 else 1e9)

    # Lineární interpolace
    f = interp1d(fes_vals, fit_vals, kind='linear', 
                 fill_value=(fit_vals[0], fit_vals[-1]), bounds_error=False)
    interpolated_y = f(common_x)
    
    return common_x, interpolated_y

# --- HLAVNÍ EXPERIMENT ---

def run_comparison():
    all_stats = []
    plot_data = {}

    total_configs = len(DIMS) * len(FUNCTIONS)
    current_config = 0

    print(f"Spouštím experiment: {N_RUNS} běhů pro každou konfiguraci.")
    print(f"Zastavovací podmínka: {MAX_FES_FACTOR} * D evaluací.")
    print("-" * 60)

    for dim in DIMS:
        max_fes = MAX_FES_FACTOR * dim
        plot_data[dim] = {}
        
        for func_name, func_info in FUNCTIONS.items():
            current_config += 1
            print(f"[{current_config}/{total_configs}] Zpracovávám: {func_name} ({dim}D)...")
            
            func = func_info['func']
            bounds = func_info['bounds']
            plot_data[dim][func_name] = {}

            # Seznam algoritmů k otestování
            algorithms_to_run = []

            # 1. GA (Real Normal)
            algorithms_to_run.append({
                'name': 'GA (Real)',
                'type': 'GA',
                'mode': 'real_normal'
            })

            # 2. PSO (Všechny varianty)
            for i, var in enumerate(pso_variants):
                short_name = f"PSO-Var{i+1}"
                if 'star' in var['name']: 
                    short_name += "-Star"
                else: 
                    short_name += "-Ring"
                
                algorithms_to_run.append({
                    'name': short_name,
                    'type': 'PSO',
                    'config': var
                })

            # 3. DE (Všechny varianty)
            for de_method in ['rand_1', 'best_1', 'jDE']:
                algorithms_to_run.append({
                    'name': f"DE-{de_method}",
                    'type': 'DE',
                    'method': de_method
                })

            # Spuštění algoritmů
            for algo_conf in algorithms_to_run:
                results_fitness = []
                avg_curve_acc = None
                
                start_time = time.time()

                for run in range(N_RUNS):
                    history_for_plot = []
                    final_fit = 1e9

                    try:
                        if algo_conf['type'] == 'GA':
                            pop_size = 100
                            ga = GeneticAlgorithm(func, bounds, dim, 
                                                pop_size=pop_size, 
                                                mode=algo_conf['mode'])
                            # NOVÉ: GA nyní vrací (final_fitness, history_for_plot)
                            final_fit, history_for_plot = ga.run(max_evals=max_fes)

                        elif algo_conf['type'] == 'PSO':
                            np_size = 30
                            pso = PSO(func, dim, bounds, np_size, max_fes, algo_conf['config'])
                            _, final_fit, convergence = pso.optimize()
                            history_for_plot = convergence

                        elif algo_conf['type'] == 'DE':
                            pop_size = 50
                            max_iter = max_fes // pop_size
                            
                            de_bounds = [bounds] * dim
                            de = DifferentialEvolution(func, de_bounds, pop_size, max_iter)
                            
                            method_name = algo_conf['method']
                            pop = de.initialize_population()
                            
                            if method_name == 'jDE':
                                _, hist, final_fit = de.jDE(pop)
                            elif method_name == 'rand_1':
                                _, hist, final_fit = de.rand_1(pop, F=0.5, CR=0.9)
                            elif method_name == 'best_1':
                                _, hist, final_fit = de.best_1(pop, F=0.5, CR=0.9)
                            
                            # Konverze historie
                            for idx, h_val in enumerate(hist):
                                fes = (idx + 1) * pop_size
                                history_for_plot.append((fes, h_val))

                    except Exception as e:
                        print(f"  CHYBA při běhu {run+1}: {e}")
                        final_fit = 1e9
                        history_for_plot = [(max_fes, 1e9)]

                    results_fitness.append(final_fit)

                    # Přidání do průměrné křivky
                    x_interp, y_interp = normalize_history(history_for_plot, max_fes)
                    if avg_curve_acc is None:
                        avg_curve_acc = y_interp
                    else:
                        avg_curve_acc += y_interp

                # Zpracování výsledků jednoho algoritmu
                avg_curve_acc /= N_RUNS
                elapsed = time.time() - start_time
                
                # Uložení dat pro grafy
                plot_data[dim][func_name][algo_conf['name']] = (x_interp, avg_curve_acc)

                # Statistiky
                stats = {
                    'Dimension': f"{dim}D",
                    'Function': func_name,
                    'Algorithm': algo_conf['name'],
                    'Mean': np.mean(results_fitness),
                    'Std': np.std(results_fitness),
                    'Median': np.median(results_fitness),
                    'Min': np.min(results_fitness),
                    'Max': np.max(results_fitness),
                    'Time(s)': elapsed
                }
                all_stats.append(stats)
                
                print(f"  {algo_conf['name']:<20} | Mean: {stats['Mean']:.2e} | "
                      f"Min: {stats['Min']:.2e} | Time: {elapsed:.1f}s")

    # --- ULOŽENÍ VÝSLEDKŮ ---
    df = pd.DataFrame(all_stats)
    
    # Rozdělení na 10D a 20D tabulky
    df_10d = df[df['Dimension'] == '10D'].drop(columns=['Dimension'])
    df_20d = df[df['Dimension'] == '20D'].drop(columns=['Dimension'])
    
    print("\n" + "="*80)
    print("VÝSLEDKOVÁ TABULKA - 10D")
    print("="*80)
    print(df_10d.to_string(index=False, float_format="%.2e"))
    
    print("\n" + "="*80)
    print("VÝSLEDKOVÁ TABULKA - 20D")
    print("="*80)
    print(df_20d.to_string(index=False, float_format="%.2e"))

    # Export do CSV
    df.to_csv("kompletni_vysledky_optimalizace.csv", index=False)
    df_10d.to_csv("vysledky_10D.csv", index=False)
    df_20d.to_csv("vysledky_20D.csv", index=False)
    print("\n✓ Statistiky uloženy do CSV souborů")

    # --- VYKRESLOVÁNÍ GRAFŮ ---
    print("\nGeneruji grafy...")
    
    for dim in DIMS:
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'Průměrná konvergence - Dimenze {dim}D', fontsize=16, fontweight='bold')
        
        for i, (func_name, algos_data) in enumerate(plot_data[dim].items()):
            ax = axes[i]
            
            for algo_name, (x, y) in algos_data.items():
                # Ošetření nul pro log plot
                y_plot = np.maximum(y, 1e-20) 
                ax.plot(x, y_plot, label=algo_name, linewidth=1.5, alpha=0.8)
            
            ax.set_title(func_name, fontsize=14, fontweight='bold')
            ax.set_yscale('log')
            ax.set_xlabel('FES (Function Evaluations)', fontsize=12)
            ax.set_ylabel('Fitness (log scale)', fontsize=12)
            ax.grid(True, alpha=0.3, which="both", linestyle='--')
            ax.legend(fontsize=9, loc='best')
        
        plt.tight_layout()
        plt.savefig(f'konvergence_{dim}D.png', dpi=150, bbox_inches='tight')
        print(f"✓ Graf uložen: konvergence_{dim}D.png")
        plt.close()
    
    print("\n" + "="*80)
    print("EXPERIMENT DOKONČEN!")
    print("="*80)
    print(f"Soubory vytvořeny:")
    print(f"  - kompletni_vysledky_optimalizace.csv")
    print(f"  - vysledky_10D.csv")
    print(f"  - vysledky_20D.csv")
    print(f"  - konvergence_10D.png")
    print(f"  - konvergence_20D.png")

if __name__ == "__main__":
    np.random.seed(42)  # Pro reprodukovatelnost
    run_comparison()
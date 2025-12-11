# Analýza výsledků

[GitHub](https://github.com/WinterKRALLe/PorovnaniAlgoritmu)

## SPHERE FUNKCE

### 10D:
- Vítěz: PSO-Var2-Ring (5.96e-197) - extrémně přesná konvergence
- Pořadí: PSO-Var3 > PSO-Var1 > DE-rand_1 > DE-jDE >> GA >> DE-best_1
- Všechny PSO varianty dosahují téměř strojové přesnosti (10^-135 až 10^-197)
- DE-best_1 selhává (fitness 15.0) - pravděpodobně uvázl v předčasné konvergenci
- GA konverguje pomalu ale stabilně (4.39e-05)

<p align="center">
    <img alt="" src="./sphere10.png" width="45%">
</p>

### 20D:
- Vítěz: PSO-Var2-Ring (6.09e-233)
- Pořadí: Stejné jako u 10D
- PSO varianty si udržují excelentní výkon i ve vyšší dimenzi
- DE-best_1 katastrofálně selhává (fitness 1590) - greedy strategie nefunguje
- GA mírně ztrácí přesnost s rostoucí dimenzí (z 4.39e-05 na 1.31e-04)

<p align="center">
    <img alt="" src="./sphere20.png" width="45%">
</p>

### Graf konvergence:
- PSO varianty: strmý pokles, dosažení minima ~20,000 FES
- DE-rand_1 a DE-jDE: plynulý pokles, dosažení minima ~50,000 FES
- GA: nejpomalejší, ale kontinuální pokles
- DE-best_1: rychlá konvergence na špatné řešení

## ROSENBROCK FUNKCE

### 10D:
- Vítěz: DE-jDE (1.24e-12) - adaptivní parametry excelují
- Pořadí: DE-jDE >> DE-rand_1 ≈ PSO-Var2 > PSO-Var1 ≈ PSO-Var3 >> GA >> DE-best_1
- DE-jDE dominuje díky adaptaci F a CR parametrů
- PSO varianty dosahují slušných výsledků (~0.7-1.5)
- GA má vysokou variabilitu (std=522, max=1800)
- DE-best_1 opět selhává (2750)

<p align="center">
    <img alt="" src="./rosenbrock10.png" width="45%">
</p>

### 20D:
- Vítěz: DE-jDE (4.50e-07)
- Pořadí: DE-jDE >> PSO-Var2 > PSO-Var3 > PSO-Var1 > DE-rand_1 > GA >>> DE-best_1
- DE-jDE si udržuje dominanci i ve 20D
- PSO-Var2 (constant w=0.7, star) je nejlepší PSO varianta
- DE-rand_1 výrazně ztrácí (z 0.52 na 7.94)
- DE-best_1 totálně kolabuje (5.86e+05!)

<p align="center">
    <img alt="" src="./rosenbrock20.png" width="45%">
</p>

### Graf konvergence:
- DE-jDE: pokračuje v konvergenci až do konce (růžová křivka klesá)
- PSO varianty: stabilizují se kolem 10^0-10^1 po ~30,000 FES
- GA: plochá křivka, zůstává na 10^2
- DE-best_1: uvíznutí na velmi vysoké hodnotě

## RASTRIGIN FUNKCE

### 10D:
- Vítěz: DE-jDE (0.00 - globální optimum!) - všech 11 běhů!
- Pořadí: DE-jDE >> GA >> DE-rand_1 > PSO-Var1 > PSO-Var3 > PSO-Var2 >> DE-best_1
- DE-jDE našlo přesné globální optimum ve všech běhích (median=0, std=0)!
- GA překvapivě druhé (9.75e-03) - dobrá diverzita populace
- PSO trpí uváznutím v lokálních minimech (2.44-8.68)
- DE-best_1 nejhorší (16.7)

<p align="center">
    <img alt="" src="./rastrigin10.png" width="45%">
</p>

### 20D:
- Vítěz: DE-jDE (0.00) - opět perfektní!
- Pořadí: DE-jDE >>> GA >> DE-rand_1 > PSO-Var1 > PSO-Var3 > PSO-Var2 > DE-best_1
- DE-jDE stále dosahuje globálního optima!
- GA třetí nejlepší (0.0164)
- PSO varianty výrazně ztrácí (10-30) - problém s exploration
- Rastrigin 20D je pro PSO velmi těžká (gradient pushing do lokálních minim)

<p align="center">
    <img alt="" src="./rastrigin20.png" width="45%">
</p>

### Graf konvergence:
- DE-jDE: dramatický pokles na 0 kolem 20,000-30,000 FES
- GA: plynulý pokles na ~10^-2
- Ostatní: stagnace na 10^0 nebo vyšší

## ZÁVĚR

### Nejlepší algoritmy podle typu problému:

| Typ funkce | Nejlepší volba | Alternativa |
|------------|----------------|-------------|
| Sphere | PSO-Var2-Ring | PSO-Var3-Ring |
| Rosenbrock | DE-jDE | PSO-Var2-Ring |
| Rastrigin | DE-jDE | GA (Real) |

### Vliv dimenze:
- PSO: Výborně škáluje na Sphere, ztrácí na Rastrigin
- DE-jDE: Udržuje excelentní výkon ve 20D
- GA: Mírné zhoršení, ale stabilní
- DE-best_1: Zhroucení ve 20D

### Rychlost běhu:
- Nejrychlejší: PSO varianty (14-40s)
- Střední: DE algoritmy (21-57s)
- Nejpomalejší: GA (22-52s)
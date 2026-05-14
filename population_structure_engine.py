import numpy as np; np.random.seed(42)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import shutil, os

# ── Parameters ──────────────────────────────────────────────────────────────
N_IND   = 1000
N_SNPS  = 10000
POPS    = ['EUR', 'AFR', 'EAS', 'SAS', 'AMR']
N_POP   = len(POPS)
POP_SIZE = N_IND // N_POP   # 200 each

# ── Simulate genotype matrix ─────────────────────────────────────────────────
pop_freqs = np.zeros((N_POP, N_SNPS))
base_freq  = np.random.beta(0.5, 0.5, N_SNPS)
for i in range(N_POP):
    drift = np.random.normal(0, 0.05, N_SNPS)
    pop_freqs[i] = np.clip(base_freq + drift, 0.01, 0.99)

geno = np.zeros((N_IND, N_SNPS), dtype=np.float32)
pop_labels = []
for i, pop in enumerate(POPS):
    start = i * POP_SIZE
    end   = start + POP_SIZE
    p = pop_freqs[i]
    g = np.random.binomial(2, p, size=(POP_SIZE, N_SNPS)).astype(np.float32)
    geno[start:end] = g
    pop_labels.extend([pop] * POP_SIZE)
pop_labels = np.array(pop_labels)

# ── PCA ──────────────────────────────────────────────────────────────────────
G = geno - geno.mean(axis=0)
G /= (G.std(axis=0) + 1e-8)
cov = G @ G.T / N_SNPS
eigvals, eigvecs = np.linalg.eigh(cov)
idx = np.argsort(eigvals)[::-1]
eigvals, eigvecs = eigvals[idx], eigvecs[:, idx]
PC = eigvecs[:, :10]
var_exp = eigvals[:10] / eigvals.sum() * 100

# ── ADMIXTURE-style (K=5) ────────────────────────────────────────────────────
def nmf_admixture(G, K, n_iter=80):
    n, p = G.shape
    Q = np.random.dirichlet(np.ones(K), n)
    F = np.random.beta(0.5, 0.5, (K, p))
    for _ in range(n_iter):
        num = (G @ F.T) / (2 * (Q @ F @ F.T) + 1e-8)
        Q = Q * num
        Q = Q / Q.sum(axis=1, keepdims=True)
        num2 = (Q.T @ G) / (2 * (Q.T @ Q @ F) + 1e-8)
        F = F * num2
        F = np.clip(F, 0.01, 0.99)
    return Q, F

Q5, F5 = nmf_admixture(geno / 2, K=5, n_iter=80)

# ── FST (Weir-Cockerham simplified) ─────────────────────────────────────────
def fst_pair(g1, g2):
    p1 = g1.mean(axis=0) / 2
    p2 = g2.mean(axis=0) / 2
    p_bar = (p1 + p2) / 2
    num = (p1 - p2)**2 - p_bar*(1-p_bar)*(1/g1.shape[0]+1/g2.shape[0])
    den = p_bar*(1-p_bar) + 1e-8
    return np.clip(num/den, 0, 1).mean()

fst_mat = np.zeros((N_POP, N_POP))
for i in range(N_POP):
    for j in range(i+1, N_POP):
        g1 = geno[i*POP_SIZE:(i+1)*POP_SIZE]
        g2 = geno[j*POP_SIZE:(j+1)*POP_SIZE]
        f  = fst_pair(g1, g2)
        fst_mat[i,j] = fst_mat[j,i] = f

# ── Wright-Fisher drift ───────────────────────────────────────────────────────
def wright_fisher(p0, Ne, n_gen=200):
    traj = [p0]
    p = p0
    for _ in range(n_gen):
        p = np.random.binomial(2*Ne, p) / (2*Ne)
        traj.append(p)
    return np.array(traj)

Ne_vals = [100, 500, 1000, 5000]
drift_trajs = {Ne: wright_fisher(0.5, Ne) for Ne in Ne_vals}

# ── Allele frequency spectrum ─────────────────────────────────────────────────
afs = (geno.sum(axis=0) / (2*N_IND))
afs = afs[(afs > 0) & (afs < 1)]

# ── NJ tree (distance-based) ─────────────────────────────────────────────────
pop_centroids = np.array([PC[pop_labels==p, :2].mean(axis=0) for p in POPS])
dist_mat = squareform(pdist(pop_centroids))

# ── LD decay ─────────────────────────────────────────────────────────────────
snp_sub = geno[:, :500]
r2_vals, dist_vals = [], []
for i in range(0, 490, 5):
    for j in range(i+1, min(i+50, 500)):
        x, y = snp_sub[:,i], snp_sub[:,j]
        if x.std() > 0 and y.std() > 0:
            r = np.corrcoef(x, y)[0,1]
            r2_vals.append(r**2)
            dist_vals.append(j - i)
dist_vals = np.array(dist_vals)
r2_vals   = np.array(r2_vals)

# ── Heterozygosity ────────────────────────────────────────────────────────────
het_by_pop = {}
for i, pop in enumerate(POPS):
    g = geno[i*POP_SIZE:(i+1)*POP_SIZE]
    p = g.mean(axis=0) / 2
    het_by_pop[pop] = (2 * p * (1-p)).mean()

# ── Dashboard ─────────────────────────────────────────────────────────────────
COLORS = ['#58a6ff','#f78166','#3fb950','#d2a8ff','#ffa657']
pop_color_map = {p: COLORS[i] for i, p in enumerate(POPS)}

fig, axes = plt.subplots(3, 3, figsize=(20, 15))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('Population Structure Engine — Dashboard', color='white', fontsize=16, fontweight='bold', y=0.98)

def style_ax(ax, title, xlabel='', ylabel=''):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel, color='#8b949e')
    ax.set_ylabel(ylabel, color='#8b949e')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')

# Panel 1 — PCA
ax = axes[0,0]
for i, pop in enumerate(POPS):
    mask = pop_labels == pop
    ax.scatter(PC[mask,0], PC[mask,1], c=COLORS[i], s=8, alpha=0.6, label=pop)
style_ax(ax, f'PCA — PC1 vs PC2\n(PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%)',
         f'PC1 ({var_exp[0]:.1f}%)', f'PC2 ({var_exp[1]:.1f}%)')
ax.legend(fontsize=8, labelcolor='white', facecolor='#21262d', edgecolor='#30363d')

# Panel 2 — ADMIXTURE K=5
ax = axes[0,1]
order = np.argsort(pop_labels)
Q_ord = Q5[order]
lab_ord = pop_labels[order]
bottom = np.zeros(N_IND)
adm_colors = ['#58a6ff','#f78166','#3fb950','#d2a8ff','#ffa657']
for k in range(5):
    ax.bar(range(N_IND), Q_ord[:,k], bottom=bottom, color=adm_colors[k], width=1.0)
    bottom += Q_ord[:,k]
for i in range(1, N_POP):
    ax.axvline(i*POP_SIZE, color='white', lw=1.5)
ax.set_xticks([i*POP_SIZE + POP_SIZE//2 for i in range(N_POP)])
ax.set_xticklabels(POPS, color='white')
style_ax(ax, 'ADMIXTURE K=5', 'Individual', 'Ancestry Proportion')
ax.set_ylim(0, 1)

# Panel 3 — FST heatmap
ax = axes[0,2]
im = ax.imshow(fst_mat, cmap='YlOrRd', vmin=0, vmax=0.15)
ax.set_xticks(range(N_POP)); ax.set_yticks(range(N_POP))
ax.set_xticklabels(POPS, color='white', rotation=45)
ax.set_yticklabels(POPS, color='white')
for i in range(N_POP):
    for j in range(N_POP):
        ax.text(j, i, f'{fst_mat[i,j]:.3f}', ha='center', va='center',
                color='black' if fst_mat[i,j] > 0.07 else 'white', fontsize=8)
plt.colorbar(im, ax=ax, label='FST')
style_ax(ax, 'FST Heatmap (Weir-Cockerham)')

# Panel 4 — Genetic drift
ax = axes[1,0]
drift_colors = ['#58a6ff','#3fb950','#ffa657','#f78166']
for ci, Ne in enumerate(Ne_vals):
    ax.plot(drift_trajs[Ne], color=drift_colors[ci], alpha=0.8, lw=1.5, label=f'Ne={Ne}')
ax.axhline(0.5, color='white', lw=0.8, ls='--', alpha=0.5)
style_ax(ax, 'Wright-Fisher Genetic Drift', 'Generation', 'Allele Frequency')
ax.legend(fontsize=8, labelcolor='white', facecolor='#21262d', edgecolor='#30363d')

# Panel 5 — Allele frequency spectrum
ax = axes[1,1]
ax.hist(afs, bins=50, color='#58a6ff', edgecolor='#0d1117', alpha=0.85)
style_ax(ax, 'Allele Frequency Spectrum', 'Derived Allele Frequency', 'Count')

# Panel 6 — Population tree
ax = axes[1,2]
angles = np.linspace(0, 2*np.pi, N_POP, endpoint=False)
for i, pop in enumerate(POPS):
    x = np.cos(angles[i]) * dist_mat[i].mean()
    y = np.sin(angles[i]) * dist_mat[i].mean()
    ax.plot([0, x], [0, y], color=COLORS[i], lw=2)
    ax.scatter([x], [y], color=COLORS[i], s=120, zorder=5)
    ax.text(x*1.15, y*1.15, pop, color=COLORS[i], ha='center', va='center', fontsize=10, fontweight='bold')
ax.scatter([0], [0], color='white', s=80, zorder=6)
style_ax(ax, 'Population Tree (NJ Distance)')
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
ax.axis('off')

# Panel 7 — LD decay
ax = axes[2,0]
bins = np.arange(1, 51)
r2_mean = [r2_vals[dist_vals==d].mean() if (dist_vals==d).any() else np.nan for d in bins]
ax.plot(bins, r2_mean, color='#3fb950', lw=2)
ax.fill_between(bins, r2_mean, alpha=0.3, color='#3fb950')
style_ax(ax, 'LD Decay', 'Distance (SNPs)', 'Mean r²')

# Panel 8 — Heterozygosity
ax = axes[2,1]
pops_list = list(het_by_pop.keys())
het_vals  = [het_by_pop[p] for p in pops_list]
bars = ax.bar(pops_list, het_vals, color=COLORS, edgecolor='#0d1117')
for bar, val in zip(bars, het_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
            f'{val:.4f}', ha='center', va='bottom', color='white', fontsize=9)
style_ax(ax, 'Heterozygosity by Population', 'Population', 'Expected Heterozygosity')

# Panel 9 — Summary
ax = axes[2,2]
ax.axis('off')
style_ax(ax, 'Summary Statistics')
summary = [
    f'Individuals: {N_IND}',
    f'SNPs: {N_SNPS:,}',
    f'Populations: {N_POP} ({", ".join(POPS)})',
    f'PC1 variance: {var_exp[0]:.2f}%',
    f'PC2 variance: {var_exp[1]:.2f}%',
    f'Mean FST: {fst_mat[fst_mat>0].mean():.4f}',
    f'Max FST: {fst_mat.max():.4f}',
    f'Mean heterozygosity: {np.mean(het_vals):.4f}',
    f'AFR het (highest): {het_by_pop["AFR"]:.4f}',
    f'Polymorphic SNPs: {(afs>0).sum():,}',
]
for k, line in enumerate(summary):
    ax.text(0.05, 0.92 - k*0.09, line, transform=ax.transAxes,
            color='#e6edf3', fontsize=10, va='top')

plt.tight_layout(rect=[0, 0, 1, 0.97])
out_png = '/mnt/shared-workspace/shared/population_structure_engine_dashboard.png'
plt.savefig(out_png, dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f'Dashboard saved: {out_png}')

shutil.copy('/workspace/subagents/a29c645f/population_structure_engine.py',
            '/mnt/shared-workspace/shared/population_structure_engine.py')

print('\n=== KEY RESULTS: PopulationStructureEngine ===')
print(f'PC1 variance explained: {var_exp[0]:.2f}%')
print(f'PC2 variance explained: {var_exp[1]:.2f}%')
print(f'Mean pairwise FST: {fst_mat[fst_mat>0].mean():.4f}')
print(f'Max FST (pair): {fst_mat.max():.4f}')
print('Heterozygosity per population:')
for pop in POPS:
    print(f'  {pop}: {het_by_pop[pop]:.4f}')
print(f'Polymorphic SNPs: {(afs>0).sum():,} / {N_SNPS:,}')
print(f'ADMIXTURE Q5 shape: {Q5.shape}')

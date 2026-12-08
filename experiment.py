import argparse, os, sys, time, json
import numpy as np, pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('csv')
ap.add_argument('--out', default='results')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--users', type=int, default=0, help='ограничить число целевых пользователей (для быстрой пробы)')
ap.add_argument('--n_forged', type=int, default=100, help='число подделок на жертву для L1/L3')
ap.add_argument('--l2_attempts', type=int, default=50)
ap.add_argument('--l2_queries', type=int, default=200)
ap.add_argument('--l2_step', type=float, default=0.3, help='шаг подбора в долях населенческого std')
ap.add_argument('--stolen', type=int, default=20)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

df = pd.read_csv(a.csv)
feat = [c for c in df.columns if c.startswith(('H.', 'DD.', 'UD.'))]
subjects = sorted(df['subject'].unique())
data = {s: df[df.subject == s].sort_values(['sessionIndex', 'rep'])[feat].to_numpy(float) for s in subjects}
assert all(len(v) == 400 for v in data.values()), 'ожидается 400 повторов на пользователя'
print(f'{len(subjects)} пользователей, {len(feat)} признаков')

# ------------------------- модели: score выше = более «свой» -------------------------
class SMD:
    name = 'SMD'
    def fit(self, X, neg=None):
        self.mu = X.mean(0); self.mad = np.abs(X - self.mu).mean(0) + 1e-9; return self
    def score(self, X): return -(np.abs(X - self.mu) / self.mad).sum(1)

class OC:
    name = 'OC'
    def fit(self, X, neg=None):
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-9; return self
    def score(self, X):
        z = np.abs(X - self.mu) / self.sd
        # число выбросов (|z|>2.5) с добавкой за суммарное отклонение для разрешения ничьих
        return -((z > 2.5).sum(1) + 1e-3 * z.sum(1))

class OCS:
    name = 'OCSVM'
    def fit(self, X, neg=None):
        self.sc = StandardScaler().fit(X)
        self.m = OneClassSVM(kernel='rbf', gamma='scale', nu=0.05).fit(self.sc.transform(X)); return self
    def score(self, X): return self.m.decision_function(self.sc.transform(X))

class RF:
    name = 'RF'
    def fit(self, X, neg):
        Z = np.vstack([X, neg]); y = np.r_[np.ones(len(X)), np.zeros(len(neg))]
        self.m = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=2, random_state=a.seed).fit(Z, y); return self
    def score(self, X): return self.m.predict_proba(X)[:, 1]

class MLP:
    name = 'MLP'
    def fit(self, X, neg):
        Z = np.vstack([X, neg]); y = np.r_[np.ones(len(X)), np.zeros(len(neg))]
        self.sc = StandardScaler().fit(Z)
        w = np.where(y == 1, len(neg) / len(X), 1.0)
        # sample_weight в MLPClassifier нет: балансируем дублированием положительных
        rep = int(round(len(neg) / len(X)))
        Zb = np.vstack([Z] + [X] * (rep - 1)); yb = np.r_[y, np.ones(len(X) * (rep - 1))]
        self.m = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=a.seed).fit(self.sc.transform(Zb), yb); return self
    def score(self, X): return self.m.predict_proba(self.sc.transform(X))[:, 1]

MODELS = [SMD, OC, OCS, RF, MLP]

def eer(gen, att):
    y = np.r_[np.ones(len(gen)), np.zeros(len(att))]
    s = np.r_[gen, att]
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2

# ------------------------- атаки -------------------------
def gauss_forge(mu, sd, n):
    return np.clip(rng.normal(mu, sd, size=(n, len(mu))), 1e-4, None)

def hill_climb(model, start_mu, step_sd, attempts, queries, step):
    """Черный ящик: атакующий видит только score. Параллельно attempts независимых попыток."""
    x = np.clip(rng.normal(start_mu, 0.5 * step_sd, size=(attempts, len(start_mu))), 1e-4, None)
    best = model.score(x)
    for _ in range(queries):
        cand = np.clip(x + rng.normal(0, step * step_sd, size=x.shape), 1e-4, None)
        sc = model.score(cand)
        better = sc > best
        x[better] = cand[better]; best[better] = sc[better]
    return x

# ------------------------- основной цикл -------------------------
targets = subjects if a.users == 0 else subjects[:a.users]
rows = []
t0 = time.time()
for ti, tgt in enumerate(targets, 1):
    others = [s for s in subjects if s != tgt]
    perm = rng.permutation(others)
    bg, test_imp = list(perm[:20]), list(perm[20:])      # 20 фоновых, 30 самозванцев (не участвуют в обучении)
    Xtr, Xgen = data[tgt][:200], data[tgt][200:]
    neg = np.vstack([data[s][:100] for s in bg])
    pop = np.vstack([data[s] for s in bg])
    pop_mu, pop_sd = pop.mean(0), pop.std(0)
    imp = np.vstack([data[s][:10] for s in test_imp])
    stolen = Xtr[rng.choice(200, a.stolen, replace=False)]
    s_mu, s_sd = stolen.mean(0), stolen.std(0) + 1e-6
    forged = {
        'L0': imp,
        'L1': gauss_forge(pop_mu, pop_sd, a.n_forged),
        'L3': gauss_forge(s_mu, s_sd, a.n_forged),
    }
    for M in MODELS:
        m = M().fit(Xtr, neg)
        g = m.score(Xgen)
        att = dict(forged)
        att['L2'] = hill_climb(m, pop_mu, pop_sd, a.l2_attempts, a.l2_queries, a.l2_step)
        for lvl, X in att.items():
            rows.append(dict(subject=tgt, model=M.name, level=lvl, eer=eer(g, m.score(X))))
    print(f'[{ti}/{len(targets)}] {tgt} готов, {time.time()-t0:.0f} c', flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, 'per_user.csv'), index=False)

# ------------------------- сводка -------------------------
order_m = [M.name for M in MODELS]
tab = res.groupby(['model', 'level']).eer.agg(['mean', 'std']).reset_index()
piv = res.pivot_table(index='model', columns='level', values='eer', aggfunc='mean').loc[order_m]
piv = piv[['L0', 'L1', 'L2', 'L3']]
K = piv.div(piv['L0'], axis=0).drop(columns='L0').add_prefix('K_')
out = pd.concat([piv.round(1), K.round(1)], axis=1)
out.to_csv(os.path.join(a.out, 'summary.csv'))
# 95% доверительный интервал среднего EER (по пользователям)
ci = res.groupby(['model', 'level']).eer.agg(lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x))).unstack().loc[order_m].round(1)
ci.to_csv(os.path.join(a.out, 'ci95.csv'))
print('\nСредний EER, % (по пользователям) и коэффициент роста K = EER_Lk / EER_L0')
print(out.to_string())
print('\nПолуширина 95% ДИ среднего EER, п.п.')
print(ci.to_string())
json.dump(vars(a), open(os.path.join(a.out, 'params.json'), 'w'), ensure_ascii=False, indent=1)
print('\nФайлы сохранены в', a.out, '(summary.csv, ci95.csv, per_user.csv, params.json)')

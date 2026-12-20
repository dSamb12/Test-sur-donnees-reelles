"""Confirmation sur un journal réel : BPI Challenge 2020, Domestic Declarations (CC BY-NC 4.0).
Script séparé : ne modifie ni pipeline.py ni les résultats du cas simulé."""
import os, json, time, sqlite3, hashlib, warnings
import numpy as np, pandas as pd
from cryptography.fernet import Fernet, InvalidToken
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from load import load
warnings.filterwarnings('ignore')
SEED = 2024; SEUIL_LENT = 14.0
OUT = 'reel_sortie'; ENT = f'{OUT}/entrepot'; COF = f'{OUT}/coffre'
for d in (ENT, COF): os.makedirs(d, exist_ok=True)
R = {}
# ---- 1. journal d'événements -> une ligne par dossier
c, e = load()
c['montant'] = c['Amount'].astype(float)
e['t'] = pd.to_datetime(e['time:timestamp'], utc=True)
nm = e['concept:name']
e['rej'] = nm.str.contains('REJECTED'); e['pre'] = nm.str.contains('PRE_APPROVER'); e['bo'] = nm.str.contains('BUDGET OWNER')
e['paye'] = nm.eq('Payment Handled'); e['soumis'] = nm.str.startswith('Declaration SUBMITTED')
g = e.groupby('case')
df = pd.DataFrame({'debut': g['t'].min(), 'fin_paiement': e[e.paye].groupby('case')['t'].max(),
                   'nb_boucles': g['rej'].sum(), 'nb_evenements': g.size(),
                   'via_pre_approbateur': g['pre'].max().astype(int), 'via_responsable_budget': g['bo'].max().astype(int)})
df = df.join(c.set_index('concept:name')[['DeclarationNumber', 'montant']])
R['n_dossiers_journal'] = int(len(df)); R['n_evenements'] = int(len(e))
df = df.dropna(subset=['fin_paiement']).copy()
R['n_dossiers_payes'] = int(len(df))
df['duree_jours'] = (df.fin_paiement - df.debut).dt.total_seconds() / 86400
df['jour_semaine'] = df.debut.dt.dayofweek
df['lent'] = (df.duree_jours > SEUIL_LENT).astype(int)
df['tranche_montant'] = pd.qcut(df.montant, 4, labels=False, duplicates='drop')
df['id_dossier'] = df.index
df = df.reset_index(drop=True)
R['taux_lent'] = float(df.lent.mean()); R['n_lents'] = int(df.lent.sum())
R['duree'] = {k: float(v) for k, v in df.duree_jours.describe(percentiles=[.5, .9, .99]).items()}
# ---- 2. protection : pseudonymes (table hors entrepôt) + jetons Fernet (montants)
cle = Fernet.generate_key(); f = Fernet(cle)
open(f'{COF}/cle_fernet.key', 'wb').write(cle)
def pseudo(vals, pre):
    u = sorted(set(vals)); m = {v: f'{pre}-{i+1:05d}' for i, v in enumerate(u)}; return m
mp_dos = pseudo(df.id_dossier, 'DOS'); mp_num = pseudo(df.DeclarationNumber, 'NUM')
pd.Series(mp_dos).to_csv(f'{COF}/table_pseudonymes_dossiers.csv')
pd.Series(mp_num).to_csv(f'{COF}/table_pseudonymes_numeros.csv')
t0 = time.perf_counter(); tok = [f.encrypt(repr(float(v)).encode()).decode() for v in df.montant]
R['chiffrement_s'] = time.perf_counter() - t0; R['n_montants'] = len(tok)
def build(path, secured):
    if os.path.exists(path): os.remove(path)
    con = sqlite3.connect(path)
    con.execute('CREATE TABLE FaitDeclaration(id_dossier TEXT, numero TEXT, montant TEXT, tranche_montant INT, duree_jours REAL, nb_boucles INT, jour_semaine INT, via_pre_approbateur INT, via_responsable_budget INT, nb_evenements INT, lent INT)')
    rows = [((mp_dos[r.id_dossier] if secured else r.id_dossier), (mp_num[r.DeclarationNumber] if secured else r.DeclarationNumber),
             (tok[i] if secured else repr(float(r.montant))), int(r.tranche_montant), float(r.duree_jours), int(r.nb_boucles), int(r.jour_semaine),
             int(r.via_pre_approbateur), int(r.via_responsable_budget), int(r.nb_evenements), int(r.lent)) for i, r in enumerate(df.itertuples())]
    con.executemany('INSERT INTO FaitDeclaration VALUES (?,?,?,?,?,?,?,?,?,?,?)', rows); con.commit(); con.close()
build(f'{ENT}/entrepot_temoin_clair.db', False); build(f'{ENT}/entrepot_securise.db', True)
ko = lambda p: os.path.getsize(p) / 1024
R['stockage_ko'] = {'temoin': ko(f'{ENT}/entrepot_temoin_clair.db'), 'securise': ko(f'{ENT}/entrepot_securise.db')}
R['stockage_ko']['surcout_pct'] = 100 * (R['stockage_ko']['securise'] / R['stockage_ko']['temoin'] - 1)
# ---- 3. recherche de fuites en clair (identifiants et montants exacts) dans les fichiers
def scan(path):
    b = open(path, 'rb').read()
    ids = sum(1 for v in df.id_dossier if v.encode() in b)
    num = sum(1 for v in set(df.DeclarationNumber) if v.encode() in b)
    mont = sum(1 for v in df.montant if repr(float(v)).encode() in b)
    return {'identifiants': ids, 'numeros': num, 'montants': mont}
R['fuites'] = {'temoin': scan(f'{ENT}/entrepot_temoin_clair.db'), 'securise': scan(f'{ENT}/entrepot_securise.db')}
# clé erronée refusée
try: Fernet(Fernet.generate_key()).decrypt(tok[0].encode()); R['cle_erronee_refusee'] = False
except InvalidToken: R['cle_erronee_refusee'] = True
# ---- 4. k-anonymat sur les quasi-identifiants exposés
def kstat(d, cols):
    s = d.groupby(cols)['id_dossier'].transform('size'); sz = d.groupby(cols).size()
    return {'k_min': int(sz.min()), 'classes': int(len(sz)), 'pct_k_ge_5': float(100 * (s >= 5).mean())}
df['jour_g'] = df.jour_semaine.map(lambda j: 0 if j in (0, 1) else 1 if j in (2, 3) else 2 if j == 4 else 3)
df['boucles_c'] = df.nb_boucles.clip(upper=3)
QI0 = ['tranche_montant', 'jour_semaine', 'nb_boucles', 'via_pre_approbateur', 'via_responsable_budget']
R['k_anonymat'] = {'G0_initial': kstat(df, QI0), 'G1_boucles_plafonnees_a_3': kstat(df, ['tranche_montant', 'jour_semaine', 'boucles_c', 'via_pre_approbateur', 'via_responsable_budget']),
                   'G2_G1_et_jours_regroupes': kstat(df, ['tranche_montant', 'jour_g', 'boucles_c', 'via_pre_approbateur', 'via_responsable_budget'])}
# ---- 5. arbre de décision sur attributs lisibles dans l'entrepôt sécurisé
con = sqlite3.connect(f'{ENT}/entrepot_securise.db')
ds = pd.read_sql('SELECT * FROM FaitDeclaration', con); con.close()
FE = ['tranche_montant', 'jour_semaine', 'nb_boucles', 'via_pre_approbateur', 'via_responsable_budget']
X, y = ds[FE].values, ds.lent.values
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
mk = lambda cw=None: DecisionTreeClassifier(criterion='entropy', max_depth=4, min_samples_leaf=60, random_state=SEED, class_weight=cw)
clf = mk().fit(Xtr, ytr); p = clf.predict(Xva)
R['arbre'] = {'accuracy': accuracy_score(yva, p), 'precision': precision_score(yva, p), 'recall': recall_score(yva, p), 'confusion': confusion_matrix(yva, p).tolist(),
              'importances': dict(zip(FE, map(float, clf.feature_importances_))), 'taux_lent_valid': float(yva.mean())}
clair = df[FE].values  # mêmes attributs dans l'entrepôt témoin : l'analyse sur données protégées est identique
Xtr2, Xva2, ytr2, yva2 = train_test_split(clair, df.lent.values, test_size=0.4, stratify=df.lent.values, random_state=SEED)
R['arbre']['identique_au_temoin'] = bool((mk().fit(Xtr2, ytr2).predict(Xva2) == p).all())
cv = StratifiedKFold(5, shuffle=True, random_state=SEED); sc = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall'}
for nom, cw in (('standard', None), ('classes_ponderees', 'balanced')):
    r = cross_validate(mk(cw), X, y, cv=cv, scoring=sc)
    R[f'cv_{nom}'] = {k: [float(r[f'test_{k}'].mean()), float(r[f'test_{k}'].std(ddof=1))] for k in sc}
# facteurs de lenteur
R['taux_lent_par_boucles'] = {int(k): [float(v), int(n)] for (k, v), n in zip(df.groupby(df.nb_boucles.clip(upper=4)).lent.mean().items(), df.groupby(df.nb_boucles.clip(upper=4)).size())}
R['taux_lent_par_jour'] = {int(k): float(v) for k, v in df.groupby('jour_semaine').lent.mean().items()}
R['taux_lent_par_tranche'] = {int(k): float(v) for k, v in df.groupby('tranche_montant').lent.mean().items()}
json.dump(R, open(f'{OUT}/reel_resultats.json', 'w'), indent=1, default=float, ensure_ascii=False)
print(json.dumps(R, indent=1, default=float, ensure_ascii=False))

# ---- 6. généralisation + suppression des classes résiduelles < 5, et utilité de l'arbre
def util(d):
    Xd, yd = d[FE].values, d.lent.values
    a, b, ya, yb = train_test_split(Xd, yd, test_size=0.4, stratify=yd, random_state=SEED)
    pp = mk().fit(a, ya).predict(b)
    return {'n': int(len(d)), 'precision': float(precision_score(yb, pp)), 'recall': float(recall_score(yb, pp)), 'accuracy': float(accuracy_score(yb, pp))}
QI2 = ['tranche_montant', 'jour_g', 'boucles_c', 'via_pre_approbateur', 'via_responsable_budget']
szs = df.groupby(QI2)['id_dossier'].transform('size')
keep = df[szs >= 5]
R['k_anonymat']['G3_G2_et_suppression_classes_lt5'] = {**kstat(keep, QI2), 'enregistrements_supprimes': int((szs < 5).sum()), 'pct_supprimes': float(100 * (szs < 5).mean())}
R['utilite_arbre'] = {'G0_initial': util(df), 'G3_apres_suppression': util(keep)}
json.dump(R, open(f'{OUT}/reel_resultats.json', 'w'), indent=1, default=float, ensure_ascii=False)
print(json.dumps({k: R[k] for k in ('k_anonymat', 'utilite_arbre')}, indent=1))

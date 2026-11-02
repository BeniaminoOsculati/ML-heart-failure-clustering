"""
CT5228 Assignment 2 - Clustering cardiac health records (K-Means vs Agglomerative/Ward)
Author: Beniamino Osculati (26104723)

Setup (once):  python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
               (requirements: numpy, pandas, scipy, scikit-learn, matplotlib)
Run:  python heart_clustering.py        (expects Heart_failure_data.csv in the same folder)
Outputs: results.json, figures/selection.pdf, figures/clusters.pdf, figures/profiles.pdf
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, rand_score

SEED, K = 42, 3
CONT = ["age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
        "serum_creatinine", "serum_sodium"]                      # continuous clinical measurements
BIN = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]  # binary indicators
SKEWED = ["creatinine_phosphokinase", "serum_creatinine", "platelets"]   # strongly right-skewed
NICE = {"age": "Age (years)", "creatinine_phosphokinase": "CPK (mcg/L)",
        "ejection_fraction": "Ejection fraction (%)", "platelets": "Platelets (k/mL)",
        "serum_creatinine": "Serum creatinine (mg/dL)", "serum_sodium": "Serum sodium (mEq/L)",
        "anaemia": "Anaemia (%)", "diabetes": "Diabetes (%)", "high_blood_pressure": "High blood pressure (%)",
        "sex": "Male (%)", "smoking": "Smoker (%)"}
R = {}  # everything reported in the paper is collected here

# ---------------------------------------------------------------- 1. Understanding the data
d = pd.read_csv("Heart_failure_data.csv")
R["shape"] = list(d.shape)
R["missing_per_col"] = d.isna().sum().to_dict()
R["rows_with_missing"] = int(d.isna().any(axis=1).sum())
R["skew"] = d[CONT].skew().round(2).to_dict()
R["binary_prevalence"] = {c: round(float(d[c].mean()) * 100, 1) for c in BIN}
R["describe"] = d[CONT].describe().round(2).to_dict()
# most frequent value of each continuous feature: large counts suggest values imputed in the original source
R["most_repeated"] = {c: [float(d[c].mode()[0]), int((d[c] == d[c].mode()[0]).sum())] for c in CONT}
# 'patient_id' is an identifier and 'time' is the follow-up period (not a clinical measurement): both excluded

# ---------------------------------------------------------------- 2. Pre-processing
def preprocess(df):
    """Median imputation (robust to skew) -> log transform of skewed lab values -> z-score scaling."""
    X = df[CONT].copy()
    medians = X.median()
    X = X.fillna(medians)
    for c in SKEWED:
        X[c] = np.log(X[c])
    return StandardScaler().fit_transform(X)

Z = preprocess(d)
d_imp = d.copy()
for c in CONT:
    d_imp[c] = d_imp[c].fillna(d[c].median())
for c in BIN:                                   # binary features: mode imputation (used only for profiling)
    d_imp[c] = d_imp[c].fillna(d[c].mode()[0])

# ---------------------------------------------------------------- 3. Choosing K (elbow, silhouette, DB)
ks = list(range(2, 11))
sel = {"k": ks, "km_inertia": [], "km_sil": [], "hc_sil": [], "km_db": [], "hc_db": []}
inertia_k1 = float(((Z - Z.mean(0)) ** 2).sum())
for k in ks:
    km = KMeans(k, n_init=50, random_state=SEED).fit(Z)
    hc = AgglomerativeClustering(k, linkage="ward").fit(Z)
    sel["km_inertia"].append(float(km.inertia_))
    sel["km_sil"].append(float(silhouette_score(Z, km.labels_)))
    sel["hc_sil"].append(float(silhouette_score(Z, hc.labels_)))
    sel["km_db"].append(float(davies_bouldin_score(Z, km.labels_)))
    sel["hc_db"].append(float(davies_bouldin_score(Z, hc.labels_)))
R["selection"] = sel

# ---------------------------------------------------------------- 4. Final models with K = 3
km = KMeans(K, n_init=50, random_state=SEED).fit(Z)
hc = AgglomerativeClustering(K, linkage="ward").fit(Z)

# name clusters by clinical risk: order K-Means clusters by median serum creatinine (high -> low)
order = d_imp.groupby(km.labels_)["serum_creatinine"].median().sort_values(ascending=False).index.tolist()
km_lab = np.array([order.index(l) for l in km.labels_])
# align hierarchical clusters to K-Means clusters (Hungarian matching on the contingency table)
ct = pd.crosstab(km_lab, hc.labels_).values
r, c = linear_sum_assignment(-ct)
mapping = {int(cc): int(rr) for rr, cc in zip(r, c)}
hc_lab = np.array([mapping[l] for l in hc.labels_])
NAMES = ["A", "B", "C"]

def dunn(Z, lab):
    """Dunn index (Week 6 slides): min distance between points of different clusters / max distance within a cluster."""
    ks_ = np.unique(lab)
    inter = min(cdist(Z[lab == a], Z[lab == b]).min() for i, a in enumerate(ks_) for b in ks_[i + 1:])
    intra = max(pdist(Z[lab == k]).max() for k in ks_ if (lab == k).sum() > 1)
    return float(inter / intra)

def sse(Z, lab):
    return float(sum(((Z[lab == k] - Z[lab == k].mean(0)) ** 2).sum() for k in np.unique(lab)))

def metrics(lab):
    return {"silhouette": float(silhouette_score(Z, lab)), "davies_bouldin": float(davies_bouldin_score(Z, lab)),
            "dunn": dunn(Z, lab), "wcss": sse(Z, lab),
            "sizes": np.bincount(lab).tolist()}

R["km"], R["hc"] = metrics(km_lab), metrics(hc_lab)
# per-patient silhouette: cluster quality cluster by cluster, and share of patients closer to another cluster (s < 0)
sil_km, sil_hc = silhouette_samples(Z, km_lab), silhouette_samples(Z, hc_lab)
for key, s, lab in [("km", sil_km, km_lab), ("hc", sil_hc, hc_lab)]:
    R[key]["sil_per_cluster"] = {NAMES[k]: round(float(s[lab == k].mean()), 3) for k in range(K)}
    R[key]["neg_sil_pct"] = {NAMES[k]: round(float((s[lab == k] < 0).mean() * 100), 1) for k in range(K)}
R["rand_km_hc"] = float(rand_score(km_lab, hc_lab))
R["agreement_pct"] = float((km_lab == hc_lab).mean() * 100)
R["contingency"] = pd.crosstab(km_lab, hc_lab).values.tolist()

# ---------------------------------------------------------------- 5. Robustness checks
single = [KMeans(K, n_init=1, random_state=s).fit(Z).labels_ for s in range(20)]
R["km_single_init_rand"] = float(np.mean([rand_score(single[0], l) for l in single[1:]]))
multi = [KMeans(K, n_init=50, random_state=s).fit(Z).labels_ for s in range(10)]
R["km_multi_init_rand"] = float(np.mean([rand_score(multi[0], l) for l in multi[1:]]))
# no log transform
Zraw = StandardScaler().fit_transform(d[CONT].fillna(d[CONT].median()))
raw = KMeans(K, n_init=50, random_state=SEED).fit(Zraw)
R["nolog_sizes"] = sorted(np.bincount(raw.labels_).tolist())
# KNN imputation instead of median
Lr = d[CONT].copy()
for c_ in SKEWED:
    Lr[c_] = np.log(Lr[c_])
Zk = KNNImputer(n_neighbors=5).fit_transform(StandardScaler().fit_transform(Lr))
knn_lab = KMeans(K, n_init=50, random_state=SEED).fit(Zk).labels_
R["knn_impute_rand"] = float(rand_score(km_lab, knn_lab))
# how many high-risk (cluster A) patients stay together under k-NN imputation
R["knn_clusterA_kept"] = [int(pd.Series(knn_lab[km_lab == 0]).value_counts().iloc[0]), int((km_lab == 0).sum())]
# all 11 features (binaries included as 0/1 after scaling)
Xall = d_imp[CONT + BIN].copy()
for c_ in SKEWED:
    Xall[c_] = np.log(Xall[c_])
Zall = StandardScaler().fit_transform(Xall)
kall = KMeans(K, n_init=50, random_state=SEED).fit(Zall)
R["all11_profile"] = d_imp[BIN].groupby(kall.labels_).mean().round(2).to_dict()
R["all11_sil"] = float(silhouette_score(Zall, kall.labels_))
# other linkages
R["linkage_sizes"] = {l: sorted(np.bincount(AgglomerativeClustering(K, linkage=l).fit(Z).labels_).tolist())
                      for l in ["average", "complete"]}

# ---------------------------------------------------------------- 6. Cluster profiles (clinician view)
def profile(lab):
    p = {}
    for k in range(K):
        g = d_imp[lab == k]
        row = {c: float(g[c].median()) for c in CONT}
        row["platelets"] /= 1000
        row.update({c: float(g[c].mean() * 100) for c in BIN})
        row["n"] = int(len(g))
        p[NAMES[k]] = row
    return p

R["profile_km"], R["profile_hc"] = profile(km_lab), profile(hc_lab)
pca = PCA(2, random_state=SEED).fit(Z)
P = pca.transform(Z)
R["pca_var"] = pca.explained_variance_ratio_.round(3).tolist()
R["pca_loadings"] = {c: pca.components_[:, i].round(2).tolist() for i, c in enumerate(CONT)}
json.dump(R, open("results.json", "w"), indent=1)

# ---------------------------------------------------------------- 7. Figures
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 8.5})
COL = ["#c0392b", "#2e86c1", "#27ae60"]

# (a) K selection + dendrogram
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.25))
ax[0].plot([1] + ks, [inertia_k1] + sel["km_inertia"], "o-", ms=3, color="#34495e")
ax[0].axvline(K, ls=":", c="grey"); ax[0].set_xlabel("K"); ax[0].set_ylabel("WCSS (inertia)"); ax[0].set_title("Elbow (K-Means)")
ax[1].plot(ks, sel["km_sil"], "o-", ms=3, label="K-Means", color="#34495e")
ax[1].plot(ks, sel["hc_sil"], "s--", ms=3, label="Ward", color="#e67e22")
ax[1].axvline(K, ls=":", c="grey"); ax[1].set_xlabel("K"); ax[1].set_ylabel("Silhouette"); ax[1].set_title("Silhouette vs K"); ax[1].legend(fontsize=7, frameon=False)
ax[0].set_xticks([1] + ks[::2]); ax[1].set_xticks(ks[::2])   # integer K ticks
Lw = linkage(Z, "ward")
dendrogram(Lw, ax=ax[2], truncate_mode="lastp", p=20, no_labels=True, color_threshold=None,
           above_threshold_color="#34495e")
h = np.sort(Lw[:, 2])
ax[2].axhline((h[-K] + h[-K + 1]) / 2, ls=":", c="grey")   # cut midway between the merges giving K and K-1 clusters
ax[2].set_title("Ward dendrogram (top 20)"); ax[2].set_ylabel("Merge distance")
fig.tight_layout(); fig.savefig("figures/selection.pdf"); plt.close()

# (b) clusters in PCA space
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharex=True, sharey=True)
for a, lab, t in [(ax[0], km_lab, "K-Means (K=3)"), (ax[1], hc_lab, "Agglomerative, Ward (K=3)")]:
    for k in range(K):
        a.scatter(P[lab == k, 0], P[lab == k, 1], s=10, alpha=.75, color=COL[k], label=f"Cluster {NAMES[k]} (n={np.sum(lab == k)})")
    a.set_title(t); a.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% var.)")
    a.legend(fontsize=6.5, frameon=False, loc="upper right")
ax[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% var.)")
fig.tight_layout(); fig.savefig("figures/clusters.pdf"); plt.close()

# (c) per-patient silhouette plots (sorted within each cluster)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3), sharex=True)
for a, s, lab, t in [(ax[0], sil_km, km_lab, "K-Means"), (ax[1], sil_hc, hc_lab, "Agglomerative, Ward")]:
    y0, mid = 0, []
    for k in range(K):
        sk = np.sort(s[lab == k])
        a.fill_betweenx(np.arange(y0, y0 + len(sk)), 0, sk, color=COL[k], alpha=.8, lw=0)
        mid.append(y0 + len(sk) / 2)
        y0 += len(sk) + 8
    a.axvline(s.mean(), ls="--", c="k", lw=.8, label=f"mean = {s.mean():.2f}")
    a.axvline(0, c="grey", lw=.5)
    a.set_yticks(mid); a.set_yticklabels([f"Cluster {n}" for n in NAMES], fontsize=7.5)
    a.set_title(t); a.set_xlabel("Silhouette value (per patient)"); a.legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("figures/silhouette.pdf"); plt.close()

# (d) standardised cluster centroids (K-Means) for clinicians
cent = pd.DataFrame(Z, columns=CONT).groupby(km_lab).mean()
fig, ax = plt.subplots(figsize=(7.2, 1.9))
x = np.arange(len(CONT)); w = .27
for k in range(K):
    ax.bar(x + (k - 1) * w, cent.loc[k], w, color=COL[k], label=f"Cluster {NAMES[k]}")
ax.axhline(0, c="k", lw=.6); ax.set_xticks(x); ax.set_xticklabels([NICE[c].split(" (")[0] for c in CONT], fontsize=7.5)
ax.set_ylabel("Mean z-score"); ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
ax.set_title("K-Means cluster centres relative to the cohort average (0 = average patient)", fontsize=8.5)
fig.tight_layout(); fig.savefig("figures/profiles.pdf"); plt.close()

print(json.dumps({k: R[k] for k in ["km", "hc", "rand_km_hc", "agreement_pct", "km_single_init_rand",
                                     "km_multi_init_rand", "nolog_sizes", "knn_impute_rand", "knn_clusterA_kept",
                                     "most_repeated", "all11_sil",
                                     "linkage_sizes", "pca_var"]}, indent=1))
print(pd.DataFrame(R["profile_km"]).round(1)); print(pd.DataFrame(R["profile_hc"]).round(1))
print(R["all11_profile"]); print(R["contingency"])
print({k: [round(v, 3) for v in sel[k]] for k in ["km_sil", "hc_sil", "km_db", "hc_db"]})

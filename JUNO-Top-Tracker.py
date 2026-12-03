import time
import h5py
import numpy as np
from numba import njit
from tqdm import tqdm

start = time.time()

# Detector spatial resolution parameters (in millimeters)
sigma_x = 7.6238465
sigma_y = 7.6238465
sigma_z = 6.119913

EVENTS_EXCLUS = []

step = 1
n_sigma = 3.0
lambda_min = 0.995
dz_min = 100  # Minimum inter-plane z separation (mm)
cos_alpha_min = np.cos(np.deg2rad(4))  # Minimum cosine threshold for nearly parallel tracks

# Discretized angular grids for Hough projections
THETA_DEG = np.arange(0, 180, step)
THETA_RAD = np.deg2rad(THETA_DEG)

PHI_DEG = np.arange(0, 180, step)
PHI_RAD = np.deg2rad(PHI_DEG)

COS_THETA = np.cos(THETA_RAD)
SIN_THETA = np.sin(THETA_RAD)

COS_PHI = np.cos(PHI_RAD)
SIN_PHI = np.sin(PHI_RAD)

# Angle-dependent uncertainty bounds derived from propagated spatial resolutions
INCERT_THETA = n_sigma * np.sqrt(2 * (sigma_x**2 * COS_THETA**2 + sigma_z**2 * SIN_THETA**2)) * 2
INCERT_PHI = n_sigma * np.sqrt(2 * (sigma_y**2 * COS_PHI**2 + sigma_z**2 * SIN_PHI**2)) * 2


@njit(cache=True)
def _calcul_coeur_hough_numba(hough_mat, incert_par_angle):
    """Compute sorted index orders and contiguous hit clusters across all angles."""
    N, T = hough_mat.shape
    if N == 0:
        return np.empty((0, 3), dtype=np.int64), np.empty((0, 0), dtype=np.int64)

    # Precompute column-wise sorting indices natively in Numba
    ordre_mat = np.empty((N, T), dtype=np.int64)
    for j in range(T):
        ordre_mat[:, j] = np.argsort(hough_mat[:, j])

    res_list = []
    for j in range(T):
        eps = incert_par_angle[j]
        col = hough_mat[:, j]
        ordre = ordre_mat[:, j]

        debut_groupe = 0
        for i in range(1, N):
            if col[ordre[i]] - col[ordre[debut_groupe]] >= eps:
                if (i - debut_groupe) >= 3:
                    res_list.append((j, debut_groupe, i))
                debut_groupe = i

        if (N - debut_groupe) >= 3:
            res_list.append((j, debut_groupe, N))

    if len(res_list) == 0:
        return np.empty((0, 3), dtype=np.int64), ordre_mat

    return np.array(res_list, dtype=np.int64), ordre_mat


def extraire_candidats_hough_numba(hough_mat, incert_par_angle):
    """Build candidate hit index sets from compiled Hough cluster intervals."""
    groupes_bruts, ordre_mat = _calcul_coeur_hough_numba(hough_mat, incert_par_angle)

    candidats = []
    if groupes_bruts.shape[0] == 0:
        return candidats

    for k in range(groupes_bruts.shape[0]):
        j = int(groupes_bruts[k, 0])
        debut = int(groupes_bruts[k, 1])
        fin = int(groupes_bruts[k, 2])

        indices_reels = ordre_mat[debut:fin, j]

        candidats.append({
            "angle_idx": j,
            "indices": set(indices_reels),
        })

    return candidats


def Hough(data_matrice):
    """Reconstruct candidate 3D tracks via paired Hough projections and SVD linearity filtering."""
    N = data_matrice.shape[0]
    if N < 3:
        return []

    x = data_matrice[:, 0]
    y = data_matrice[:, 1]
    z = data_matrice[:, 2]

    # Hough projection matrices of shape (N, T)
    hough_theta = x[:, None] * COS_THETA + z[:, None] * SIN_THETA
    hough_phi = y[:, None] * COS_PHI + z[:, None] * SIN_PHI

    cands_theta = extraire_candidats_hough_numba(hough_theta, INCERT_THETA)
    cands_phi = extraire_candidats_hough_numba(hough_phi, INCERT_PHI)

    lignes_candidates = []

    for lt in cands_theta:
        for lp in cands_phi:
            indices_communs = lt["indices"].intersection(lp["indices"])
            if len(indices_communs) < 3:
                continue

            pts = data_matrice[list(indices_communs)]

            z_sorted = np.sort(pts[:, 2])
            if np.any(np.diff(z_sorted) < dz_min):
                continue

            # Compute principal-component linearity ratio from singular values
            def svd_lambda(p):
                X = p - p.mean(axis=0)
                s = np.linalg.svd(X, full_matrices=False, compute_uv=False)
                d = (s**2).sum()
                return s[0]**2 / d if d > 0 else 0.0

            lam = svd_lambda(pts)

            # Perform leave-one-out refinement if a cluster exceeding 3 points is non-collinear
            if len(indices_communs) > 3 and lam <= lambda_min:
                liste_idx = list(indices_communs)
                meilleur_lam = -1
                meilleur_idx = None
                for exclu in range(len(liste_idx)):
                    sous_idx = liste_idx[:exclu] + liste_idx[exclu + 1:]
                    lam_s = svd_lambda(data_matrice[sous_idx])
                    if lam_s > meilleur_lam:
                        meilleur_lam = lam_s
                        meilleur_idx = set(sous_idx)
                indices_communs = meilleur_idx
                pts = data_matrice[list(indices_communs)]
                lam = meilleur_lam

            if lam > lambda_min:
                X_c_final = pts - pts.mean(axis=0)
                _, _, vh = np.linalg.svd(X_c_final, full_matrices=False)
                d_vecteur = vh[0]

                lignes_candidates.append({
                    "theta": THETA_DEG[lt["angle_idx"]],
                    "phi": PHI_DEG[lp["angle_idx"]],
                    "points": pts,
                    "indices_set": indices_communs,
                    "lambda": lam,
                    "direction": d_vecteur,
                })

    # Rank candidates by descending linearity metric to deduplicate overlapping tracks
    lignes_candidates.sort(key=lambda c: -c["lambda"])

    vrai_lines_evenement = []
    for cand in lignes_candidates:
        double = False
        for val in vrai_lines_evenement:
            if cand["indices_set"] == val["indices_set"]:
                double = True
                break
            # Reject candidates sharing more than half of the smaller hit set
            n_commun = len(cand["indices_set"].intersection(val["indices_set"]))
            n_min = min(len(cand["indices_set"]), len(val["indices_set"]))
            if n_commun / n_min > 0.5:
                double = True
                break
        if not double:
            vrai_lines_evenement.append(cand)
    return vrai_lines_evenement


toutes_les_lignes_trouvees = {}

with h5py.File("data.h5", "r") as f:
    max_evts = f["offsets"].shape[0]
    max_evts = min(
        max_evts,
        f["evt_id"].shape[0],
        f["n_hits"].shape[0],
        f["fSec"].shape[0],
    )

    offsets = f["offsets"][:max_evts]
    n_hits = f["n_hits"][:max_evts]
    evt_id = f["evt_id"][:max_evts]
    time_sec = f["fSec"][:max_evts]
    time_nsec = f["fNanoSec"][:max_evts]

    acquisition_time_exp = (
        time_sec[-1] - time_sec[0] + (time_nsec[-1] - time_nsec[0]) * 1e-9
    )

    x_ds = f["x"]
    y_ds = f["y"]
    z_ds = f["z"]

    for i in tqdm(range(max_evts), desc="Traitement des événements"):
        id_evenement = int(evt_id[i])
        nombre_de_hits = int(n_hits[i])
        idx_start = int(offsets[i])
        idx_stop = idx_start + nombre_de_hits

        # Exclude high-multiplicity events above the hit-count threshold
        if nombre_de_hits > 100:
            EVENTS_EXCLUS.append(id_evenement)
            continue

        matrice_evt = np.column_stack([
            x_ds[idx_start:idx_stop],
            y_ds[idx_start:idx_stop],
            z_ds[idx_start:idx_stop],
        ])

        lignes_valides = Hough(matrice_evt)
        if lignes_valides:
            toutes_les_lignes_trouvees[id_evenement] = lignes_valides

lignes_para = {}

for id_evt, lignes in toutes_les_lignes_trouvees.items():
    n = len(lignes)
    if n >= 2:
        dirs = np.array([l["direction"] for l in lignes])
        D = np.abs(dirs @ dirs.T)  # Pairwise direction cosine matrix of shape (n, n)
        i_upper, k_upper = np.triu_indices(n, k=1)
        if np.any(D[i_upper, k_upper] > cos_alpha_min):
            lignes_para[id_evt] = lignes


def format_resultats(
    toutes_les_lignes_trouvees, lignes_para, max_evts, acquisition_time_exp, duree
):
    """Format reconstructed track summaries, parallel-track events, and rate metrics."""
    lignes = []
    lignes.append(
        f"\nAnalyse terminée. "
        f"{len(toutes_les_lignes_trouvees)} événements "
        f"contiennent des droites confirmées.\n"
    )

    for i, (id_evt, ls) in enumerate(toutes_les_lignes_trouvees.items(), 1):
        lignes.append(f"=== ÉVÉNEMENT {id_evt}, n°{i} ===")
        for line in ls:
            lignes.append(
                f"  -> θ={line['theta']}°, φ={line['phi']}°, "
                f"λ={line['lambda']:.6f}"
            )
            lignes.append(f"  -> {line['points'].shape[0]} points :")
            lignes.append(str(line["points"]))
        lignes.append("-" * 50)

    lignes.append(
        f"\n{len(lignes_para)} événements contiennent "
        f"des droites parallèles.\n"
    )

    for i, (id_evt, ls) in enumerate(lignes_para.items(), 1):
        lignes.append(f"=== ÉVÉNEMENT PARALLÈLE {id_evt}, n°{i} ===")
        for line in ls:
            lignes.append(
                f"  -> θ={line['theta']}°, φ={line['phi']}°, "
                f"λ={line['lambda']:.6f}"
            )
            lignes.append(f"  -> {line['points'].shape[0]} points :")
            lignes.append(str(line["points"]))
        lignes.append("-" * 50)

    lignes += [
        f"\nNombre total d'événements considérés : {max_evts}",
        f"Temps d'exécution : {duree} s",
        f"Événements avec droites : {len(toutes_les_lignes_trouvees)}",
        f"Événements avec droites parallèles : {len(lignes_para)}",
        f"Événements exclus : {len(EVENTS_EXCLUS)}",
        f"Temps d'acquisition expérimental : {acquisition_time_exp:.6f} s",
        f"On a donc une fréquence de : {len(toutes_les_lignes_trouvees)/acquisition_time_exp:.2f} Hz",
    ]
    return "\n".join(lignes)


output_text = format_resultats(
    toutes_les_lignes_trouvees,
    lignes_para,
    max_evts,
    acquisition_time_exp,
    round(time.time() - start, 2),
)
print(output_text)
with open("resultats_analyse.txt", "w", encoding="utf-8") as f:
    f.write(output_text)

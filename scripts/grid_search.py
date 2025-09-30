#!/usr/bin/env python3
import argparse, pathlib, math, sys
import numpy as np

def load_centerline_center_and_radius(path):
    p = pathlib.Path(path).expanduser()
    with open(p, 'r', encoding='utf-8') as f:
        first = f.readline().strip()
    has_header = len(first) > 0 and not (first[0].isdigit() or first[0] == '-' or first[0] == '.')
    if has_header:
        data = np.genfromtxt(p, delimiter=',', names=True, dtype=float, encoding='utf-8')
        names = [n.strip().lower() for n in data.dtype.names]
        def col(n): return data[names[names.index(n)]]
        x,y,z = col('x'), col('y'), col('z')
        P = np.c_[x,y,z]
        R = None
        for cand in ('radius_m','rad_m','r_m','dist_m'):
            if cand in names: R = np.asarray(data[cand], dtype=float)
    else:
        arr = np.loadtxt(p, delimiter=',', dtype=float)
        if arr.ndim == 1: arr = arr[None,:]
        if arr.shape[1] < 3: raise RuntimeError(f"[{p}] Esperaba >=3 columnas (x,y,z)")
        P = arr[:, :3]
        R = arr[:, 3] if arr.shape[1] >= 4 else None
    return P, R

def load_analysis(path):
    p = pathlib.Path(path).expanduser()
    if not p.exists() or str(p) == '-': return {}
    try:
        data = np.genfromtxt(p, delimiter=',', names=True, dtype=None, encoding='utf-8')
        names = [n.strip() for n in data.dtype.names]
        out = {}
        def get(n): return np.asarray(data[n], dtype=float)
        if 'curvature_1pm' in names: out['curvature_1pm'] = get('curvature_1pm')
        if 'radius_curve_m' in names: out['radius_curve_m'] = get('radius_curve_m')
        if 'clearance_mm'  in names: out['clearance_mm']  = get('clearance_mm')
        if 'clearance_m'   in names: out['clearance_m']   = get('clearance_m')
        return out
    except Exception:
        return {}

def estimate_curvature(P):
    n = len(P)
    if n < 3: return np.zeros(n)
    kappa = np.zeros(n)
    for i in range(n):
        i0 = max(0, i-1); i2 = min(n-1, i+1)
        p0,p1,p2 = P[i0],P[i],P[i2]
        a = np.linalg.norm(p1-p0); b = np.linalg.norm(p2-p1); c = np.linalg.norm(p2-p0)
        s2 = (a+b+c)/2.0
        area2 = max(s2*(s2-a)*(s2-b)*(s2-c), 0.0)
        area = math.sqrt(area2)
        if area < 1e-12: R = np.inf
        else: R = (a*b*c)/(4.0*area)
        kappa[i] = 0.0 if not np.isfinite(R) or R==0.0 else 1.0/R
    return kappa

def path_length(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P)>1 else 0.0

def radius_to_mesh(stl_path, P):
    import trimesh
    mesh = trimesh.load(str(pathlib.Path(stl_path).expanduser()), force='mesh')
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = trimesh.util.concatenate(mesh.dump())
    pq = trimesh.proximity.ProximityQuery(mesh)
    d = pq.signed_distance(P)
    return np.abs(d)  # radio local (m)

def r_min_robot_from(L_m, phi_deg):
    # Aproximación: arco poligonal con giro por junta φ (rad) → R_min ≈ L / φ
    phi_rad = math.radians(phi_deg)
    if phi_rad <= 1e-6: return np.inf
    return L_m / phi_rad

def main():
    ap = argparse.ArgumentParser(description="Grid search multi-túnel para elegir Ø, L, φ y N_links.")
    ap.add_argument('--case', action='append', required=True,
                    help='ID:/abs/centerline.csv:/abs/analysis.csv:/abs/tunnel.stl  (analysis o stl pueden ser "-")')
    ap.add_argument('--diams_mm', nargs='+', type=float, required=True, help='p.ej. 10 12 14 16 ...')
    ap.add_argument('--L_m', nargs='+', type=float, required=True, help='longitud de eslabón (m), p.ej. 0.04 0.05 0.06 0.08')
    ap.add_argument('--phis_deg', nargs='+', type=float, required=True, help='límite de giro por junta (deg), p.ej. 60 75 90 110')
    ap.add_argument('--nlinks', nargs='+', type=int, required=True, help='nº de eslabones, p.ej. 10 12 14')
    ap.add_argument('--th_mm', type=float, default=2.0, help='umbral de holgura (mm) para % factible')
    ap.add_argument('--score_w', nargs=5, type=float, default=[1.0, 15.0, 10.0, -0.5, 0.1],
                    help='pesos: [w_pct_ok, w_curv_ok, w_cover_ok, w_diam_penalty, w_clear_mean]')
    ap.add_argument('--out_dir', type=str, required=True, help='directorio de salida para CSVs')
    ap.add_argument('--topk', type=int, default=10, help='top K configs globales')
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Acumular para ranking global (promedio por config)
    # clave config: (diam, L, phi, N)
    global_scores = {}   # key -> list of (score_per_tunnel)
    meta_any = {}        # key -> ejemplo de métricas (se va sobreescribiendo)

    for case in args.case:
        parts = case.split(':')
        if len(parts) not in (3,4):
            print(f"[WARN] Formato inválido en --case: {case}", file=sys.stderr); continue
        ID, p_cent, p_anal = parts[0], parts[1], parts[2]
        p_stl = parts[3] if len(parts)==4 else '-'

        P, R_local = load_centerline_center_and_radius(p_cent)
        A = load_analysis(p_anal)

        # Curvatura/radio del path
        if 'radius_curve_m' in A:
            radius_curve_m = A['radius_curve_m']
        else:
            if 'curvature_1pm' in A: kappa = A['curvature_1pm']
            else: kappa = estimate_curvature(P)
            with np.errstate(divide='ignore'):
                radius_curve_m = np.where(kappa>1e-9, 1.0/kappa, np.inf)
        r_min_path_m = float(np.nanmin(radius_curve_m)) if len(radius_curve_m) else np.nan

        # Radio local desde STL si no viene en centerline
        if R_local is None and p_stl != '-':
            try:
                R_local = radius_to_mesh(p_stl, P)
            except Exception as e:
                print(f"[WARN] ({ID}) No pude calcular R_local con STL: {e}", file=sys.stderr)
                R_local = None

        # Métricas de diámetro local (indep. robot)
        D_local_mean_mm = D_local_min_mm = np.nan
        if R_local is not None and len(R_local)==len(P):
            D_local = 2.0 * R_local * 1000.0
            D_local_mean_mm = float(np.nanmean(D_local))
            D_local_min_mm  = float(np.nanmin(D_local))

        L_path = path_length(P)

        rows = []
        for d_mm in args.diams_mm:
            r_robot_m = d_mm/2000.0  # Ø→radio en m
            for Lm in args.L_m:
                for phi in args.phis_deg:
                    r_min_robot_m = r_min_robot_from(Lm, phi)
                    curv_ok = 1 if (np.isfinite(r_min_path_m) and r_min_path_m >= r_min_robot_m) else 0
                    for N in args.nlinks:
                        cover_ok = 1 if (N*Lm >= L_path) else 0

                        # Holguras con umbral
                        if R_local is not None and len(R_local)==len(P):
                            clearance_mm_vec = (R_local - r_robot_m) * 1000.0
                            pct_ok    = float((clearance_mm_vec >= args.th_mm).mean() * 100.0)
                            clear_min = float(np.nanmin(clearance_mm_vec))
                            clear_mean= float(np.nanmean(clearance_mm_vec))
                        else:
                            pct_ok = clear_min = clear_mean = np.nan

                        # Score (ajustable por pesos)
                        w1,w2,w3,w4,w5 = args.score_w
                        score = 0.0
                        if not np.isnan(pct_ok):      score += w1 * pct_ok
                        score += w2 * curv_ok
                        score += w3 * cover_ok
                        score += w4 * d_mm
                        if not np.isnan(clear_mean):  score += w5 * clear_mean

                        row = [
                            ID, d_mm, Lm, phi, N,
                            round(r_min_robot_m, 3),
                            round(r_min_path_m, 3) if np.isfinite(r_min_path_m) else np.inf,
                            round(pct_ok, 1) if not np.isnan(pct_ok) else np.nan,
                            round(clear_mean, 2) if not np.isnan(clear_mean) else np.nan,
                            round(clear_min, 2) if not np.isnan(clear_min) else np.nan,
                            round(D_local_mean_mm, 1) if not np.isnan(D_local_mean_mm) else np.nan,
                            round(D_local_min_mm, 1)  if not np.isnan(D_local_min_mm) else np.nan,
                            cover_ok, curv_ok,
                            round(score, 3)
                        ]
                        rows.append(row)

                        key = (d_mm, Lm, phi, N)
                        global_scores.setdefault(key, []).append(score)
                        meta_any[key] = (r_min_robot_m,)

        rows = np.array(rows, dtype=object)
        header = "tunnel_id,diam_mm,L_m,phi_deg,n_links,r_min_robot_m,r_min_path_m,pct_feasible_mm,clear_mean_mm,clear_min_mm,D_local_mean_mm,D_local_min_mm,coverage_ok,curvature_ok,score"
        out_case = out_dir / f"day3_{ID}_grid.csv"
        np.savetxt(out_case, rows, fmt='%s', delimiter=',', header=header, comments='')
        print(f"[OK] {ID}: {out_case}")

    # Ranking global por configuración (promedio de score sobre túneles)
    agg = []
    for key, vals in global_scores.items():
        d_mm, Lm, phi, N = key
        score_mean = float(np.mean(vals))
        score_std  = float(np.std(vals))
        r_min_robot_m = meta_any[key][0]
        agg.append([d_mm, Lm, phi, N, round(r_min_robot_m,3), round(score_mean,3), round(score_std,3), len(vals)])
    agg = sorted(agg, key=lambda r: r[5], reverse=True)

    out_global = out_dir / "day3_global_top.csv"
    header_g = "diam_mm,L_m,phi_deg,n_links,r_min_robot_m,score_mean,score_std,n_tunnels"
    np.savetxt(out_global, np.array(agg[:args.topk], dtype=object), fmt='%s', delimiter=',', header=header_g, comments='')
    print(f"[OK] GLOBAL TOP: {out_global}")
    if len(agg)>0:
        print("Top-3 (preview):")
        for r in agg[:3]:
            print(r)

if __name__ == "__main__":
    main()

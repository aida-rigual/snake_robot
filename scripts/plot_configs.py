#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Genera figuras "de artículo" para el TFG a partir de:
  - day3_F_grid.csv (todas las configuraciones)
  - day3_global_top.csv (TOP-10)  [opcional]

Figuras:
  1) hist_clear_min_improved.png         (histograma holgura mínima, con línea 0)
  2) radios_robot_vs_path_improved.png   (r_min_robot vs r_min_path, con y=x)
  3) scatter_diam_vs_pct_improved.png    (diámetro vs % factible, color L, φ par/impar, overlay TOP)
  4) heatmap_diam_L_pctfeasible.png      (mediana de % factible por (diam, L))
  5) boxplot_clearmin_por_diam.png       (distribución de holgura mínima por diámetro)
  6) summary_full.csv                    (resumen estadístico de todas las columnas)

Uso:
  python make_figs_tfg.py --csv_all day3_F_grid.csv --csv_top day3_global_top.csv --outdir figs_tfg
"""
import argparse, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend no interactivo
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------ utilidades ------------------------
def read_clean(path: str) -> pd.DataFrame:
    """Lee CSV y convierte automáticamente a numéricas las columnas que lo permitan."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype(str).str.strip().str.replace(",", ".", regex=False)
            num = pd.to_numeric(s, errors="coerce")
            # si más del 50% de la columna pudo convertirse, la dejamos numérica
            if num.notna().mean() > 0.5:
                df[c] = num
            else:
                df[c] = s
    return df

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

# ------------------------ figuras ------------------------
def fig_hist_clear_min(df: pd.DataFrame, outpng: str):
    if "clear_min_mm" not in df.columns: return
    v = df["clear_min_mm"].dropna()
    if v.empty: return
    fig = plt.figure(figsize=(6,4))
    plt.hist(v, bins=30)
    plt.axvline(0, linestyle="--", linewidth=1)  # contacto
    plt.xlabel("Holgura mínima por configuración (mm)")
    plt.ylabel("Frecuencia")
    plt.title("Distribución de holgura mínima (línea 0 mm = contacto)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close(fig)

def fig_radios_robot_vs_path(df: pd.DataFrame, outpng: str):
    need = {"r_min_robot_m","r_min_path_m"}
    if not need.issubset(df.columns): return
    rr = df["r_min_robot_m"]; rp = df["r_min_path_m"]
    m = rr.notna() & rp.notna()
    if not m.any(): return
    lim = float(np.nanmax([rr[m].max(), rp[m].max(), 0.05]))
    fig = plt.figure(figsize=(5,5))
    plt.scatter(rr[m], rp[m], s=35)
    xs = np.linspace(0, lim, 200); plt.plot(xs, xs, "--", lw=1)  # igualdad
    plt.xlabel("Radio mínimo admisible del robot (m)")
    plt.ylabel("Radio mínimo del trayecto (m)")
    plt.title("Comparación de radios mínimos (línea y=x)")
    plt.grid(True, alpha=0.3); plt.axis("equal")
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close(fig)

def fig_scatter_diam_vs_pct(df: pd.DataFrame, outpng: str, top: pd.DataFrame|None):
    # en tu CSV la columna se llama 'pct_feasible_mm'
    ycol = "pct_feasible_mm" if "pct_feasible_mm" in df.columns else "pct_feasible"
    need = {"diam_mm", ycol}
    if not need.issubset(df.columns): return
    m = df["diam_mm"].notna() & df[ycol].notna()
    if not m.any(): return

    fig = plt.figure(figsize=(7,4.6))
    sc = plt.scatter(df.loc[m,"diam_mm"], df.loc[m,ycol],
                     c=df.loc[m,"L_m"] if "L_m" in df.columns else None,
                     s=42, alpha=0.9, edgecolors="none")
    if "L_m" in df.columns:
        cb = plt.colorbar(sc); cb.set_label("L (m)")

    # marcadores diferentes por paridad de φ si existe
    if "phi_deg" in df.columns and df["phi_deg"].notna().any():
        for ph in sorted(df.loc[df["phi_deg"].notna(),"phi_deg"].round().unique()):
            mk = "o" if int(ph)%2==0 else "s"
            mm = m & (df["phi_deg"].round()==ph)
            plt.scatter(df.loc[mm,"diam_mm"], df.loc[mm,ycol],
                        marker=mk, facecolors="none", edgecolors="k", s=34)
        plt.legend([plt.Line2D([0],[0], marker='o', linestyle=''),
                    plt.Line2D([0],[0], marker='s', linestyle='')],
                   ['φ par', 'φ impar'], frameon=False, loc='lower left')

    # overlay de TOP-10 (si se pasa csv_top)
    if top is not None and "diam_mm" in top.columns and top["diam_mm"].notna().any():
        plt.scatter(top["diam_mm"], np.interp(top["diam_mm"], df.loc[m,"diam_mm"], df.loc[m,ycol]),
                    marker="x", s=95, linewidths=1.6, label="Top-10")
        # no añadimos leyenda para no ensuciar; la X es evidente

    plt.xlabel("Diámetro robot (mm)")
    plt.ylabel("% puntos con holgura ≥ umbral")
    plt.title("Cobertura de puntos factibles vs diámetro (color: L)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close(fig)

def fig_heatmap_diam_L_pct(df: pd.DataFrame, outpng: str):
    ycol = "pct_feasible_mm" if "pct_feasible_mm" in df.columns else "pct_feasible"
    need = {"diam_mm","L_m",ycol}
    if not need.issubset(df.columns): return
    agg = (df.dropna(subset=list(need))
             .groupby(["diam_mm","L_m"])[ycol]
             .median().reset_index())
    if agg.empty: return
    diam_vals = sorted(agg["diam_mm"].unique())
    L_vals    = sorted(agg["L_m"].unique())
    grid = np.full((len(L_vals), len(diam_vals)), np.nan)
    for i,L in enumerate(L_vals):
        row = (agg[agg["L_m"]==L][["diam_mm",ycol]]
                  .set_index("diam_mm").reindex(diam_vals))
        grid[i,:] = row[ycol].to_numpy()

    fig = plt.figure(figsize=(7.2,4.8))
    im = plt.imshow(grid, aspect="auto", origin="lower")
    plt.xticks(range(len(diam_vals)), [f"{d:.0f}" for d in diam_vals])
    plt.yticks(range(len(L_vals)), [f"{L*100:.0f} cm" for L in L_vals])
    plt.xlabel("Diámetro robot (mm)")
    plt.ylabel("Longitud de eslabón L")
    plt.title("% puntos factibles — mediana por (diámetro, L)")
    cb = plt.colorbar(im); cb.set_label("% factible (mediana)")
    plt.tight_layout(); plt.savefig(outpng, dpi=230); plt.close(fig)

def fig_boxplot_clearmin_por_diam(df: pd.DataFrame, outpng: str, max_cats=10):
    need = {"clear_min_mm","diam_mm"}
    if not need.issubset(df.columns): return
    tmp = df.dropna(subset=list(need))
    if tmp.empty: return
    # usamos los diámetros más frecuentes para no sobrecargar el eje-x
    diams = tmp["diam_mm"].round().value_counts().sort_index().index.tolist()[:max_cats]
    data = [tmp.loc[(tmp["diam_mm"].round()==d),"clear_min_mm"].to_numpy() for d in diams]
    fig = plt.figure(figsize=(8,4.4))
    plt.boxplot(data, showfliers=False)
    plt.xticks(range(1,len(diams)+1), [f"{d:.0f}" for d in diams])
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Diámetro robot (mm) [top frecuencias]")
    plt.ylabel("Holgura mínima (mm)")
    plt.title("Holgura mínima por diámetro — distribución")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close(fig)

def save_summary(df: pd.DataFrame, outcsv: str):
    """Resumen estadístico tipo pandas.describe() para todas las columnas."""
    desc = df.describe(include="all").transpose()
    desc.to_csv(outcsv)

# ------------------------ main ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_all", required=True, help="CSV con todas las configuraciones (day3_F_grid.csv)")
    ap.add_argument("--csv_top", required=False, default=None, help="CSV con top-10 (opcional)")
    ap.add_argument("--outdir",   required=True, help="Carpeta de salida")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    DF  = read_clean(args.csv_all)
    TOP = read_clean(args.csv_top) if args.csv_top else None

    # Figuras
    fig_hist_clear_min(DF,   os.path.join(args.outdir, "hist_clear_min_improved.png"))
    fig_radios_robot_vs_path(DF, os.path.join(args.outdir, "radios_robot_vs_path_improved.png"))
    fig_scatter_diam_vs_pct(DF,  os.path.join(args.outdir, "scatter_diam_vs_pct_improved.png"), TOP)
    fig_heatmap_diam_L_pct(DF,   os.path.join(args.outdir, "heatmap_diam_L_pctfeasible.png"))
    fig_boxplot_clearmin_por_diam(DF, os.path.join(args.outdir, "boxplot_clearmin_por_diam.png"))

    # Resumen
    save_summary(DF, os.path.join(args.outdir, "summary_full.csv"))

    print(f"[OK] Figuras y resumen generados en: {args.outdir}")

if __name__ == "__main__":
    main()

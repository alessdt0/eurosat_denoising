"""Figura finale: baseline, AE di riferimento, AE vincente, VAE e VAE con skip."""
from __future__ import annotations
import argparse
from pathlib import Path

from .report import load_results


def curves(best):
    """Etichette e stili delle curve: (chiave, etichetta, colore, stile)."""
    items = [
        ("baseline", "baseline rumorosa", "gray", "--"),
        ("ae", "AE (riferimento)", "#1f77b4", "-"),
        ("ae_skip32", "AE + skip", "#8c564b", "-"),
        (best, f"AE migliore ({best})", "#2ca02c", "-"),
        ("vae", "VAE", "#ff7f0e", "-"),
        ("vae_skip32", "VAE + skip", "#d62728", "-"),
    ]
    # Se il vincitore e' gia' ae_skip32 non va disegnato due volte.
    seen, out = set(), []
    for item in items:
        if item[0] not in seen:
            seen.add(item[0]); out.append(item)
    return tuple(out)


def _index_by_arch(records):
    """Mappa architettura -> {(noise_std, blur_sigma): record}."""
    index = {}
    for record in records:
        arch = record.get("arch") or record["model"]
        index.setdefault(arch, {})[(record["noise_std"], record["blur_sigma"])] = record
    return index


def plot_best_vs_baseline(records, best, save_path=None):
    """PSNR al variare del rumore, un pannello per livello di blur."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 13,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    })
    index = _index_by_arch(records)
    configs = {c for by_cfg in index.values() for c in by_cfg}
    noise_values = sorted({c[0] for c in configs})
    blur_values = sorted({c[1] for c in configs}, key=lambda b: (b is not None, b or 0.0))
    fig, axes = plt.subplots(1, len(blur_values), figsize=(3.2 * len(blur_values), 3.0), squeeze=False)
    for ax, blur_sigma in zip(axes[0], blur_values):
        for arch, label, color, style in curves(best):
            xs, ys = [], []
            for noise_std in noise_values:
                key = (noise_std, blur_sigma)
                if arch == "baseline":
                    # La baseline e' in ogni record: si usa il primo disponibile.
                    ref = next((index[a][key] for a in index if key in index[a]), None)
                    value = None if ref is None else ref["baseline_psnr"]
                else:
                    rec = index.get(arch, {}).get(key)
                    value = None if rec is None else rec["psnr"]
                if value is not None:
                    xs.append(noise_std); ys.append(value)
            if xs:
                ax.plot(xs, ys, marker="o" if style == "-" else None, color=color, linestyle=style, label=label)
        ax.set_title("senza blur" if blur_sigma is None else f"blur {blur_sigma:g}")
        ax.set_xlabel("rumore ($\\sigma$)")
        ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    return fig


def main(argv=None):
    """CLI: genera la figura finale da una sola cartella di risultati."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Confronto baseline / AE / AE migliore / VAE / VAE+skip")
    parser.add_argument("--sweep-dir", default="outputs/sweep_final", help="JSON della griglia finale")
    parser.add_argument("--best", default="ae_skip32", help="architettura vincente della fase 1")
    parser.add_argument("--output-dir", default="outputs/report_final", help="cartella di destinazione")
    args = parser.parse_args(argv)

    records = load_results(args.sweep_dir)
    if not records:
        print(f"Nessun risultato in {args.sweep_dir}")
        return 1
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.close(plot_best_vs_baseline(records, args.best, output_dir / "psnr_vs_noise_best.png"))
    print(f"Salvato {output_dir / 'psnr_vs_noise_best.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

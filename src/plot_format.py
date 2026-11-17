import matplotlib as mpl

mpl.rcParams.update({
    # -------------------------
    # TEXT / FONT (CAS-style)
    # -------------------------
    "text.usetex": True,  # critical for LaTeX consistency
    "font.family": "serif",

    # Matches Elsevier-like Times production pipeline
    "text.latex.preamble": r"""
        \usepackage{newtxtext,newtxmath}
    """,

    # -------------------------
    # FIGURE SIZES (optional default baseline)
    # -------------------------
    # (still inches internally, but consistent presets)
    # "figure.figsize": (3.35, 2.5),   # single-column default

    # -------------------------
    # AXES STYLING
    # -------------------------
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.linewidth": 1.0,
    "axes.titlesize":  12,
    

    # -------------------------
    # TICKS
    # -------------------------
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,


    # -------------------------
    # LEGEND
    # -------------------------
    "legend.fontsize": 9,
    "legend.frameon": True,
    

    # -------------------------
    # LINES / MARKERS
    # -------------------------
    "lines.linewidth": 1.5,
    "lines.markersize": 5,

    # -------------------------
    # OUTPUT QUALITY
    # -------------------------
    "pdf.fonttype": 42,   # TrueType fonts (editable in Illustrator)
    "ps.fonttype": 42,
    "savefig.dpi": 400,

    # -------------------------
    # GRID (optional, subtle academic style)
    # -------------------------
    "axes.grid": False,
})
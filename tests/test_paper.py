import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from crema import paper, style


def test_print_theme_restores_screen_theme():
    with mpl.rc_context():
        style.apply()
        before = dict(mpl.rcParams)
        with paper.theme():
            assert mpl.rcParams["figure.facecolor"] == "white"
            assert mpl.rcParams["text.color"] == paper.TEXT
            assert mpl.rcParams["legend.labelcolor"] == paper.TEXT
            assert mpl.rcParams["font.family"] == [style.FONT]
        assert dict(mpl.rcParams) == before


def test_exports_embed_renderer_and_preserve_data(tmp_path):
    x = np.array([0.1, 1.0, 10.0])
    y = np.array([-2.0, 0.0, 4.0])
    with mpl.rc_context():
        fig, ax = paper.subplots(figsize=(3.4, 2.5))
        (line,) = ax.semilogx(x, y, "o--", label=r"$\psi_0$")
        ax.set_xlabel(r"$\hat r$")
        ax.legend()
        for suffix in ("pdf", "svg", "png"):
            out = paper.save(fig, tmp_path / "figures" / f"plot.{suffix}")
            assert out.stat().st_size > 1000
        pdf = (tmp_path / "figures/plot.pdf").read_bytes()
        assert b"/Creator (coffee-crema" in pdf
        assert b"/FontFile2" in pdf
        assert "coffee-crema" in (tmp_path / "figures/plot.svg").read_text()
        with Image.open(tmp_path / "figures/plot.png") as image:
            assert image.info["Software"].startswith("coffee-crema")
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), y)
        assert ax.get_xscale() == "log"
        plt.close(fig)


def test_print_colour_maps(tmp_path):
    with paper.theme():
        assert mpl.rcParams["image.cmap"] == paper.SEQUENTIAL
        seq, div = mpl.colormaps[paper.SEQUENTIAL], mpl.colormaps[paper.DIVERGING]
        # Small values and the diverging reference are light on white paper.
        assert style.oklch_lightness(np.array(seq(0.0)[:3])) > 0.95
        assert style.oklch_lightness(np.array(div(0.5)[:3])) > 0.95
        assert style.oklch_lightness(np.array(seq(1.0)[:3])) < 0.3
        fig, ax = paper.subplots(figsize=(3.4, 2.5))
        mesh = ax.pcolormesh(np.arange(12.0).reshape(3, 4), rasterized=True)
        fig.colorbar(mesh, ax=ax)
        assert mesh.get_cmap().name == paper.SEQUENTIAL
        out = paper.save(fig, tmp_path / "map.pdf")
        assert b"/Creator (coffee-crema" in out.read_bytes()
        plt.close(fig)


def test_unsupported_export_does_not_create_file(tmp_path):
    with paper.theme():
        fig, _ = plt.subplots()
        with pytest.raises(ValueError, match="Publication figures"):
            paper.save(fig, tmp_path / "plot.jpg")
        assert not (tmp_path / "plot.jpg").exists()
        plt.close(fig)

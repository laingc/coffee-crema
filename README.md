# coffee-crema

Animations and still figures from [COFFEE](https://github.com/coffee-gr/coffee) output,
made to look good on a big screen.

![A gravitational wave comes in from past null infinity, passes the cylinder at spatial infinity, reflects off the inner boundary and leaves through future null infinity](docs/media/scattering-hero.gif)

*The scattering run of arXiv:2608.01541 (Fig. 17), computed with COFFEE 0.4.0 and rendered
with `crema render`. The full 1080p video is in the
[release assets](https://github.com/coffee-gr/coffee-crema/releases).*

crema reads two kinds of file:

- **COFFEE HDF5 output**, as `coffee.actions.SimOutput` writes it. 1D runs become a
  space-time picture that fills in as time passes, with the current profile of every variable
  beside it. 2D runs become a glowing map of one variable, with the norm of each variable
  against time.
- **Spacetime files** for evolutions whose slices are not `t = const`, such as the linearised
  spin-2 field that the paper evolves from past null infinity, through the cylinder at spatial
  infinity, to future null infinity. `crema spin2` runs those evolutions with COFFEE and writes
  the files.

If you publish figures or videos made with crema, please [cite it](#citing).

## Install

You need Python 3.10 or later and ffmpeg. If ffmpeg is not on your `PATH`, the `ffmpeg`
extra installs a copy.

```sh
pip install "coffee-crema[coffee] @ git+https://github.com/coffee-gr/coffee-crema"
```

The `coffee` extra installs COFFEE (`coffeegrinder` on PyPI), which you need only to run
evolutions. To render files that you already have, leave it out. Use `coffee-jax` instead of
`coffee` to run the evolutions on a GPU with JAX.

## Quick start

The spin-2 systems live in the COFFEE repository, so check it out first:

```sh
git clone --branch 0.4.0 https://github.com/coffee-gr/coffee coffee-gr

crema spin2 scattering --coffee-gr coffee-gr --out scattering.h5      # about 20 s on a laptop
crema render scattering.h5 --out scattering.mp4 --poster scattering.png --gif scattering.gif
crema figure scattering.h5 --out scattering-components.png
```

The data sets are the paper's: `scattering` (Fig. 17), `piecewise` (Fig. 18), `bumps`
(Fig. 16) and `exact` (Fig. 15). Add `--backend jax` to run on a GPU.

For ordinary COFFEE output:

```sh
crema info run.hdf
crema render run.hdf --out run.mp4 --labels '\pi,\psi_x,\psi_y' --title "My run"
```

`examples/wave2d.py` is a complete COFFEE program (a 2D wave equation in a box, with
summation-by-parts operators and reflecting walls) that writes such a file.

`make data gallery` regenerates the spin-2 and 2D data and their images in this README.

## Gallery

| | |
|---|---|
| ![The five components over the whole spacetime](docs/media/scattering-components.png) | ![The piecewise polynomial data at t = 2.4](docs/media/piecewise-hero.png) |
| `crema figure`: the five components of the scattering run over the whole conformal spacetime, and what reaches I⁺ | `crema render`: the piecewise polynomial data (Fig. 18) |
| ![Data computed on past null infinity](docs/media/bumps-components.png) | ![The exact solution, psi 2](docs/media/exact-diagram.png) |
| `crema figure`: data computed on I⁻ (Fig. 16) | `crema render --scene diagram --component 2`: the exact solution (Fig. 15) |
| ![Two pulses in a box](docs/media/wave2d.png) | ![Advection of a Gaussian](docs/media/advection1d.png) |
| A 2D COFFEE run (`examples/wave2d.py`) | A 1D COFFEE run (`systems/OneDAdvection_sbp`) |

## Reading the spin-2 animation

- **The diagram** is the conformal picture of the evolution domain in the coordinates of the
  diagonal gauge: time runs left to right and the radius `r` runs up to the cylinder at
  `r = 1`. The left edge is past null infinity I⁻, the right edge is future null infinity I⁺
  and the bottom is the inner boundary. The glowing line is the current slice. The evolution
  starts on I⁻ with tilted slices (the horizontal gauge), crosses the cylinder on flat slices,
  and finishes on a grid that follows I⁺.
- **The colour** is the field strength `|ψ| = (ψ₀² + … + ψ₄²)^½` by default. The scale is an
  asinh stretch over three decades, so a wave a thousand times weaker than the peak still
  shows. Pass `--component k` to show one signed component instead.
- **The discs** show each component on the current slice in a plane through the axis of
  symmetry: radius is `r` (the cylinder is the rim) and the angular pattern is the
  spin-weighted harmonic `ₛY₂₀(θ)` with `s = 2 − k`. The rim turns cream once the slices pull
  away from the cylinder.
- **The trace** is ψ₄ on I⁺: the gravitational radiation that leaves the spacetime.

## How it looks the way it does

- **Colour maps** built in OKLCH: *espresso* (diverging, blue against amber, with a dark
  neutral middle so that zero is quiet on a dark background) and *crema* (sequential, from
  roast to cream). In both, lightness rises steadily with the size of the value, and the
  tests check it. For print, *latte* has the blue and amber of espresso with a light
  neutral middle, and *crema_r* runs from cream to roast.
- **Bloom:** bright regions get screen-blended Gaussian halos at three scales, and lines are
  drawn over wider, fainter copies of themselves.
- **Type:** IBM Plex Sans and Mono are bundled, so frames look the same on every machine.
- **Video:** frames go straight from matplotlib to ffmpeg as raw RGBA, then to H.264
  (`yuv420p`, BT.709, CRF 18) that plays everywhere. Images are rounded to 8 bits before
  drawing, so their backgrounds match the figure exactly and no faint boxes show in the video.

## From Python

```python
from crema.io import Spacetime, load_coffee
from crema.scenes import HeroScene, render
from crema.runs import scene_for

render(HeroScene(Spacetime.load("scattering.h5")), out="hero.mp4", poster="hero.png")
render(scene_for(load_coffee("run.hdf")), out="run.mp4")
```

Scenes are ordinary matplotlib figures with an `update(state)` method, built from panels
(`DiagramPanel`, `DiscPanel`, `ScriTrace`) in `crema.panels`.

## Journal plots

`crema.paper` renders convergence curves, timings and other supplied data for print.
It uses a white background, darker versions of the component colours, and the bundled
IBM Plex fonts. PDF and SVG curves stay as vectors. PDF fonts are embedded.

```python
from crema import paper

fig, ax = paper.subplots(figsize=(3.4, 2.6))
ax.loglog(points, error, "o--", label="GL2")
ax.set_xlabel("radial points")
ax.set_ylabel("maximum error")
ax.legend()
paper.save(fig, "convergence.pdf")
```

Supply the data, axis scales and labels explicitly. crema does not normalise values or
choose a logarithmic scale. Use markers or line styles as well as colours to identify series.
`paper.save` accepts PDF, SVG and PNG, and records the renderer in the file metadata.

For an existing Matplotlib script, call `paper.apply()` before creating its figures, then
replace `fig.savefig(...)` with `paper.save(fig, ...)`. Use `with paper.theme():` to restore
the previous style after a plotting block. `paper.subplots` accepts Matplotlib's subplot
arguments. Pass `layout=None` if the script arranges its own panels and legends.

For maps and other 2D plots, the theme registers two colour maps for white paper:
`paper.SEQUENTIAL` (`crema_r`, the default for images: cream for small values, roast for
large) and `paper.DIVERGING` (`latte`: blue below a reference value, amber above, light at
the reference). Centre a diverging map on the value that matters, such as zero or the
design order of a convergence rate:

```python
from matplotlib.colors import LogNorm, Normalize

ax.pcolormesh(t_edges, r_edges, error, cmap=paper.SEQUENTIAL, norm=LogNorm(1e-10, 1e-4))
ax.pcolormesh(t_edges, r_edges, rate, cmap=paper.DIVERGING, norm=Normalize(2, 6))  # 4 is white
```

Pass `rasterized=True` to `pcolormesh` for large grids, so that the PDF stays small while
the axes and text stay vector.

## Development

```sh
uv venv && uv pip install -e ".[dev]"
make test COFFEE_GR=../coffee-gr      # without COFFEE_GR the spin-2 test is skipped
make lint
```

## Citing

If you publish work that uses crema, including figures or animations made with it, please
cite it. GitHub's **Cite this repository** button gives the same reference from
[CITATION.cff](CITATION.cff).

```bibtex
@software{laing_crema_2026,
  author  = {Laing, Christopher},
  title   = {{coffee-crema}: animations and still figures from {COFFEE} output},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/coffee-gr/coffee-crema}
}
```

Some BibTeX styles do not print `@software` entries or the `url` field. For those, change the
entry type to `@misc` and add `howpublished = {\url{https://github.com/coffee-gr/coffee-crema}}`.

If you render the spin-2 runs, please also cite [COFFEE](https://github.com/coffee-gr/coffee)
and the paper that the runs come from: M. Barrer, J. Frauendiener, J. Hennig, O. Markwell,
C. Stevens and J. Thompson-Fawcett, *Fully global numerical evolutions of the linearised spin-2
equation*, arXiv:2608.01541 (2026).

## Licence

MIT, see [LICENSE](LICENSE). The bundled IBM Plex fonts are under the SIL Open Font
Licence 1.1.

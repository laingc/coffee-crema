"""The ``crema`` command.

crema info FILE
crema render FILE --out movie.mp4 [--poster still.png] [--gif loop.gif]
crema figure FILE --out figure.png
crema spin2 DATASET --coffee-gr PATH --out FILE
crema gallery DATA_DIR --out DIR
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _size(text):
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1920x1080") from None
    if w % 2 or h % 2:
        raise argparse.ArgumentTypeError("width and height must be even (H.264)")
    return w, h


def _component(text):
    if text == "norm":
        return "norm"
    k = int(text)
    if not 0 <= k <= 4:
        raise argparse.ArgumentTypeError("component must be 0 to 4 or 'norm'")
    return k


def _load(path, args=None):
    from .io import is_spacetime, load_coffee
    from .io import load as load_any

    if is_spacetime(path):
        return load_any(path)
    sim = getattr(args, "sim", None)
    every = getattr(args, "every", 1) or 1
    return load_coffee(path, sim=sim, every=every)


def cmd_info(args):
    from .io import Spacetime, coffee_simulations, is_spacetime

    for path in args.files:
        print(path)
        if is_spacetime(path):
            st = Spacetime.load(path)
            print(
                "  crema spacetime: %d slices, %d components, N = %d"
                % (st.nslices, st.nfields, st.psi.shape[-1])
            )
            for name, n in zip(
                st.phase_names,
                [int((st.phase == i).sum()) for i in range(len(st.phase_names))],
                strict=True,
            ):
                print("    %-28s %d slices" % (name, n))
            for k, v in st.attrs.items():
                print("  %-12s %s" % (k, v))
        else:
            for sim in coffee_simulations(path):
                run = _load(path, argparse.Namespace(sim=sim, every=1))
                print("  %r" % run)
    return 0


def _scene(obj, args):
    from .io import Run
    from .runs import scene_for
    from .scenes import SCENES

    w, h = args.size
    if isinstance(obj, Run):
        labels = args.labels.split(",") if args.labels else None
        return scene_for(obj, var=args.var, labels=labels, title=args.title, width=w, height=h)
    name = args.scene or "hero"
    if name not in SCENES:
        raise SystemExit("unknown scene %r (have: %s)" % (name, ", ".join(SCENES)))
    comp = args.component
    if comp is None:
        comp = "norm" if name == "hero" else 4
    if name == "diagram" and comp == "norm":
        raise SystemExit("the diagram scene shows one component: pass --component 0..4")
    return SCENES[name](obj, k=comp, width=w, height=h, title=args.title)


def cmd_render(args):
    from .movie import to_gif, to_webm
    from .scenes import render

    obj = _load(args.file, args)
    scene = _scene(obj, args)
    out = Path(args.out) if args.out else None
    if out is None and not args.poster:
        raise SystemExit("nothing to do: pass --out and/or --poster")
    render(
        scene,
        out=out,
        poster=args.poster,
        poster_tau=args.poster_at,
        fps=args.fps,
        seconds=args.seconds,
        progress=not args.quiet,
    )
    if out and args.gif:
        to_gif(out, args.gif, width=args.gif_width)
    if out and args.webm:
        to_webm(out, args.webm)
    for p in (out, args.poster, args.gif if out else None, args.webm if out else None):
        if p:
            print("wrote %s" % p)
    return 0


def cmd_figure(args):
    from .figures import FIGURES
    from .io import Spacetime, is_spacetime
    from .movie import poster

    if not is_spacetime(args.file):
        raise SystemExit("%s is not a crema spacetime file (see `crema spin2`)" % args.file)
    fig = FIGURES[args.kind](Spacetime.load(args.file))
    poster(fig, args.out, dpi=fig.dpi * args.scale)
    print("wrote %s" % args.out)
    return 0


def cmd_spin2(args):
    from .bridges import spin2

    st = spin2.run(
        args.dataset,
        args.coffee_gr,
        N=args.N,
        slices=args.slices,
        backend=args.backend,
        cfl=args.cfl,
        out=args.out,
    )
    print(
        "wrote %s: %d slices, N = %d, %d steps in %.1f s"
        % (args.out, st.nslices, st.psi.shape[-1], st.attrs["steps"], st.attrs["seconds"])
    )
    return 0


def cmd_gallery(args):
    """Renders everything for every file in a directory."""
    from .figures import components
    from .io import Spacetime, is_spacetime, load_coffee
    from .movie import poster, to_gif
    from .runs import scene_for
    from .scenes import HeroScene, render

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in data.iterdir() if p.suffix in (".h5", ".hdf", ".hdf5"))
    if not files:
        raise SystemExit("no .h5 or .hdf files in %s" % data)
    for path in files:
        stem = out / path.stem
        print(path.name)
        if is_spacetime(path):
            st = Spacetime.load(path)
            poster(components(st), "%s-components.png" % stem)
            scene = HeroScene(st)
        else:
            scene = scene_for(load_coffee(path))
        render(
            scene,
            out="%s.mp4" % stem,
            poster="%s.png" % stem,
            seconds=args.seconds,
            progress=not args.quiet,
        )
        if args.gif:
            to_gif("%s.mp4" % stem, "%s.gif" % stem, width=args.gif_width)
    return 0


def parser():
    p = argparse.ArgumentParser(
        prog="crema",
        description="Cinematic animations and figures from COFFEE output.",
    )
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    s = sub.add_parser("info", help="describe COFFEE or crema files")
    s.add_argument("files", nargs="+")
    s.set_defaults(func=cmd_info)

    s = sub.add_parser("render", help="render an animation and/or a still")
    s.add_argument("file", help="a COFFEE HDF5 file or a crema spacetime file")
    s.add_argument("--out", help="the video to write (.mp4)")
    s.add_argument("--poster", help="also save a still (.png)")
    s.add_argument("--poster-at", type=float, help="the time of the still")
    s.add_argument("--gif", help="also write a GIF made from the video")
    s.add_argument("--gif-width", type=int, default=960)
    s.add_argument("--webm", help="also write a WebM (VP9) made from the video")
    s.add_argument("--scene", help="for spacetime files: hero (default) or diagram")
    s.add_argument(
        "--component",
        type=_component,
        help="0..4, or norm (default for hero: norm; for diagram: 4)",
    )
    s.add_argument("--var", type=int, default=0, help="for COFFEE files: the variable shown")
    s.add_argument(
        "--labels",
        help="for COFFEE files: variable names, comma separated "
        r"(TeX allowed, such as '\pi,\psi_x')",
    )
    s.add_argument("--sim", help="for COFFEE files with several simulations: which one")
    s.add_argument("--every", type=int, default=1, help="for COFFEE files: read every n-th step")
    s.add_argument("--title")
    s.add_argument("--seconds", type=float, default=14.0, help="length of the evolution")
    s.add_argument("--fps", type=int, default=30)
    s.add_argument("--size", type=_size, default=(1920, 1080), help="WIDTHxHEIGHT")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_render)

    s = sub.add_parser("figure", help="render a still figure from a spacetime file")
    s.add_argument("file")
    s.add_argument("--out", required=True)
    s.add_argument("--kind", default="components", choices=["components"])
    s.add_argument("--scale", type=float, default=1.0, help="resolution multiplier")
    s.set_defaults(func=cmd_figure)

    from .bridges.spin2 import DATASETS

    s = sub.add_parser("spin2", help="run a spin-2 evolution of arXiv:2608.01541 with COFFEE")
    s.add_argument("dataset", choices=sorted(DATASETS))
    s.add_argument(
        "--coffee-gr", required=True, help="a checkout of https://github.com/coffee-gr/coffee"
    )
    s.add_argument("--out", required=True)
    s.add_argument("-N", type=int, help="grid points (default: the data set's)")
    s.add_argument("--slices", type=int, default=300, help="slices kept per phase")
    s.add_argument("--backend", default="numpy", choices=["numpy", "jax"])
    s.add_argument("--cfl", type=float, default=0.25)
    s.set_defaults(func=cmd_spin2)

    s = sub.add_parser("gallery", help="render every file in a directory")
    s.add_argument("data")
    s.add_argument("--out", required=True)
    s.add_argument("--seconds", type=float, default=14.0)
    s.add_argument("--gif", action="store_true", help="also make GIFs")
    s.add_argument("--gif-width", type=int, default=960)
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(func=cmd_gallery)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

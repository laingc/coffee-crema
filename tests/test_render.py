import shutil

import numpy as np
import pytest
from conftest import write_coffee_like

from crema import cli
from crema.figures import components
from crema.io import Run
from crema.movie import Movie, poster
from crema.runs import FieldScene, LinesScene, scene_for
from crema.scenes import DiagramScene, HeroScene, State, render, timeline

SMALL = dict(width=640, height=360)


def has_ffmpeg():
    if shutil.which("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg  # noqa: F401

        return True
    except ImportError:
        return False


needs_ffmpeg = pytest.mark.skipif(not has_ffmpeg(), reason="no ffmpeg")


def test_timeline_holds_and_is_monotone():
    states = timeline(-1.0, 2.0, fps=10, seconds=3, intro=1, outro=1)
    taus = np.array([s.tau for s in states])
    assert taus[0] == -1.0 and taus[-1] == 2.0
    assert np.all(np.diff(taus) >= 0)
    assert len(states) == 10 + 30 + 10
    assert states[0].fade < 1 and states[-1].fade == 1


@pytest.mark.parametrize("k", ["norm", 4])
def test_hero_scene_draws(tmp_path, spacetime, k):
    scene = HeroScene(spacetime, k=k, **SMALL)
    for tau in (-0.9, 0.5, 2.0):
        scene.update(State(tau))
    poster(scene.fig, tmp_path / "hero.png")
    assert (tmp_path / "hero.png").stat().st_size > 1000


def test_diagram_scene_draws(tmp_path, spacetime):
    scene = DiagramScene(spacetime, k=2, **SMALL)
    scene.update(State(1.5))
    poster(scene.fig, tmp_path / "d.png")


def test_components_figure(tmp_path, spacetime):
    poster(components(spacetime, width=800, height=500), tmp_path / "c.png")


def _run(dim):
    if dim == 1:
        x = np.linspace(-1, 1, 41)
        t = np.linspace(0, 1, 9)
        data = np.stack([np.stack([np.sin(4 * (x - s)), np.cos(4 * (x - s))]) for s in t])
        return Run("one", t, data, [x])
    x = np.linspace(0, 1, 21)
    y = np.linspace(0, 1, 17)
    X, Y = np.meshgrid(x, y, indexing="ij")
    t = np.linspace(0, 1, 5)
    data = np.stack([np.sin(6 * (X - s))[None] * np.cos(3 * Y)[None] for s in t])
    return Run("two", t, data, [x, y])


def test_run_scenes(tmp_path):
    s1 = scene_for(_run(1), labels=["u", r"\pi"], **SMALL)
    assert isinstance(s1, LinesScene)
    s2 = scene_for(_run(2), **SMALL)
    assert isinstance(s2, FieldScene)
    for s in (s1, s2):
        s.update(State(0.37))
        poster(s.fig, tmp_path / "r.png")
    with pytest.raises(ValueError):
        scene_for(_run(1), labels=["only one"])


@needs_ffmpeg
def test_movie_writes_mp4(tmp_path, spacetime):
    scene = HeroScene(spacetime, **SMALL)
    out = render(
        scene, out=tmp_path / "m.mp4", poster=tmp_path / "p.png", fps=5, seconds=1, progress=False
    )
    assert out.stat().st_size > 1000
    assert (tmp_path / "p.png").exists()


@needs_ffmpeg
def test_odd_frame_size_is_refused(tmp_path):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(3.01, 2), dpi=100)
    with pytest.raises(ValueError):
        with Movie(tmp_path / "x.mp4", fig):
            pass


def test_cli_help_and_info(tmp_path, spacetime, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    spacetime.save(tmp_path / "s.h5")
    run = _run(1)
    write_coffee_like(tmp_path / "r.hdf", run.data, run.times, run.axes)
    assert cli.main(["info", str(tmp_path / "s.h5"), str(tmp_path / "r.hdf")]) == 0
    out = capsys.readouterr().out
    assert "902" not in out and "crema spacetime" in out and "<Run 'sim'" in out


def test_cli_render_posters(tmp_path, spacetime):
    spacetime.save(tmp_path / "s.h5")
    run = _run(2)
    write_coffee_like(tmp_path / "r.hdf", run.data, run.times, run.axes)
    size = ["--size", "640x360", "-q"]
    assert (
        cli.main(["render", str(tmp_path / "s.h5"), "--poster", str(tmp_path / "a.png"), *size])
        == 0
    )
    assert (
        cli.main(
            [
                "render",
                str(tmp_path / "s.h5"),
                "--scene",
                "diagram",
                "--component",
                "1",
                "--poster",
                str(tmp_path / "b.png"),
                *size,
            ]
        )
        == 0
    )
    assert (
        cli.main(["render", str(tmp_path / "r.hdf"), "--poster", str(tmp_path / "c.png"), *size])
        == 0
    )
    assert cli.main(["figure", str(tmp_path / "s.h5"), "--out", str(tmp_path / "f.png")]) == 0
    for name in "abcf":
        assert (tmp_path / ("%s.png" % name)).stat().st_size > 1000


def test_cli_rejects_bad_sizes():
    with pytest.raises(SystemExit):
        cli.main(["render", "x.h5", "--size", "641x360"])

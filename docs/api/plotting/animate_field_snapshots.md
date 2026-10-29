# `plotting/animate_field_snapshots.py`

Movie of a snapshot monitor: one panel per polarization, side by side, written as mp4 (ffmpeg) or gif (pillow). Reads the same two formats as [`plot_field_snapshots`](plot_field_snapshots.md).

The default is the **signed** field (`RdBu_r`), because the propagating wavefronts are what a movie shows and squaring removes their sign. `--intensity` plots |E|² (`magma`) instead.

## Command line

```text
python plotting/animate_field_snapshots.py design_path [--monitor MONITOR]
       [--component {Ex,Ey,Ez}] [--intensity] [--per-panel-scale]
       [--fps FPS] [--pct PCT] [--snap-t1 T1] [--snap-t2 T2]
       [--suffix SUFFIX] [--gif] [--dpi DPI] [--data-dir DATA_DIR]
```

| flag | default | meaning |
|---|---|---|
| `design_path` | **required** | design folder (holds `simulation_gpumeep/`) |
| `--monitor` | `snapshot_1` | sensor name; `pop_monitor` for the whole-cell `snap_E` field |
| `--component` | `None` | one component; default is one panel per stored polarization |
| `--intensity` | off | \|E\|² instead of the signed field |
| `--per-panel-scale` | off | one colour scale per polarization instead of a shared one |
| `--fps` | `10` | frames per second |
| `--pct` | `99.5` | percentile that sets the colour limits |
| `--snap-t1` | `None` | window start |
| `--snap-t2` | `None` | window end |
| `--suffix` | `""` | run suffix (`<monitor>_<suffix>.npz`) |
| `--gif` | off | write a gif instead of an mp4 |
| `--dpi` | `110` | output resolution |
| `--data-dir` | `None` | backend directory, e.g. `<design>/simulation_meep`, when the automatic pick is wrong |

**Input:** `<monitor>[_<suffix>].npz` in the backend directory.
**Output:** `<design>/figures/field_movie_<monitor>[_<component>][_I][_pp]<suffix>.{mp4|gif}`; `_I` marks `--intensity`, `_pp` marks `--per-panel-scale`.

```bash
python plotting/animate_field_snapshots.py data/lasing_testing/05b_snapshot
python plotting/animate_field_snapshots.py <design> --monitor snapshot_1 --intensity
python plotting/animate_field_snapshots.py <design> --component Ez --fps 15 --gif
```

The mp4 writer needs `ffmpeg` on `PATH`. It is called with `-pix_fmt yuv420p` and a pad filter to even dimensions, so the file plays in browsers and chat clients.

## Functions

### `animate_field_snapshots`

```python
animate_field_snapshots(design_path: str | Path,
                        monitor: str = "snapshot_1",
                        component: str | None = None,
                        intensity: bool = False,
                        per_panel: bool = False,
                        fps: int = 10,
                        pct: float = 99.5,
                        t_range: tuple[float, float] | None = None,
                        suffix: str = "",
                        gif: bool = False,
                        dpi: int = 110,
                        fig_dir: str | Path | None = None,
                        data_dir: str | Path | None = None) -> Path | None
```

| name | type | default | meaning |
|---|---|---|---|
| `design_path` | `str | Path` | **required** | design folder |
| `monitor` | `str` | `"snapshot_1"` | sensor name |
| `component` | `str | None` | `None` | one component, else every stored one |
| `intensity` | `bool` | `False` | \|E\|² instead of `Re(E)` |
| `per_panel` | `bool` | `False` | separate colour scale and colour bar per panel |
| `fps` | `int` | `10` | frame rate |
| `pct` | `float` | `99.5` | percentile for the colour limits |
| `t_range` | `tuple | None` | `None` | `(t_min, t_max)`; `None` keeps every snapshot |
| `suffix` | `str` | `""` | run suffix |
| `gif` | `bool` | `False` | `PillowWriter` instead of `FFMpegWriter` |
| `dpi` | `int` | `110` | save resolution |
| `fig_dir` | `str | Path | None` | `None` | output directory; `None` means `<design>/figures` |
| `data_dir` | `str | Path | None` | `None` | backend directory |

**Returns** the movie path, or `None` if the npz is missing or holds no fields.
**Raises** `ValueError` for an unknown component or an empty `t_range`.

The colour scale is fixed for the whole movie. Per-frame autoscaling would make a decaying pulse look constant. By default one scale is shared by all panels, so a weak component (Ex) stays weak next to the signal (Ey).

## Internal helpers

| helper | what it does |
|---|---|
| `_scale(frames, intensity, pct)` | `(vmin, vmax, cmap)` held fixed over the movie: `(0, P_pct(frames), "magma")` for intensity, `(-P_pct(|frames|), +P_pct(|frames|), "RdBu_r")` for the signed field; a zero percentile becomes 1.0 |

## Gotchas

Each frame is drawn as `imshow(field.T, extent=[x0, x1, y0, y1], aspect="equal")`: x horizontal, y vertical, the same orientation as [`grid_figure`](plot_populations.md#grid_figure) (`pcolormesh(x, y, map.T)`). Before commit `e4b5a0f` the extent and labels were y on the horizontal axis, so non-square cells came out with the wrong aspect.

- `2Dsnap` files carry no coordinates, so the axes are in pixels (`px`). Coordinates are used only when both `x` and `y` match the field shape.
- `pct=99.5` deliberately clips the hottest pixels (the source cell).

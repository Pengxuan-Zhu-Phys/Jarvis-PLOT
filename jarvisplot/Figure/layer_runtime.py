from __future__ import annotations

from copy import deepcopy
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from .preprocessor_runtime import add_column, filter_df, sort_by
from .profile_runtime import profiling
from .method_registry import resolve_callable
from .colorbar_runtime import collect_and_attach_colorbar
from .interp_natural_neighbor import (
    drawing_backend_options,
    log_backend_diagnostics,
    resolve_backend,
)
from .dynesty_runtime import render_dynesty_runplot
from .posterior_hpd import prepare_hpd_contour_style
from ..data_generation_contracts import SEPARATE_DATA_METHODS
from ..generated_data import generate_dataframe
from ..utils.expression import eval_scalar_expression

_MISSING_CLIP_PATH = object()

#: Methods whose adapter rebuilds a matrix out of a long table, so they need
#: the frame itself and not just the evaluated coordinate columns -- the
#: ``__grid_*`` metadata that says how big the matrix is lives there.
#: Methods handed the prepared table itself (as ``__df__``) on top of their
#: coordinates: the grid methods read the ``__grid_*`` metadata off it, and
#: corrplot reads the whole correlation table -- var names, indices, rho and
#: the per-pair row count that significance is computed from.
_GRID_TABLE_METHODS = frozenset({"pcolor", "pcolormesh", "imshow", "corrplot"})

def _normalize_layer_combine(value) -> str:
    """Return the canonical combine spelling while keeping v1 YAML usable."""
    raw = str(value or "concat").strip().lower()
    if raw == "seperate":
        return "separate"
    return raw


def _data_block_key(block, index: int) -> str:
    """A deterministic runtime key for one separate data block."""
    label = block.get("label") if isinstance(block, dict) else None
    if isinstance(label, str) and label.strip():
        return label.strip()
    source = block.get("source") if isinstance(block, dict) else None
    if isinstance(source, str) and source.strip():
        return source.strip()
    return f"generated[{index}]"


def separate_block_options(layer) -> dict[str, dict]:
    """Return per-block styles/labels keyed exactly as ``load_layer_data``."""
    out: dict[str, dict] = {}
    for index, block in enumerate(layer.get("data") or ()):
        if not isinstance(block, dict):
            continue
        key = _data_block_key(block, index)
        if key in out:
            raise ValueError(
                f"Layer '{layer.get('name', '')}' has duplicate separate data label/key {key!r}"
            )
        raw_style = block.get("style")
        out[key] = {
            "label": block.get("label") if isinstance(block.get("label"), str) else None,
            "style": dict(raw_style) if isinstance(raw_style, dict) else {},
        }
    return out


def _clip_expr_inside(expr: str, point) -> bool:
    px, py = float(point[0]), float(point[1])
    try:
        result = eval_scalar_expression(
            expr,
            {
                "x": px,
                "y": py,
                "numpy": np,
                "abs": abs,
                "min": min,
                "max": max,
            },
        )
        return bool(result)
    except Exception as exc:
        raise ValueError(f"layer clip_expr failed for {expr!r}: {exc}") from exc


def _clip_polygon_to_expr(poly, expr: str, *, iterations: int = 48):
    """Clip a polygon to the region where expr is True in data coordinates."""
    expr = str(expr or "").strip()
    if not expr or not poly:
        return poly

    def inside(pt) -> bool:
        return _clip_expr_inside(expr, pt)

    def intersect(a, b):
        pa = np.asarray(a, dtype=float)
        pb = np.asarray(b, dtype=float)
        a_inside = inside(pa)
        lo = pa
        hi = pb
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            if inside(mid) == a_inside:
                lo = mid
            else:
                hi = mid
        return tuple(0.5 * (lo + hi))

    out = []
    start = poly[-1]
    start_inside = inside(start)
    for end in poly:
        end_inside = inside(end)
        if end_inside:
            if not start_inside:
                out.append(intersect(start, end))
            out.append(end)
        elif start_inside:
            out.append(intersect(start, end))
        start = end
        start_inside = end_inside
    return out


def _layer_clip_path_from_style(ax, style: dict):
    expr = style.pop("clip_expr", style.pop("clip_where", None))
    if expr is None:
        return None
    raw_ax = getattr(ax, "ax", ax)
    try:
        x0, x1 = raw_ax.get_xlim()
        y0, y1 = raw_ax.get_ylim()
    except Exception as exc:
        raise ValueError("layer clip_expr requires axes with data limits") from exc

    xmin, xmax = sorted((float(x0), float(x1)))
    ymin, ymax = sorted((float(y0), float(y1)))
    rect = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    clipped = _clip_polygon_to_expr(rect, str(expr))
    if len(clipped) < 3:
        return MplPath([(xmin, ymin), (xmin, ymin)], [MplPath.MOVETO, MplPath.CLOSEPOLY])

    vertices = list(clipped) + [tuple(clipped[0])]
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(clipped) - 1) + [MplPath.CLOSEPOLY]
    return MplPath(vertices, codes)


def _layer_clip_targets(ax):
    raw_ax = getattr(ax, "ax", None)
    targets = []
    for obj in (ax, raw_ax):
        if obj is not None and not any(obj is prev for prev in targets):
            targets.append(obj)
    return targets


def _call_with_layer_clip(ax, clip_path, func, *args, **kwargs):
    if clip_path is None:
        return func(*args, **kwargs)

    states = []
    for target in _layer_clip_targets(ax):
        states.append((target, getattr(target, "_clip_path", _MISSING_CLIP_PATH)))
        target._clip_path = clip_path
    try:
        return func(*args, **kwargs)
    finally:
        for target, previous in reversed(states):
            if previous is _MISSING_CLIP_PATH:
                try:
                    delattr(target, "_clip_path")
                except Exception:
                    pass
            else:
                target._clip_path = previous


def _resolve_csv_export_path(fig, target):
    if isinstance(target, dict):
        raw = target.get("path", target.get("file", target.get("target", target.get("value", ""))))
    else:
        raw = target
    path = str(raw).strip()
    if not path:
        raise ValueError("to_csv requires a non-empty path")
    return Path(fig.load_path(path))


def _save_dataframe_csv(fig, df, target):
    out_path = _resolve_csv_export_path(fig, target)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(df, pd.DataFrame):
        df.to_csv(out_path, index=False)
    else:
        pd.DataFrame(df).to_csv(out_path, index=False)
    if fig.logger:
        fig.logger.debug(f"Saved transformed dataframe to CSV -> {out_path}")
    return out_path


def _coerce_positive_int(value, default: int) -> int:
    try:
        n = int(value)
        if n > 0:
            return n
    except Exception:
        pass
    return int(default)


def _resolve_interp_grid_size(interp_cfg: dict | None, x_size: int, y_size: int) -> tuple[int, int]:
    default_n = 500
    if not isinstance(interp_cfg, dict):
        return default_n, default_n

    base = interp_cfg.get("bin", interp_cfg.get("resolution", default_n))
    nx = interp_cfg.get("nx", interp_cfg.get("xbin", base))
    ny = interp_cfg.get("ny", interp_cfg.get("ybin", base))

    grid_cfg = interp_cfg.get("grid", None)
    if isinstance(grid_cfg, dict):
        nx = grid_cfg.get("nx", grid_cfg.get("xbin", nx))
        ny = grid_cfg.get("ny", grid_cfg.get("ybin", ny))

    return _coerce_positive_int(nx, default_n), _coerce_positive_int(ny, default_n)


def _resolve_query_axis(
    ax,
    axis_name: str,
    values,
    *,
    npts: int,
    interp_cfg: dict | None = None,
    logger=None,
):
    values = np.asarray(values, dtype=float).reshape(-1)
    scale = str(ax.get_xscale() if axis_name == "x" else ax.get_yscale()).lower()

    bounds = None
    if isinstance(interp_cfg, dict):
        bounds = interp_cfg.get(f"{axis_name}lim", None)

    if bounds is None:
        try:
            bounds = ax.get_xlim() if axis_name == "x" else ax.get_ylim()
        except Exception:
            bounds = None

    finite = values[np.isfinite(values)]
    if bounds is None:
        if finite.size:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
        else:
            lo, hi = 0.0, 1.0
    else:
        try:
            lo = float(bounds[0])
            hi = float(bounds[1])
        except Exception:
            lo, hi = 0.0, 1.0

    if not np.isfinite(lo) or not np.isfinite(hi):
        if finite.size:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
        else:
            lo, hi = 0.0, 1.0

    if lo == hi:
        if scale == "log" and lo > 0:
            hi = lo * 10.0
        else:
            hi = lo + 1.0

    if scale == "log":
        positive = finite[finite > 0]
        if lo <= 0 or hi <= 0:
            if positive.size:
                lo = float(np.min(positive))
                hi = float(np.max(positive))
            else:
                if logger:
                    logger.warning(
                        f"natural_neighbor: {axis_name}-axis is log-scaled but has no positive "
                        "finite bounds; falling back to a linear grid"
                    )
                return np.linspace(lo, hi, npts)
        lo = max(lo, np.finfo(float).tiny)
        hi = max(hi, lo * 10.0)
        return np.geomspace(lo, hi, npts)

    return np.linspace(lo, hi, npts)


def _build_contour_query_grid(ax, x, y, *, interp_cfg: dict | None = None, logger=None):
    nx, ny = _resolve_interp_grid_size(interp_cfg, np.size(x), np.size(y))
    xq = _resolve_query_axis(ax, "x", x, npts=nx, interp_cfg=interp_cfg, logger=logger)
    yq = _resolve_query_axis(ax, "y", y, npts=ny, interp_cfg=interp_cfg, logger=logger)
    return np.meshgrid(xq, yq)


def _reconstruct_grid_from_metadata(df, x, y, z):
    if df is None or not hasattr(df, "columns"):
        return None
    cols = set(getattr(df, "columns", []))
    if not {"__grid_ix__", "__grid_iy__"} <= cols:
        return None
    ix = np.asarray(df["__grid_ix__"], dtype=np.int64).reshape(-1)
    iy = np.asarray(df["__grid_iy__"], dtype=np.int64).reshape(-1)
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    n = min(ix.size, iy.size, x.size, y.size, z.size)
    if n == 0:
        return None
    ix = ix[:n]
    iy = iy[:n]
    x = x[:n]
    y = y[:n]
    z = z[:n]
    valid = np.isfinite(ix) & np.isfinite(iy) & (ix >= 0) & (iy >= 0)
    if not np.any(valid):
        return None
    ix = ix[valid]
    iy = iy[valid]
    x = x[valid]
    y = y[valid]
    z = z[valid]
    nx = None
    ny = None
    try:
        if "__grid_nx__" in cols:
            nx = int(np.asarray(df["__grid_nx__"])[0])
        elif "__grid_bin__" in cols:
            nx = int(np.asarray(df["__grid_bin__"])[0])
        if "__grid_ny__" in cols:
            ny = int(np.asarray(df["__grid_ny__"])[0])
        elif "__grid_bin__" in cols:
            ny = int(np.asarray(df["__grid_bin__"])[0])
    except Exception:
        nx = ny = None
    if nx is None:
        nx = int(np.max(ix)) + 1
    if ny is None:
        ny = int(np.max(iy)) + 1
    if nx <= 1 or ny <= 1:
        return None
    X = np.full((ny, nx), np.nan, dtype=float)
    Y = np.full((ny, nx), np.nan, dtype=float)
    Z = np.full((ny, nx), np.nan, dtype=float)
    keep = (ix < nx) & (iy < ny)
    if not np.any(keep):
        return None
    X[iy[keep], ix[keep]] = x[keep]
    Y[iy[keep], ix[keep]] = y[keep]
    Z[iy[keep], ix[keep]] = z[keep]
    return X, Y, Z


def _reconstruct_grid_from_flat_regular(x, y, z):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    if x.size == 0 or x.size != y.size or x.size != z.size:
        return None
    valid_xy = np.isfinite(x) & np.isfinite(y)
    if not np.any(valid_xy):
        return None
    x_valid = x[valid_xy]
    y_valid = y[valid_xy]
    ux, ix = np.unique(x_valid, return_inverse=True)
    uy, iy = np.unique(y_valid, return_inverse=True)
    nx = int(ux.size)
    ny = int(uy.size)
    if nx <= 1 or ny <= 1 or nx * ny != x.size:
        return None
    slots = iy * nx + ix
    if np.unique(slots).size != x.size:
        return None
    Z = np.full((ny, nx), np.nan, dtype=float)
    z_valid = z[valid_xy]
    Z[iy, ix] = z_valid
    X, Y = np.meshgrid(ux, uy)
    return X, Y, Z


def _prepare_contour_args(fig, ax, method_key: str, style: dict, coor: dict, df=None):
    """Prepare positional contour/contourf args and remove interpolation config."""
    interp_cfg = style.pop("interp", None)
    interp_cfg = dict(interp_cfg) if isinstance(interp_cfg, dict) else None

    x = np.asarray(coor.get("x"), dtype=float)
    y = np.asarray(coor.get("y"), dtype=float)
    z = np.asarray(coor.get("z"), dtype=float)

    # A profile grid carries its own cell indices, and rebuilding the mesh from
    # them is both exact and cheap -- but only when the layer did not ask for
    # interpolation. Taking it unconditionally dropped `style.interp` on the
    # floor for exactly the plots that set it: the binned ones with holes.
    grid = _reconstruct_grid_from_metadata(df, x, y, z) if interp_cfg is None else None
    if grid is not None:
        X, Y, Z = grid
        style = prepare_hpd_contour_style(
            Z,
            X,
            Y,
            style,
            logger=getattr(fig, "logger", None),
        )
        return (X, Y, np.ma.masked_invalid(Z)), style

    # Already-gridded inputs should pass straight through.
    if x.ndim == 2 and y.ndim == 2 and z.ndim == 2 and x.shape == y.shape == z.shape:
        style = prepare_hpd_contour_style(
            z,
            x,
            y,
            style,
            logger=getattr(fig, "logger", None),
        )
        return (x, y, np.ma.masked_invalid(z)), style

    if x.ndim == 1 and y.ndim == 1 and z.ndim == 2:
        if z.shape == (y.size, x.size):
            style = prepare_hpd_contour_style(
                z,
                x,
                y,
                style,
                logger=getattr(fig, "logger", None),
            )
            return (x, y, np.ma.masked_invalid(z)), style
        if z.shape == (x.size, y.size):
            style = prepare_hpd_contour_style(
                z.T,
                x,
                y,
                style,
                logger=getattr(fig, "logger", None),
            )
            return (x, y, np.ma.masked_invalid(z.T)), style
        raise ValueError(
            f"{method_key} expects Z to have shape (len(y), len(x)) or the transpose when X/Y are 1D"
        )

    if interp_cfg is None:
        grid = _reconstruct_grid_from_flat_regular(x, y, z)
        if grid is not None:
            X, Y, Z = grid
            style = prepare_hpd_contour_style(
                Z,
                X,
                Y,
                style,
                logger=getattr(fig, "logger", None),
            )
            return (X, Y, np.ma.masked_invalid(Z)), style
        raise ValueError(
            f"{method_key} requires gridded X/Y/Z inputs or style.interp.method: natural_neighbor"
        )

    backend_name = str(interp_cfg.get("method", "natural_neighbor")).strip()
    # A NaN z here is a sample that is not there -- an empty profile cell --
    # so it is dropped rather than propagated; `nan_policy: strict` restores
    # the masking.
    nan_policy = str(interp_cfg.get("nan_policy", "ignore"))
    diagnostics = bool(interp_cfg.get("diagnostics", False))
    backend_options = drawing_backend_options(interp_cfg.get("backend_options", None))
    X, Y = _build_contour_query_grid(ax, x, y, interp_cfg=interp_cfg, logger=getattr(fig, "logger", None))
    try:
        backend = resolve_backend(backend_name)
    except Exception as exc:
        raise ValueError(f"Unsupported contour interpolation backend: {backend_name!r}") from exc
    Z = backend(
        x,
        y,
        z,
        X,
        Y,
        nan_policy=nan_policy,
        diagnostics=diagnostics,
        backend_options=backend_options,
    )
    log_backend_diagnostics(getattr(fig, "logger", None), getattr(backend, "last_diagnostics", None))
    Z = np.asarray(Z, dtype=float)

    if not np.isfinite(Z).any():
        if getattr(fig, "logger", None):
            fig.logger.warning(
                f"natural_neighbor returned only NaNs for layer '{getattr(fig, 'name', '<noname>')}'"
            )
        return None, style

    style = prepare_hpd_contour_style(
        Z,
        X,
        Y,
        style,
        logger=getattr(fig, "logger", None),
    )
    return (X, Y, np.ma.masked_invalid(Z)), style


def _prepare_jpcontour_style(
    fig,
    method_key: str,
    style: dict,
    coor: dict,
    df,
    layer_name: str = "",
    coord_keys: tuple[str, ...] | None = None,
    required_keys: tuple[str, ...] = (),
    include_diagnostics: bool = False,
):
    """Prepare scattered jpcontour/jpcontourf/jpfield kwargs and map style.interp."""
    call_style = dict(style)
    interp_cfg = call_style.pop("interp", None)
    interp_cfg = dict(interp_cfg) if isinstance(interp_cfg, dict) else None
    if interp_cfg is not None:
        call_style.setdefault("interp_method", interp_cfg.get("method", "natural_neighbor"))
        for key in ("bin", "nx", "ny", "xlim", "ylim", "nan_policy", "backend_options"):
            if key in interp_cfg and key not in call_style:
                call_style[key] = interp_cfg[key]
        if include_diagnostics and "diagnostics" in interp_cfg and "diagnostics" not in call_style:
            call_style["diagnostics"] = bool(interp_cfg.get("diagnostics", False))
    if method_key in {"jpcontour", "jpcontourf", "jpfield"}:
        call_style["_logger"] = getattr(fig, "logger", None)

    coords = {}
    items = coor.items() if coord_keys is None else ((kk, coor[kk]) for kk in coord_keys if kk in coor)
    for kk, vv in items:
        if isinstance(vv, dict) and "expr" in vv:
            if df is None:
                raise ValueError(
                    f"Layer '{layer_name}' defines expression-based "
                    f"coordinate for '{kk}' but has no data source."
                )
            coords[kk] = fig._eval_series(df, vv)
        else:
            coords[kk] = vv

    for kk in required_keys:
        if kk not in coords:
            required_list = ", ".join(required_keys) if required_keys else "required coordinates"
            raise ValueError(f"{method_key} layer must define coordinates: {{{required_list}}}")

    call_style.update(coords)
    return call_style


def load_layer_data(fig, layer):
    """Load this layer's tables, with a scope for anything ``to_df`` publishes.

    Scratch tables belong to the layer that built them: the scope is what
    ``to_ds`` clears, and it also releases them when a layer forgets to.
    """
    pre = fig.preprocessor
    if pre is None:
        return _load_layer_data(fig, layer)
    pre.begin_table_scope()
    try:
        return _load_layer_data(fig, layer)
    finally:
        pre.end_table_scope()


def _load_layer_data(fig, layer):
    lyinfo = layer.get("data", False)
    lycomb = _normalize_layer_combine(layer.get("combine", "concat"))
    share_name = layer.get("share_data")
    layer_demand = None
    if fig.preprocessor is not None:
        try:
            layer_demand = fig.preprocessor.layer_demand_columns(layer)
            if getattr(fig, '_web_rect', False):
                from ..web_style import web_grid_columns

                layer_demand = [*layer_demand, *web_grid_columns(layer)]
        except Exception:
            layer_demand = None

    if fig.preprocessor is not None and share_name:
        try:
            named = fig.preprocessor.load_named_layer(share_name, layer, demand_columns=layer_demand)
            if named is not None:
                fig.logger.debug(f"Loaded share_data '{share_name}' from named cache.")
                return named, None
        except Exception as e:
            fig.logger.debug(f"Named share_data cache load failed: {e}")

    if lyinfo:
        if lycomb == "concat":
            dts = []
            cache_keys = []
            for ds in lyinfo:
                if not isinstance(ds, dict):
                    continue
                if "generate" in ds:
                    dt = generate_dataframe(ds.get("generate"))
                    dt = load_bool_df(fig, dt, ds.get("transform", None))
                    dts.append(dt)
                    # Generated data are deliberately not a cache source.
                    cache_keys.append(None)
                    continue
                src = ds.get("source")
                use_cache = bool(ds.get("cache", True))
                fig.logger.debug("Loading layer data source -> {}".format(src))
                if src and fig.context:
                    if fig.preprocessor is not None:
                        dt, cache_key, _ = fig.preprocessor.run_pipeline(
                            source=src,
                            transform=ds.get("transform", None),
                            combine="concat",
                            use_cache=use_cache,
                            demand_columns=layer_demand,
                        )
                        if dt is not None:
                            dts.append(dt)
                            cache_keys.append(cache_key if isinstance(cache_key, str) and use_cache else None)
                    else:
                        if isinstance(src, (list, tuple)):
                            fig.logger.debug("loading datasets in list mode")
                            dsrc = []
                            for srcitem in src:
                                fig.logger.debug("loading layer data source item -> {}".format(srcitem))
                                dt = deepcopy(fig.context.get(srcitem))
                                dsrc.append(dt)
                            dfsrcs = pd.concat(dsrc, ignore_index=False)
                            dt = load_bool_df(fig, dfsrcs, ds.get("transform", None))
                            dts.append(dt)
                        elif fig.context.get(src) is not None:
                            dt = deepcopy(fig.context.get(src))
                            dt = load_bool_df(fig, dt, ds.get("transform", None))
                            dts.append(dt)
                else:
                    fig.logger.error("DataSet -> {} not specified".format(src))
            if len(dts) == 0:
                return None, None
            combined = fig._concat_loaded_data(dts, layer_name=str(layer.get("name", "") or ""))
            cache_ref = None
            if len(dts) == 1 and combined is dts[0] and len(cache_keys) == 1:
                cache_ref = cache_keys[0]
            return combined, cache_ref
        elif lycomb == "separate":
            dts = {}
            for index, ds in enumerate(lyinfo):
                if not isinstance(ds, dict):
                    continue
                key = _data_block_key(ds, index)
                if key in dts:
                    raise ValueError(
                        f"Layer '{layer.get('name', '')}' has duplicate separate data label/key {key!r}"
                    )
                if "generate" in ds:
                    dt = generate_dataframe(ds.get("generate"))
                    dt = load_bool_df(fig, dt, ds.get("transform", None))
                    if dt is not None:
                        dts[key] = dt
                    continue
                src = ds.get("source")
                use_cache = bool(ds.get("cache", True))
                fig.logger.debug("Loading layer data source -> {}".format(src))
                if src and fig.context:
                    if fig.preprocessor is not None:
                        dt, _, _ = fig.preprocessor.run_pipeline(
                            source=src,
                            transform=ds.get("transform", None),
                            combine="concat",
                            use_cache=use_cache,
                            demand_columns=layer_demand,
                        )
                    else:
                        if fig.context.get(src) is None:
                            dt = None
                        else:
                            dt = deepcopy(fig.context.get(src))
                            dt = load_bool_df(fig, dt, ds.get("transform", None))
                    if dt is not None:
                        dts[key] = dt
                else:
                    fig.logger.error("DataSet -> {} not specified".format(src))
            if len(dts) == 0:
                return None, None
            return dts, None
        else:
            raise ValueError(
                f"Layer '{layer.get('name', '')}' combine must be 'concat' or 'separate', got {lycomb!r}"
            )
    return None, None


def load_bool_df(fig, df, transform):
    if fig.preprocessor is not None:
        return fig.preprocessor.apply_runtime_transforms(df, transform)
    if transform is None:
        return df
    elif not isinstance(transform, list):
        fig.logger.error(f"illegal transform format, list type needed -> {transform!r}")
        return df
    else:
        for trans in transform:
            fig.logger.debug("Applying the transform ... ")
            if "filter" in trans.keys():
                fig.logger.debug("Before filtering -> {}".format(df.shape))
                df = filter_df(df, trans["filter"], fig.logger)
                fig.logger.debug("After filtering -> {}".format(df.shape))
            elif "profile" in trans.keys():
                df = profiling(df, trans["profile"], fig.logger)
                fig.logger.debug("After profiling -> {}".format(df.shape))
            elif "sortby" in trans.keys():
                df = sort_by(df, trans["sortby"], fig.logger)
                fig.logger.debug("After sortby -> {}".format(df.shape))
            elif "add_column" in trans.keys():
                df = add_column(df, trans["add_column"], fig.logger)
                fig.logger.debug("After Add-column -> {}".format(df.shape))
            elif "to_csv" in trans.keys():
                _save_dataframe_csv(fig, df, trans.get("to_csv"))

        return df


def load_layer_runtime_data(fig, layer_info, *, observe: bool = True):
    if layer_info.get("data_loaded", False):
        return layer_info.get("data")
    layer = layer_info.get("layer_spec", {})
    loaded = load_layer_data(fig, layer)
    cache_ref = None
    if isinstance(loaded, tuple) and len(loaded) == 2:
        data, cache_ref = loaded
    else:
        data = loaded
    # Materialize once for both the observation and the artist. A LazyFrame
    # has no length, so observing it directly reports a spurious empty layer.
    collector = getattr(fig, "health_observations", None)
    if observe and collector is not None and data is not None and not isinstance(data, (pd.DataFrame, dict)):
        if fig._is_polars_frame(data):
            data = fig._ensure_pandas_data(data, reason="render:observation")
    layer_info["data"] = data
    layer_info["data_loaded"] = True
    layer_info["share_cache_ref"] = cache_ref
    fig._store_share_data_if_needed(layer, data, cache_ref=cache_ref)
    # Post-transform observation for --report / render health.
    # Colorbar prescan also loads layers then releases them; pass observe=False
    # there so the main render loop does not append a second LayerObservation.
    if (
        observe
        and collector is not None
        and data is not None
        and not isinstance(data, dict)
    ):
        try:
            from ..render_health import observe_layer_dataframe

            frame_cfg = {}
            raw_frame = getattr(fig, "frame", None)
            if isinstance(raw_frame, dict):
                frame_cfg = raw_frame
            elif hasattr(raw_frame, "__dict__"):
                # Figure may hold frame as object; best-effort mapping
                frame_cfg = getattr(raw_frame, "_cfg", None) or {}
            # Prefer YAML frame block if attached during setup
            yaml_frame = layer_info.get("frame_cfg")
            if isinstance(yaml_frame, dict):
                frame_cfg = yaml_frame
            fig_frame = getattr(fig, "_yaml_frame", None)
            if isinstance(fig_frame, dict):
                frame_cfg = fig_frame
            obs = observe_layer_dataframe(
                figure=str(getattr(fig, "name", "") or "figure"),
                layer=layer if isinstance(layer, dict) else layer_info,
                df=data,
                frame_cfg=frame_cfg if isinstance(frame_cfg, dict) else {},
                source=str(
                    (layer.get("data") or [{}])[0].get("source", "")
                    if isinstance(layer, dict) and isinstance(layer.get("data"), list) and layer.get("data")
                    else ""
                ),
                notes=["figure render path"],
            )
            obs.allow_empty = getattr(fig, '_web_rect', False) and layer_info.get('method') == 'hist'
            collector.append(obs)
        except Exception as exc:
            try:
                fig.logger.debug(f"health observation skipped: {exc}")
            except Exception:
                pass
    return data


def release_layer_runtime_data(fig, layer_info, consume_sources: bool = True):
    # Drop references eagerly, including those used by the colorbar prepass.
    # A full cyclic GC scans the entire plotting process. Reserve that cost for
    # large frames, as in data_loader_runtime, and let Python collect small cycles.
    shape = getattr(layer_info.get("data"), "shape", ())
    large = bool(shape and isinstance(shape[0], (int, np.integer)) and shape[0] >= 100_000)
    layer_info["data"] = None
    layer_info["data_loaded"] = False

    if consume_sources:
        share_name = layer_info.get("share_name")
        if share_name and fig.context is not None and fig.context.remaining_uses(share_name) <= 0:
            fig.context.invalidate(share_name)

        if fig.context is not None:
            for ref in layer_info.get("source_refs", []):
                remain = fig.context.consume(ref)
                if remain > 0 and fig.preprocessor is not None:
                    try:
                        if fig.preprocessor.should_release_between_uses(ref):
                            fig.context.invalidate(ref)
                    except Exception as e:
                        fig.logger.debug(f"transient source release failed for '{ref}': {e}")
    if large:
        gc.collect()


def render_layer(fig, ax, layer_info):
    """Render one layer on the given axes using METHOD_DISPATCH."""
    try:
        fig.logger.debug(f"Drawing layer -> {layer_info['name']}")
    except Exception:
        pass
    method_key = str(layer_info.get("method", "scatter")).lower()
    if method_key == "dynesty_runplot":
        df = fig._ensure_pandas_data(
            layer_info["data"],
            reason=f"render:{layer_info.get('name', '')}",
        )
        style = dict(fig.style.get(method_key, {}))
        if layer_info.get("style", {}) is not None:
            style.update(layer_info.get("style", {}))
        return render_dynesty_runplot(fig, df, style)

    # ``combine: separate`` preserves each block as a frame keyed by its
    # label/source/generated index.  Draw each frame independently so line
    # endpoints from different generated curves can never be joined by a
    # concat.  Re-entering with a single DataFrame shares the ordinary method
    # adapters, coordinate handling, clipping, and colorbar logic.
    raw_data = layer_info.get("data")
    if isinstance(raw_data, dict) and method_key != "hist":
        if method_key not in SEPARATE_DATA_METHODS:
            raise ValueError(
                f"Layer '{layer_info.get('name', '')}' uses combine: separate with "
                f"method {method_key!r}; use concat for methods that calculate over one table"
            )
        options = separate_block_options(layer_info.get("layer_spec") or {})
        rendered = []
        for key, block_data in raw_data.items():
            option = options.get(key, {})
            child = dict(layer_info)
            child_style = dict(layer_info.get("style") or {})
            child_style.update(option.get("style") or {})
            label = option.get("label")
            if label:
                child_style["label"] = label
            child["style"] = child_style
            child["data"] = block_data
            child["series_key"] = f"{layer_info['name']}:{key}"
            rendered.append(render_layer(fig, ax, child))
        return rendered

    axes_type = getattr(ax, "_type", "any")

    method, warn = resolve_callable(ax, method_key, axes_type=axes_type, strict=True)
    if warn and fig.logger:
        try:
            fig.logger.warning(warn)
        except Exception:
            pass

    style = dict(fig.style.get(method_key, {}))
    if not style:
        try:
            style = dict(fig.style.get(getattr(method, "__name__", ""), {}))
        except Exception:
            pass
    if layer_info.get("style", {}) is not None:
        style.update(layer_info.get("style", {}))
    layer_clip_path = _layer_clip_path_from_style(ax, style)

    cb_name = layer_info.get("colorbar", "axc")

    if getattr(ax, "_type", None) == "tri":
        df = fig._ensure_pandas_data(layer_info["data"], reason=f"render:{layer_info.get('name', '')}")
        coor = layer_info.get("coor", {})
        try:
            style = collect_and_attach_colorbar(fig, style, coor, method_key, df, cb_name=cb_name)
            fig.logger.debug("Successful loading colorbar style")
        except Exception as _e:
            if fig.logger:
                fig.logger.debug(f"colorbar lazy-attach failed: {_e}")
        requiredlbr = {"left", "right", "bottom"}
        requiredxy = {"x", "y"}
        if not ((requiredlbr <= set(coor.keys())) or (requiredxy <= set(coor.keys()))):
            raise ValueError("Ternary layer must define coordinates: {left, right, bottom} or {x, y} with exprs.")
        for kk, vv in coor.items():
            style[kk] = fig._eval_series(df, vv)
        if method_key in _GRID_TABLE_METHODS:
            style["__df__"] = df
        if method_key in {"jpcontour", "jpcontourf", "jpfield"}:
            jp_kwargs = _prepare_jpcontour_style(
                fig,
                method_key,
                style,
                coor,
                df,
                layer_name=str(layer_info.get("name", "")),
                coord_keys=None,
                required_keys=("z",),
                include_diagnostics=method_key in {"jpcontour", "jpcontourf"},
            )
            return _call_with_layer_clip(ax, layer_clip_path, method, **jp_kwargs)
        return _call_with_layer_clip(ax, layer_clip_path, method, **style)

    elif getattr(ax, "_type", None) == "rect":
        df = fig._ensure_pandas_data(layer_info["data"], reason=f"render:{layer_info.get('name', '')}")
        coor = layer_info.get("coor", {})
        try:
            style = collect_and_attach_colorbar(fig, style, coor, method_key, df, cb_name=cb_name)
            fig.logger.debug("Successful loading colorbar style")
        except Exception as _e:
            if fig.logger:
                fig.logger.debug(f"colorbar lazy-attach failed: {_e}")

        if method_key == "hist":
            style.pop("interp", None)
            if isinstance(df, dict):
                if "label" not in style.keys():
                    style["label"] = []
                for kk, vv in coor.items():
                    style[kk] = []
                for dn, ddf in df.items():
                    style["label"].append(dn)
                    for kk, vv in coor.items():
                        style[kk].append(fig._eval_series(ddf, vv))
            else:
                for kk, vv in coor.items():
                    style[kk] = fig._eval_series(df, vv)

            if getattr(fig, '_web_rect', False):
                from .web_rect_runtime import draw_web_mark

                return draw_web_mark(fig, ax, layer_info, method, style, df, layer_clip_path)
            return _call_with_layer_clip(ax, layer_clip_path, method, **style)
        if method_key in {"jpcontour", "jpcontourf", "jpfield"}:
            jp_kwargs = _prepare_jpcontour_style(
                fig,
                method_key,
                style,
                coor,
                df,
                layer_name=str(layer_info.get("name", "")),
                coord_keys=("x", "y", "z"),
                required_keys=("x", "y", "z"),
                include_diagnostics=method_key in {"jpcontour", "jpcontourf"},
            )
            return _call_with_layer_clip(ax, layer_clip_path, method, **jp_kwargs)
        if method_key in {"contour", "contourf"}:
            contour_coor = {}
            for kk in ("x", "y", "z"):
                if kk not in coor:
                    raise ValueError(
                        f"Rectangular {method_key} layer must define coordinates: {{x, y, z}}"
                    )
                vv = coor[kk]
                if isinstance(vv, dict) and "expr" in vv:
                    if df is None:
                        raise ValueError(
                            f"Layer '{layer_info.get('name', '')}' defines expression-based "
                            f"coordinate for '{kk}' but has no data source."
                        )
                    contour_coor[kk] = fig._eval_series(df, vv)
                else:
                    contour_coor[kk] = vv

            contour_args, style = _prepare_contour_args(fig, ax.ax if hasattr(ax, "ax") else ax, method_key, style, contour_coor, df=df)
            if contour_args is None:
                return []
            return _call_with_layer_clip(ax, layer_clip_path, method, *contour_args, **style)
        else:
            # Ask the method what it needs.  Hard-coding {x, y} here made every
            # method with another coordinate pack unreachable -- fill_between
            # (x/y1/y2) and stairs (x_lo/x_hi/y) among them -- however correctly
            # their contracts were declared.
            from ..method_contracts import missing_coordinates

            absent = missing_coordinates(method_key, coor)
            if absent:
                raise ValueError(
                    f"Layer method '{method_key}' needs coordinates: "
                    f"{', '.join(absent)} (got: {', '.join(sorted(coor.keys())) or 'none'})."
                )

            for kk, vv in coor.items():
                if isinstance(vv, dict) and "expr" in vv:
                    if df is None:
                        raise ValueError(
                            f"Layer '{layer_info.get('name', '')}' defines expression-based "
                            f"coordinate for '{kk}' but has no data source."
                        )
                    style[kk] = fig._eval_series(df, vv)
                else:
                    style[kk] = vv
            if method_key in _GRID_TABLE_METHODS:
                style["__df__"] = df
            style.pop("interp", None)
            if getattr(fig, '_web_rect', False):
                from ..web_style import WEB_MARK_METHODS
                from .web_rect_runtime import draw_web_mark

                if method_key in WEB_MARK_METHODS:
                    return draw_web_mark(fig, ax, layer_info, method, style, df, layer_clip_path)
            return _call_with_layer_clip(ax, layer_clip_path, method, **style)

    else:
        raise ValueError(f"Axes '{ax}' has unknown _type='{getattr(ax, '_type', None)}'.")

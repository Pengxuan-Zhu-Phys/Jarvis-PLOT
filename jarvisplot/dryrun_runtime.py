#!/usr/bin/env python3

"""Load config + data + transforms without drawing (agent dryrun / doctor).

Builds a row ledger and coordinate samples so :mod:`render_health` can emit
``JP-VIZ-*`` findings. Deliberately avoids importing matplotlib.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .diagnostics import DiagnosticBag
from .dataset_types import is_in_memory_type
from .pie_contract import has_pie_layer, load_pie_slices, pie_input
from .render_health import (
    LayerObservation,
    TransformStepObs,
    evaluate_health,
    observe_layer_dataframe,
    report_to_dict,
)
from .utils.pathing import resolve_project_path

__all__ = ["dryrun_config", "dryrun_file"]


def dryrun_file(
    path: str,
    *,
    with_data: bool = False,
    out_dir: str | None = None,
) -> tuple[dict[str, Any], DiagnosticBag]:
    import yaml

    resolved = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isfile(resolved):
        bag = DiagnosticBag()
        bag.error(
            "JP-YML-000",
            "$",
            f"config file not found: {resolved}",
        )
        return {"file": resolved, "ok": False}, bag
    with open(resolved, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    report, bag = dryrun_config(
        config,
        base_dir=os.path.dirname(resolved),
        with_data=with_data,
        out_dir=out_dir,
        config_path=resolved,
    )
    report["file"] = resolved
    return report, bag


def dryrun_config(
    config: Any,
    *,
    base_dir: str | None = None,
    with_data: bool = False,
    out_dir: str | None = None,
    config_path: str | None = None,
) -> tuple[dict[str, Any], DiagnosticBag]:
    """Hold the default twin cache's lease until all exports finish."""
    from .cache_registry import CacheRegistry

    lease = None
    warning = None
    registry = CacheRegistry()
    workdir = Path(base_dir or ".").expanduser().resolve()
    try:
        if with_data and out_dir is None and isinstance(config, dict):
            try:
                registry.policy()
            except (OSError, ValueError) as exc:
                bag = DiagnosticBag()
                bag.error("JP-CACHE-001", "$.output", str(exc))
                return {"ok": False, "layers": [], "coverage": "failed"}, bag
            try:
                registry.maintain()
            except (OSError, ValueError) as exc:
                warning = f"Cache maintenance failed: {exc}"
            # Never export into a managed cache without protecting its lifetime.
            try:
                lease = registry.lease(workdir, blocking=False)
            except OSError as exc:
                bag = DiagnosticBag()
                bag.error("JP-CACHE-001", "$.output", f"Cannot lock plot cache: {exc}; retry after other tasks finish and check registry access")
                return {"ok": False, "layers": [], "coverage": "failed"}, bag
            try:
                registry.register(workdir, components=("agent_twins",), config_path=config_path)
            except (OSError, ValueError) as exc:
                warning = f"Failed registering plot cache: {exc}"
        report, bag = _dryrun_config(config, base_dir=base_dir, with_data=with_data, out_dir=out_dir)
        if warning:
            bag.warning("JP-VIZ-000", "$.output", warning)
        return report, bag
    finally:
        if lease is not None:
            try:
                registry.register(workdir, components=("agent_twins",), config_path=config_path)
            except (OSError, ValueError):
                pass
            finally:
                lease.close()
            try:
                registry.maintain()
            except (OSError, ValueError):
                pass


def _dryrun_config(
    config: Any,
    *,
    base_dir: str | None = None,
    with_data: bool = False,
    out_dir: str | None = None,
) -> tuple[dict[str, Any], DiagnosticBag]:
    bag = DiagnosticBag()
    if not isinstance(config, dict):
        bag.error("JP-YML-003", "$", f"config root must be a mapping, got {type(config).__name__}")
        return {"ok": False, "layers": [], "datasets": {}, "coverage": "failed"}, bag

    # Expand type: macros in-memory (same engine as render) so dryrun/doctor are
    # full coverage, not "structure ok / transforms skipped".
    from copy import deepcopy

    from .Figure.figure_types import expand_typed_figures

    work = deepcopy(config)
    expanded_names: list[str] = []
    try:
        expanded_names = expand_typed_figures(work, raise_on_error=True)
    except Exception as exc:
        bag.error(
            "JP-VIZ-000",
            "$.Figures",
            f"type: expansion failed: {exc}",
            suggestion=(
                "Fix type macro fields (x/y/z/weight/data) or run "
                "`jplot config expand <yaml> --diff` to inspect the expanded layers."
            ),
        )
        return {
            "ok": False,
            "layers": [],
            "datasets": {},
            "coverage": "failed",
            "type_expanded": [],
        }, bag

    from .core_assets import load_interpolators
    try:
        load_interpolators(work, yaml_dir=base_dir)
    except Exception as exc:
        bag.error("JP-VIZ-003", "$.Functions", f"could not load Functions: {exc}")
    figures = [fig for fig in work.get('Figures') or () if isinstance(fig, dict) and fig.get('enable', True)]
    if figures and all(has_pie_layer(fig) for fig in figures):
        datasets_meta, frames = {}, {}
    else:
        datasets_meta, frames = _load_datasets(work, base_dir=base_dir, bag=bag)
    forest_layouts = []
    observations: list[LayerObservation] = []
    twins: dict[str, Any] = {}
    dataset_heavy = {name: meta.get("heavy_skipped", []) for name, meta in datasets_meta.items()}
    heavy_skipped = [f"DataSet/{name}:{step}" for name, steps in dataset_heavy.items() for step in steps]
    # share_data names that were not materialised because their producer
    # transform is heavy and skipped in dryrun.
    incomplete_sources: set[str] = set()
    from .web_style import is_web_rect_style, web_layer_visible

    twin_root = None
    if with_data:
        twin_root = Path(
            out_dir
            or os.path.join(base_dir or ".", ".cache", "agent_twins")
        )
        twin_root.mkdir(parents=True, exist_ok=True)

    for figure_index, figure in enumerate(work.get("Figures") or ()):
        if not isinstance(figure, dict):
            continue
        fig_name = str(figure.get("name") or f"figure_{figure_index}")
        if figure.get('enable', True) is False:
            continue
        if has_pie_layer(figure):
            path = f'$.Figures[{figure_index}]'
            try:
                spec = pie_input(figure, work)
            except ValueError as exc:
                bag.error('JP-PIE-001', path, str(exc))
                continue
            try:
                root = resolve_project_path((work.get('project') or {}).get('workdir') or '.', base_dir)
                load_pie_slices(spec, base_dir=root)
            except ValueError as exc:
                bag.error('JP-PIE-002', path, str(exc))
            continue
        if figure.get('type') == 'forest':
            sources = [figure['data'], *[figure[key] for key in ('points', 'intervals') if figure.get(key)]]
            if any(dataset_heavy.get(s) for s in sources):
                forest_layouts.append({'figure': fig_name, 'status': 'partial_renderable', 'note': 'Input has skipped heavy transforms; solve occurs during native render.'})
                continue
            try:
                from .forest_contract import solve_forest
                forest_layouts.append(solve_forest(figure, frames))
            except (ValueError, TypeError, KeyError) as exc:
                bag.error('JP-FOR-002', f'$.Figures[{figure_index}]', str(exc), suggestion='Fix the named row/field or enlarge the physical row band; see jplot man forest.')
            continue
        if "type" in figure:
            # Unknown type left unexpanded → hard error (not silent skip).
            bag.error(
                "JP-VIZ-000",
                f"$.Figures[{figure_index}]",
                f"figure {fig_name!r} still has type: {figure.get('type')!r} after expansion",
                suggestion="Use a known type (jplot cap types) or write layers: by hand.",
            )
            continue
        frame = figure.get("frame") if isinstance(figure.get("frame"), dict) else {}
        web_rect = is_web_rect_style(figure.get('style'))
        for layer_index, layer in enumerate(figure.get("layers") or ()):
            if not isinstance(layer, dict) or (web_rect and not web_layer_visible(layer)):
                continue
            obs, twin_meta, skipped = _observe_layer(
                figure_name=fig_name,
                layer=layer,
                layer_index=layer_index,
                frames=frames,
                frame_cfg=frame,
                bag=bag,
                with_data=with_data,
                twin_root=twin_root,
                incomplete_sources=incomplete_sources,
                source_heavy=dataset_heavy,
                web_interaction=web_rect and (work.get('output') or {}).get('interaction', False),
            )
            if skipped:
                for step_name in skipped:
                    heavy_skipped.append(f"{fig_name}/{obs.layer if obs else layer_index}:{step_name}")
                share = layer.get("share_data")
                if isinstance(share, str) and share.strip():
                    incomplete_sources.add(share.strip())
            if obs is not None:
                obs.allow_empty = web_rect and layer.get('method') == 'hist'
                observations.append(obs)
            if twin_meta:
                twins[f"{fig_name}/{obs.layer if obs else layer_index}"] = twin_meta

        # When heavy transforms are skipped, layer coords are often mesh columns
        # (x,y after density) that do not exist on the raw source — so JP-VIZ-002
        # never fires on the product default type: path. Check frame lims against
        # pre-transform input axes (type stash or profile/density transform x/y).
        # Only on heavy-skip figures: full-coverage layers already get JP-VIZ via
        # evaluate_health on post-transform observations.
        fig_heavy = any(h.startswith(f"{fig_name}/") for h in heavy_skipped)
        if fig_heavy:
            _pretransform_lim_check(
                figure=figure,
                figure_index=figure_index,
                fig_name=fig_name,
                frames=frames,
                bag=bag,
            )

    evaluate_health(observations, bag=bag)
    # Tri-state ok + coverage (partial ≠ failed).
    if not bag.ok:
        verdict_ok: bool | None = False
        coverage = "failed"
        status = "failed"
    elif heavy_skipped:
        # Incomplete dryrun ledger ≠ config failure. Config is expected to render.
        verdict_ok = None
        coverage = "partial"
        status = "partial_renderable"
        bag.info(
            "JP-VIZ-010",
            "$.Figures",
            f"dryrun skipped {len(heavy_skipped)} heavy transform step(s); "
            "layer ledgers for heavy transforms are incomplete "
            "(status=partial_renderable — config is OK to render)",
            suggestion=(
                "Not a failed config. Doctor/dryrun never re-run heavy "
                "transforms — that is only `jplot <file>`. "
                "Proceed to render or agent_output; do not rewrite YAML solely "
                "because coverage is partial."
            ),
            context={
                "heavy_skipped": heavy_skipped[:20],
                "renderable": True,
                "status": "partial_renderable",
            },
        )
    else:
        verdict_ok = True
        coverage = "full"
        status = "ok"

    report = report_to_dict(
        observations, diagnostics=bag, datasets=datasets_meta, twins=twins
    )
    report["type_expanded"] = list(expanded_names)
    report['forests'] = forest_layouts
    report["heavy_skipped"] = list(heavy_skipped)
    report["ok"] = verdict_ok
    report["coverage"] = coverage
    report["status"] = status
    report["renderable"] = status in {"ok", "partial_renderable"}
    if status == "partial_renderable":
        report["status_note"] = (
            "heavy transforms not simulated in doctor/dryrun (by design); "
            "YAML structure/columns were checked — run `jplot <file>` to execute."
        )
    return report, bag


def _load_datasets(
    config: dict[str, Any],
    *,
    base_dir: str | None,
    bag: DiagnosticBag,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (metadata, name->dataframe)."""
    import pandas as pd

    from .data_access import detect_type, load_dataframe
    from .generated_data import generate_dataframe

    meta: dict[str, Any] = {}
    frames: dict[str, Any] = {}
    from .forest_contract import plan_forest_sources, load_forest_tables
    from .web_style import web_id_columns
    forest_plan = plan_forest_sources(config)
    web_ids = web_id_columns(config)
    forest_frames = {}
    forest_heavy = {}
    if forest_plan:
        try:
            forest_frames = load_forest_tables(config, base_dir=base_dir, light_only=True, skipped=forest_heavy)
        except Exception as exc:
            bag.error('JP-FOR-002', '$.DataSet', f'forest input load failed: {exc}')
    for index, entry in enumerate(config.get("DataSet") or ()):
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name in forest_plan:
            if name in forest_frames:
                df = forest_frames[name]
                frames[name] = df
                meta[name] = {'path': entry.get('path'), 'rows': len(df), 'columns': list(df.columns), 'heavy_skipped': forest_heavy.get(name, [])}
            continue
        if str(entry.get("type") or "").strip().lower() == "generated":
            try:
                df = generate_dataframe(entry.get("generate"))
                _heavy = []
                ds_transform = entry.get("transform")
                if isinstance(ds_transform, list) and ds_transform:
                    df, _steps, _heavy = _apply_simple_transforms(df, ds_transform)
                frames[name] = df
                meta[name] = {
                    "path": None,
                    "type": "generated",
                    "rows": int(len(df)),
                    "columns": [str(c) for c in df.columns],
                    "heavy_skipped": _heavy,
                }
            except Exception as exc:
                bag.error(
                    "JP-DAT-006",
                    f"$.DataSet[{index}].generate",
                    f"could not generate dataset {name!r}: {exc}",
                )
                meta[name] = {"path": None, "type": "generated", "rows": None, "error": str(exc)}
            continue
        if is_in_memory_type(entry.get("type")):
            # Declared empty on purpose; there is no file to open and no rows
            # to count until a transform fills it.
            meta[name] = {"path": None, "rows": 0, "in_memory": True}
            continue
        raw_path = entry.get("path")
        paths = raw_path if isinstance(raw_path, list) else [raw_path]
        if not paths or not all(isinstance(path, str) for path in paths):
            bag.error("JP-DAT-004", f"$.DataSet[{index}].path", f"dataset {name!r} needs a path or path list")
            continue
        resolved = [resolve_project_path(path, base_dir) for path in paths]
        missing = [path for path in resolved if not path.exists()]
        if missing:
            bag.error("JP-DAT-004", f"$.DataSet[{index}].path", f"data file not found: {missing[0]}")
            meta[name] = {"path": str(missing[0]), "rows": None, "error": "missing"}
            continue
        kind = str(entry.get("type") or detect_type(str(resolved[0]), "auto"))
        display_path = str(resolved[0]) if len(resolved) == 1 else [str(path) for path in resolved]
        if len(resolved) > 1 and kind != "csv":
            bag.error("JP-DAT-006", f"$.DataSet[{index}].path", "DataSet.path lists currently require type: csv")
            continue
        try:
            if kind == "hdf5":
                import logging
                from .data_loader import DataSet
                loader = DataSet()
                loader.logger = logging.getLogger("jarvisplot.dryrun.data")
                spec = dict(entry)
                spec.pop("transform", None)
                loader.setinfo(spec, rootpath=base_dir, eager=True)
                df = loader.get_data()
            elif kind == 'csv' and name in web_ids:
                tables = [pd.read_csv(path, dtype=dict.fromkeys(web_ids[name], str)) for path in resolved]
                df = pd.concat(tables, ignore_index=True, sort=False) if len(tables) > 1 else tables[0]
            else:
                tables = [load_dataframe(str(path), kind=kind) for path in resolved]
                df = pd.concat(tables, ignore_index=True, sort=False) if len(tables) > 1 else tables[0]
            # dataset-level transform (simple steps only)
            _heavy = []
            ds_transform = entry.get("transform")
            if isinstance(ds_transform, list) and ds_transform:
                df, _steps, _heavy = _apply_simple_transforms(df, ds_transform)
            rows = int(len(df))
            frames[name] = df
            meta[name] = {
                "path": display_path,
                "type": kind,
                "rows": rows,
                "columns": [str(c) for c in df.columns],
                "heavy_skipped": _heavy,
            }
        except Exception as exc:
            bag.warning(
                "JP-COL-900",
                f"$.DataSet[{index}]",
                f"could not load dataset {name!r}: {exc}",
            )
            meta[name] = {"path": display_path, "rows": None, "error": str(exc)}
    return meta, frames


def _pretransform_lim_check(
    *,
    figure: dict[str, Any],
    figure_index: int,
    fig_name: str,
    frames: dict[str, Any],
    bag: DiagnosticBag,
) -> None:
    """JP-VIZ-002 on input axes when heavy transforms leave dryrun blind.

    Uses type-expand stash (``agent_output._digest_axes``) or the first heavy
    step's ``coordinates.x/y`` / top-level x/y against ``frame.ax`` lims.
    Marked ``basis: pre-transform`` so agents know this is not post-mesh.
    """
    frame = figure.get("frame") if isinstance(figure.get("frame"), dict) else {}
    ax = frame.get("ax") if isinstance(frame.get("ax"), dict) else {}
    xlim = ax.get("xlim")
    ylim = ax.get("ylim")
    if not (isinstance(xlim, (list, tuple)) and len(xlim) == 2):
        return
    if not (isinstance(ylim, (list, tuple)) and len(ylim) == 2):
        return

    source, x_expr, y_expr = _figure_input_xy(figure)
    if not source or not x_expr or not y_expr:
        return
    df = frames.get(source)
    if df is None:
        return
    try:
        from .utils.expression import eval_dataframe_expression

        xv = eval_dataframe_expression(df, x_expr)
        yv = eval_dataframe_expression(df, y_expr)
        import numpy as np

        x = np.asarray(xv, dtype=float).reshape(-1)
        y = np.asarray(yv, dtype=float).reshape(-1)
        n = min(x.size, y.size)
        if n <= 0:
            return
        x, y = x[:n], y[:n]
        finite = np.isfinite(x) & np.isfinite(y)
        if not finite.any():
            return
        xf, yf = x[finite], y[finite]
        xmin, xmax = float(xf.min()), float(xf.max())
        ymin, ymax = float(yf.min()), float(yf.max())
    except Exception:
        return

    x0, x1 = float(xlim[0]), float(xlim[1])
    y0, y1 = float(ylim[0]), float(ylim[1])
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    path = f"$.Figures[{figure_index}]"
    fully_out = xmax < x0 or xmin > x1 or ymax < y0 or ymin > y1
    if fully_out:
        bag.error(
            "JP-VIZ-002",
            path,
            f"figure {fig_name!r}: pre-transform data bbox lies entirely outside "
            f"frame.ax lim (data=[{xmin:.4g},{xmax:.4g}]×[{ymin:.4g},{ymax:.4g}], "
            f"lim=[{x0:.4g},{x1:.4g}]×[{y0:.4g},{y1:.4g}]; basis=pre-transform)",
            suggestion=(
                "Widen frame.ax.xlim/ylim (or type x/y lim). Checked on raw source "
                "columns because dryrun skipped heavy transforms."
            ),
            context={
                "figure": fig_name,
                "basis": "pre-transform",
                "clip_fraction_est": 1.0,
                "x_expr": x_expr,
                "y_expr": y_expr,
            },
        )
        return

    ox0, ox1 = max(xmin, x0), min(xmax, x1)
    oy0, oy1 = max(ymin, y0), min(ymax, y1)
    data_area = max(xmax - xmin, 0.0) * max(ymax - ymin, 0.0)
    overlap = max(ox1 - ox0, 0.0) * max(oy1 - oy0, 0.0)
    if data_area <= 0:
        return
    outside = 1.0 - (overlap / data_area)
    if outside >= 0.9:
        bag.error(
            "JP-VIZ-002",
            path,
            f"figure {fig_name!r}: ~{outside:.0%} of pre-transform data extent "
            f"is outside frame.ax lim (basis=pre-transform)",
            suggestion="Expand xlim/ylim so most of the source data is visible.",
            context={
                "figure": fig_name,
                "basis": "pre-transform",
                "clip_fraction_est": outside,
            },
        )
    elif outside >= 0.5:
        bag.warning(
            "JP-VIZ-002",
            path,
            f"figure {fig_name!r}: ~{outside:.0%} of pre-transform data extent "
            f"is outside frame.ax lim (basis=pre-transform)",
            suggestion="Consider expanding xlim/ylim; more than half the source extent is clipped.",
            context={
                "figure": fig_name,
                "basis": "pre-transform",
                "clip_fraction_est": outside,
            },
        )


def _figure_input_xy(figure: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    """Return (source_name, x_expr, y_expr) for pre-transform checks."""

    def _expr(field: Any) -> str | None:
        if field is None:
            return None
        if isinstance(field, Mapping):
            e = field.get("expr", field.get("name"))
            return str(e) if e is not None else None
        return str(field)

    ao = figure.get("agent_output") if isinstance(figure.get("agent_output"), Mapping) else {}
    stash = ao.get("_digest_axes") if isinstance(ao, Mapping) else None
    if isinstance(stash, Mapping):
        src = stash.get("data")
        if isinstance(src, list):
            src = src[0] if src else None
        if isinstance(src, str) and src.strip():
            xe, ye = _expr(stash.get("x")), _expr(stash.get("y"))
            if xe and ye:
                return src.strip(), xe, ye

    # Expanded type figures keep layers with heavy transforms on the raw source.
    for layer in figure.get("layers") or ():
        if not isinstance(layer, Mapping):
            continue
        for block in layer.get("data") or ():
            if not isinstance(block, Mapping):
                continue
            src = block.get("source")
            if isinstance(src, list):
                src = src[0] if src else None
            if not isinstance(src, str) or not src.strip():
                continue
            for step in block.get("transform") or ():
                if not isinstance(step, Mapping):
                    continue
                for heavy in ("profile", "posterior_density", "make_density_core"):
                    if heavy not in step:
                        continue
                    cfg = step.get(heavy)
                    if not isinstance(cfg, Mapping):
                        continue
                    # top-level x/y or coordinates.x/y
                    xe = _expr(cfg.get("x"))
                    ye = _expr(cfg.get("y"))
                    coords = cfg.get("coordinates") if isinstance(cfg.get("coordinates"), Mapping) else {}
                    if xe is None:
                        xe = _expr(coords.get("x"))
                    if ye is None:
                        ye = _expr(coords.get("y"))
                    if xe and ye:
                        return src.strip(), xe, ye
    return None, None, None


def _observe_layer(
    *,
    figure_name: str,
    layer: dict[str, Any],
    layer_index: int,
    frames: dict[str, Any],
    frame_cfg: dict[str, Any],
    bag: DiagnosticBag,
    with_data: bool = False,
    twin_root: Path | None = None,
    incomplete_sources: set[str] | None = None,
    source_heavy: Mapping[str, list[str]] | None = None,
    web_interaction: bool = False,
) -> tuple[LayerObservation | None, dict[str, Any] | None, list[str]]:
    """Return ``(obs, twin_meta, heavy_step_names_skipped)``.

    Check phase never re-runs heavy profile/density/interp — only light steps.
    Execute once via ``jplot <yaml>``.
    """
    layer_name = str(layer.get("name") or f"layer_{layer_index}")
    method = str(layer.get("method") or "")
    incomplete_sources = incomplete_sources or set()
    data_blocks = layer.get("data") or []
    if not isinstance(data_blocks, list) or not data_blocks:
        if layer.get("coordinates"):
            import pandas as pd
            obs = observe_layer_dataframe(figure=figure_name, layer=layer, df=pd.DataFrame(),
                                          frame_cfg=frame_cfg, source="<literal>")
            return obs, None, []
        return (
            LayerObservation(
                figure=figure_name,
                layer=layer_name,
                method=method,
                n_points=0,
                notes=["no data blocks"],
            ),
            None,
            [],
        )

    import pandas as pd

    from .generated_data import generate_dataframe

    block_frames: list[Any] = []
    source_labels: list[str] = []
    steps: list[TransformStepObs] = []
    heavy_skipped: list[str] = []
    notes: list[str] = []
    incomplete_source_seen = False

    for block_index, block in enumerate(data_blocks):
        if not isinstance(block, dict):
            continue
        source = block.get("source")
        block_df = None
        block_source = ""

        if "generate" in block:
            try:
                block_df = generate_dataframe(block.get("generate"))
                block_source = "<generated>"
            except Exception as exc:
                bag.error(
                    "JP-DAT-006",
                    f"$.Figures[{figure_name}].layers[{layer_index}].data[{block_index}].generate",
                    f"could not generate layer data block {block_index}: {exc}",
                )
                continue
        else:
            source_names = source if isinstance(source, list) else [source]
            source_names = [name for name in source_names if isinstance(name, str) and name]
            for name in source_names:
                heavy_skipped.extend((source_heavy or {}).get(name, []))
            available = [frames[name] for name in source_names if name in frames]
            missing = [name for name in source_names if name not in frames]
            if missing:
                upstream_incomplete = any(name in incomplete_sources for name in missing)
                incomplete_source_seen = incomplete_source_seen or upstream_incomplete
                note = f"data[{block_index}] source(s) not loaded: {', '.join(missing)}"
                if upstream_incomplete:
                    note += " (upstream heavy transform skipped in dryrun)"
                notes.append(note)
            if not available:
                continue
            block_df = (
                available[0]
                if len(available) == 1
                else pd.concat(available, ignore_index=False, sort=False)
            )
            block_source = ",".join(source_names)

        transform = block.get("transform")
        if isinstance(transform, list) and transform:
            try:
                block_df, block_steps, block_heavy = _apply_simple_transforms(
                    block_df, transform
                )
            except Exception as exc:
                bag.error(
                    "JP-DAT-006",
                    f"$.Figures[{figure_name}].layers[{layer_index}].data[{block_index}].transform",
                    f"could not apply layer data transform: {exc}",
                )
                continue
            steps.extend(block_steps)
            heavy_skipped.extend(block_heavy)

        block_frames.append(block_df)
        source_labels.append(block_source)

    if not block_frames:
        return (
            LayerObservation(
                figure=figure_name,
                layer=layer_name,
                method=method,
                source=", ".join(source_labels),
                n_points=0,
                notes=notes or ["no loadable data blocks"],
                incomplete=incomplete_source_seen or bool(heavy_skipped),
            ),
            None,
            heavy_skipped,
        )

    df = (
        block_frames[0]
        if len(block_frames) == 1
        else pd.concat(block_frames, ignore_index=False, sort=False)
    )
    source = ", ".join(source_labels)
    if len(block_frames) > 1:
        notes.append(f"dryrun checked {len(block_frames)} data blocks")
    if heavy_skipped:
        notes.append("heavy transform skipped in dryrun")

    # After light-only steps, share_data may still be useful for multi-source
    # layers that do not depend on heavy producers.
    share = layer.get("share_data")
    if (
        isinstance(share, str)
        and share.strip()
        and not heavy_skipped
        and df is not None
    ):
        frames[share.strip()] = df

    twin_path = None
    twin_meta = None
    if with_data and twin_root is not None:
        twin_cols = _twin_columns(df, layer)
        if twin_cols:
            n_est = 0
            try:
                n_est = int(len(df))
            except Exception:
                n_est = 0
            twin_path, twin_meta = _write_twin(
                twin_root, figure_name, layer_name, twin_cols, n_points=n_est
            )

    incomplete = bool(heavy_skipped) or incomplete_source_seen
    coordinates = layer.get('coordinates') or {}
    if web_interaction and not incomplete and 'id' in coordinates:
        from .Figure.web_interaction import validate_mark_ids
        from .web_style import WEB_MARK_METHODS

        if method in WEB_MARK_METHODS:
            try:
                separate = layer.get('combine') in ('separate', 'seperate')
                for table in block_frames if separate else [df]:
                    ids = _eval_axis(table, coordinates, 'id') if isinstance(coordinates['id'], Mapping) else coordinates['id']
                    validate_mark_ids(ids, len(table), layer_name, layer.get('axes'))
            except ValueError as exc:
                bag.error('JP-WEB-001', f'$.Figures[{figure_name}].layers[{layer_index}].coordinates.id', str(exc))
    obs = observe_layer_dataframe(
        figure=figure_name,
        layer=layer,
        df=df,
        frame_cfg=frame_cfg,
        source=str(source),
        steps=steps,
        incomplete=incomplete,
        notes=notes,
        twin_path=twin_path,
    )
    # Coordinates often name columns produced by a skipped heavy step; zero
    # finite points then means incomplete, not empty data.
    if heavy_skipped and obs.n_points <= 0:
        obs.incomplete = True
    return obs, twin_meta, heavy_skipped


def _twin_columns(df, layer: Mapping[str, Any]) -> dict[str, Any]:
    coords = layer.get("coordinates") if isinstance(layer.get("coordinates"), dict) else {}
    out: dict[str, Any] = {}
    for name in ("x", "y", "z", "c", "left", "right", "bottom"):
        arr = _eval_axis(df, coords, name)
        if arr is not None:
            out[name] = arr
    return out


def _apply_simple_transforms(
    df,
    transform: Sequence[Mapping[str, Any]],
) -> tuple[Any, list[TransformStepObs], list[str]]:
    """Light transforms only — shared with preprocessor_runtime.apply_light_transforms."""
    from .Figure.preprocessor_runtime import apply_light_transforms

    work, raw_steps, heavy_skipped = apply_light_transforms(
        df, transform, logger=None
    )
    steps = [
        TransformStepObs(
            name=str(s.get("name") or "unknown"),
            detail=str(s.get("detail") or ""),
            rows_in=int(s.get("rows_in") or 0),
            rows_out=int(s.get("rows_out") or 0),
        )
        for s in raw_steps
    ]
    return work, steps, heavy_skipped


def _eval_axis(df, coordinates: Mapping[str, Any], name: str):
    from .utils.expression import eval_dataframe_expression

    if name not in coordinates:
        return None
    spec = coordinates[name]
    expr = spec.get("expr") if isinstance(spec, Mapping) else spec
    if expr is None:
        return None
    try:
        return eval_dataframe_expression(df, expr)
    except Exception:
        return None


def _eval_xy(df, coordinates: Mapping[str, Any]):
    x = _eval_axis(df, coordinates, "x")
    y = _eval_axis(df, coordinates, "y")
    if x is None and "left" in coordinates:
        x = _eval_axis(df, coordinates, "left")
    if y is None and "right" in coordinates:
        y = _eval_axis(df, coordinates, "right")
    return x, y


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _write_twin(
    twin_root: Path,
    figure: str,
    layer: str,
    columns: dict[str, Any],
    *,
    n_points: int,
) -> tuple[str, dict[str, Any]]:
    import numpy as np
    import pandas as pd

    safe_fig = "".join(c if c.isalnum() or c in "-_" else "_" for c in figure)
    safe_ly = "".join(c if c.isalnum() or c in "-_" else "_" for c in layer)
    # Prefer parquet when an engine is available; else CSV (still a numeric twin).
    base = twin_root / f"{safe_fig}__{safe_ly}"
    lengths = [np.asarray(v).reshape(-1).size for v in columns.values()]
    n = min(lengths) if lengths else 0
    frame = {k: np.asarray(v).reshape(-1)[:n] for k, v in columns.items()}
    df = pd.DataFrame(frame)
    fmt = "parquet"
    path = base.with_suffix(".parquet")
    try:
        df.to_parquet(path, index=False)
    except Exception:
        fmt = "csv"
        path = base.with_suffix(".csv")
        df.to_csv(path, index=False)
    meta = {
        "path": str(path),
        "format": fmt,
        "figure": figure,
        "layer": layer,
        "rows": int(n),
        "n_points": int(n_points),
        "columns": list(frame.keys()),
    }
    return str(path), meta

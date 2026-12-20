#!/usr/bin/env python3

"""Config validation that runs without rendering.

Two hard constraints:

- **No matplotlib.** internal configuration validation must answer before any renderer is
  imported, otherwise a ten-figure config still takes ten rounds to converge.
- **Never raise on the first problem.** Every check appends to a
  :class:`~jarvisplot.diagnostics.DiagnosticBag` and keeps walking, so one run
  reports everything a caller has to fix.

Ownership split, so one problem never produces two diagnostics:

===========================  ==========================================
the schema catalog owns      shape -- vocabulary, types, enums, required
this module owns             everything a schema cannot see: the
                             filesystem, name uniqueness, cross-block
                             references, and keys the runtime silently
                             ignores
===========================  ==========================================
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any

import yaml

from .diagnostics import Diagnostic, DiagnosticBag, Fix, did_you_mean, join_path
from .schema_catalog import config_validator, ignored_properties
from .schema_diagnostics import diagnostics_for_errors
from .utils.pathing import resolve_project_path

__all__ = [
    "FIGURE_SCHEMA",
    "LAYER_SCHEMA",
    "validate_config",
    "validate_file",
]

FIGURE_SCHEMA = "https://jarvis-plot.org/schema/v2/core/figure.json"
LAYER_SCHEMA = "https://jarvis-plot.org/schema/v2/core/layer.json"


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #


def validate_file(
    path: str,
    *,
    check_columns: bool = True,
) -> tuple[dict[str, Any] | None, DiagnosticBag]:
    """Load and validate one YAML config.

    Returns the parsed config (``None`` when it could not be parsed) alongside
    every diagnostic found. A parse failure short-circuits: there is nothing
    downstream to inspect.
    """
    bag = DiagnosticBag()
    resolved = os.path.abspath(os.path.expanduser(str(path)))

    if not os.path.exists(resolved):
        bag.error(
            "JP-YML-000",
            "$",
            f"config file not found: {resolved}",
            suggestion="Check the path; jplot resolves it relative to the current directory.",
        )
        return None, bag

    try:
        with open(resolved, "r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        bag.add(_yaml_parse_diagnostic(exc))
        return None, bag
    except OSError as exc:
        bag.error("JP-YML-000", "$", f"could not read config: {exc}")
        return None, bag

    validate_config(
        config,
        base_dir=os.path.dirname(resolved),
        bag=bag,
        check_columns=check_columns,
    )
    return config, bag


def validate_config(
    config: Any,
    *,
    base_dir: str | None = None,
    bag: DiagnosticBag | None = None,
    check_columns: bool = True,
) -> DiagnosticBag:
    """Validate an already-parsed config mapping.

    ``check_columns=False`` keeps the pass free of any file read at all, for
    callers that only want the shape verdict.
    """
    bag = bag if bag is not None else DiagnosticBag()

    if config is None:
        bag.error(
            "JP-YML-002",
            "$",
            "config is empty",
            suggestion="A config needs at least DataSet and Figures.",
            example="DataSet: []\nFigures:\n  - name: f1\n    layers: []",
        )
        return bag

    if not isinstance(config, dict):
        bag.error(
            "JP-YML-003",
            "$",
            f"config root must be a mapping, got {type(config).__name__}",
            suggestion="The top level of a jplot config is key: value pairs, not a list or scalar.",
        )
        return bag

    _check_schema(config, bag)
    resolved_paths = _check_dataset_files(config, base_dir, bag)
    _check_unique_names(config, bag)
    _check_layer_sources(config, set(resolved_paths) | _collect_shared_names(config), bag)
    _check_layer_keys(config, bag)
    _check_method_contracts(config, bag)
    styles = _check_style_axes(config, bag)
    _check_corrplot_contracts(config, bag)
    _check_forest_contracts(config, bag, base_dir=base_dir)
    _check_pie_contracts(config, bag, styles)
    _check_legend_contracts(config, bag, base_dir=base_dir)
    _check_ignored_keys(config, bag)
    if check_columns:
        _check_columns_exist(config, resolved_paths, bag, base_dir)
    return bag


def _check_forest_contracts(config, bag, *, base_dir=None):
    from .forest_contract import appearance
    names = {e.get('name') for e in config.get('DataSet', []) if isinstance(e, dict)}
    for index, figure in enumerate(config.get('Figures', [])):
        if not isinstance(figure, dict) or figure.get('type') != 'forest' or figure.get('enable', True) is False:
            continue
        path = join_path('Figures', index)
        for key in ('data', 'points', 'intervals'):
            if key in figure and isinstance(figure[key], str) and figure[key] not in names:
                bag.error('JP-FOR-001', join_path(path, key), f"unknown DataSet {figure[key]!r}", suggestion='Use a declared DataSet.name.')
        try:
            appearance(figure)
        except (ValueError, TypeError, KeyError) as exc:
            bag.error('JP-FOR-001', path, str(exc), suggestion='Use jplot man forest --json for the native format and appearance contract.')


def _check_pie_contracts(config, bag, styles):
    from .pie_contract import has_pie_layer, pie_input

    for index, figure in enumerate(config.get('Figures') or ()):
        if has_pie_layer(figure) and figure.get('enable', True):
            try:
                pie_input(figure, config, styles=styles)
            except ValueError as exc:
                bag.error('JP-PIE-001', join_path('Figures', index), str(exc))


def _check_legend_contracts(config: dict[str, Any], bag: DiagnosticBag, *, base_dir=None) -> None:
    from .web_style import WEB_RIGHT_AXIS, is_web_rect_style, web_layer_visible
    """Resolve declarative legend references without importing Matplotlib."""
    from .legend_cards import (
        merge_axes_legend, resolve_axes_legend, style_legend_defaults,
        effective_axes_legend, LayerLegendError, LegendConfigError,
    )
    from .pie_contract import has_pie_layer

    for fi, figure in enumerate(config.get("Figures") or []):
        if not isinstance(figure, dict):
            continue
        if figure.get('type') == 'forest' or has_pie_layer(figure):
            # These legends derive their entries from the input rows at render time.
            continue
        layers = figure.get("layers") or []
        frame = figure.get("frame") or {}
        if not isinstance(layers, list) or not isinstance(frame, dict):
            continue
        web_rect = is_web_rect_style(figure.get('style'))
        defaults = style_legend_defaults(figure.get("style"))
        layer_axes = {layer.get("axes") for layer in layers if isinstance(layer, dict)
                      and (not web_rect or web_layer_visible(layer))
                      and isinstance(layer.get("axes"), str)}
        if WEB_RIGHT_AXIS in frame:
            layer_axes.discard(WEB_RIGHT_AXIS)
        for axes in sorted(set(defaults) | set(frame) | layer_axes):
            accepted = ('ax', WEB_RIGHT_AXIS) if axes == 'ax' and WEB_RIGHT_AXIS in frame else (axes,)
            indexed_layers = [(index, layer) for index, layer in enumerate(layers)
                              if isinstance(layer, dict) and (not web_rect or web_layer_visible(layer))
                              and layer.get("axes") in accepted]
            axes_layers = [layer for _, layer in indexed_layers]
            settings = frame.get(axes)
            legend = defaults.get(axes, False)
            disabled = False
            if isinstance(settings, dict) and "legend" in settings:
                legend = merge_axes_legend(legend, settings["legend"])
                disabled = settings["legend"] is False or (
                    isinstance(settings["legend"], dict) and settings["legend"].get("enabled") is False)
            legend = effective_axes_legend(legend, axes_layers, explicitly_disabled=disabled)
            path = join_path("Figures", fi, "frame", axes, "legend")
            try:
                resolve_axes_legend(legend, axes_layers, base_dir=base_dir)
            except ValueError as exc:
                code = "JP-LEG-001" if isinstance(exc, LegendConfigError) else (
                    "JP-LEG-005" if isinstance(exc, LayerLegendError) else "JP-LEG-003")
                if isinstance(exc, LayerLegendError) and exc.layer_index is not None:
                    path = join_path("Figures", fi, "layers", indexed_layers[exc.layer_index][0], "legend")
                elif isinstance(exc, LayerLegendError) and "order" in str(exc):
                    path = join_path(path, "order")
                bag.error(code, path, str(exc), suggestion="Check the card and item overrides using jplot man legend --json.")
                continue


def _yaml_parse_diagnostic(exc: yaml.YAMLError) -> Diagnostic:
    mark = getattr(exc, "problem_mark", None)
    where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
    problem = getattr(exc, "problem", None) or str(exc)
    return Diagnostic(
        code="JP-YML-001",
        level="error",
        path="$",
        message=f"YAML could not be parsed{where}: {problem}",
        suggestion=(
            "Fix the YAML syntax first; nothing else can be checked until the file parses. "
            "Most often this is inconsistent indentation or a missing quote."
        ),
    )


# --------------------------------------------------------------------------- #
# Shape: delegated to the schema catalog
# --------------------------------------------------------------------------- #


def _check_schema(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """The closed-vocabulary pass: every unknown key becomes a did-you-mean."""
    bag.extend(diagnostics_for_errors(config_validator().iter_errors(config)))


# --------------------------------------------------------------------------- #
# Filesystem
# --------------------------------------------------------------------------- #


def _check_dataset_files(
    config: dict[str, Any],
    base_dir: str | None,
    bag: DiagnosticBag,
) -> dict[str, str]:
    """Resolve every declared data path.

    Returns ``dataset name -> first readable path``, which is what the column
    probe needs next. Names with no readable file are still present (mapped to
    ``""``) so an unrelated source typo is not misreported as a missing dataset.
    """
    readable: dict[str, str] = {}
    for index, entry in enumerate(config.get("DataSet") or ()):
        if not isinstance(entry, dict):
            continue

        name = entry.get("name")
        key = name.strip() if isinstance(name, str) and name.strip() else None
        if key is not None:
            readable.setdefault(key, "")

        if str(entry.get("type", "")).lower() == "hdf5":
            from .data_loader_hdf5 import RenameConflict, validate_rename_targets

            try:
                validate_rename_targets(entry.get("columns"))
            except RenameConflict as exc:
                bag.error("JP-DAT-006", join_path("DataSet", index, "columns", "rename"), str(exc),
                          suggestion="Choose a distinct target for each HDF5 source.")

        raw = entry.get("path")
        if raw is None:
            continue
        sources = raw if isinstance(raw, list) else [raw]
        for offset, source in enumerate(sources):
            if not isinstance(source, str):
                continue
            resolved = resolve_project_path(source, base_dir)
            if resolved.exists():
                if key is not None and not readable[key]:
                    readable[key] = str(resolved)
                continue
            where = join_path("DataSet", index, "path")
            if isinstance(raw, list):
                where = join_path(where, offset)
            bag.error(
                "JP-DAT-004",
                where,
                f"data file not found: {resolved}",
                suggestion=(
                    "Paths resolve relative to the config file's directory "
                    "(or use the &JP/ prefix for bundled resource paths)."
                ),
                context={"declared": source, "resolved": str(resolved)},
            )
    return readable


# --------------------------------------------------------------------------- #
# Name uniqueness
# --------------------------------------------------------------------------- #


def _check_style_axes(config: dict[str, Any], bag: DiagnosticBag) -> dict:
    from .core_assets import load_styles
    from .utils.pathing import resolve_project_path
    from .Figure.style_runtime import normalize_style_tokens, resolve_style_bundle_payload
    from .pie_contract import has_pie_layer, is_pie_style, pie_style_tokens
    from .web_style import WEB_FAMILIES, validate_web_figure

    styles = load_styles(lambda path: str(resolve_project_path(path)))
    for index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict) or figure.get("enable", True) is False:
            continue
        if figure.get("type") and not {'web_layout', 'web_vertical_fit', 'web_preset'} & figure.keys():
            continue
        has_pie = has_pie_layer(figure)
        tokens = (pie_style_tokens(figure) if has_pie else
                  normalize_style_tokens(figure.get('style', ['a4paper_2x1', 'rect'])))
        try:
            if not has_pie and is_pie_style(tokens):
                raise ValueError(f'style {tokens!r} requires method: pie')
            family, variant, bundle = resolve_style_bundle_payload(styles, tokens)
            output = config.get('output')
            validate_web_figure(figure, family, variant,
                                interaction=isinstance(output, dict) and output.get('interaction', False))
            frame = bundle.get("Frame") or {}
            custom = figure.get("frame") or {}
            axes = set(frame) | set(custom)
            if not axes:
                raise ValueError("style card defines no axes")
            for layer in figure.get("layers") or ():
                if isinstance(layer, dict) and layer.get("axes") and layer["axes"] not in axes:
                    raise ValueError(f"layer {layer.get('name')!r} requests missing axes {layer['axes']!r}")
                if family in WEB_FAMILIES and isinstance(layer, dict) and 'colorbar' in layer:
                    colorbar = layer['colorbar']
                    declared = set(frame.get('axes', {})) | set(custom.get('axes', {}))
                    if colorbar not in declared or not str(colorbar).startswith('axc') or colorbar == 'axcorr':
                        raise ValueError(f"layer {layer.get('name')!r} requests missing colorbar axes {colorbar!r}")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            field = next((key for key in ('web_vertical_fit', 'web_layout', 'web_preset') if key in str(exc)), 'style')
            bag.error("JP-VIZ-000", f"$.Figures[{index}].{field}", f"invalid style/axes: {exc}",
                      suggestion="Choose a style card with the layer's axes; see jplot cap styles --json.")
    return styles


def _check_unique_names(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """Names are addresses. A duplicate silently redirects or overwrites."""
    _report_duplicates(
        config.get("DataSet") or (),
        "DataSet",
        "JP-DAT-005",
        "Dataset names are how layers address data; make them unique.",
        bag,
    )
    _report_duplicates(
        config.get("Figures") or (),
        "Figures",
        "JP-FIG-003",
        "Figure names become output filenames; a later figure overwrites the earlier one.",
        bag,
    )


def _report_duplicates(
    entries: Any,
    container: str,
    code: str,
    suggestion: str,
    bag: DiagnosticBag,
) -> None:
    seen: dict[str, int] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if name in seen:
            bag.error(
                code,
                join_path(container, index, "name"),
                f"duplicate name {name!r} (also at {container}[{seen[name]}])",
                suggestion=suggestion,
            )
        seen[name] = index


# --------------------------------------------------------------------------- #
# Cross-block references
# --------------------------------------------------------------------------- #


def _collect_shared_names(config: dict[str, Any]) -> set[str]:
    """Names published by ``layers[].share_data``, usable as a later ``source``.

    Collected across every figure without regard to order: enforcing
    produce-before-consume needs the usage plan (``Figure/data_pipelines.py``),
    and guessing here would only manufacture false positives.
    """
    names: set[str] = set()
    for figure in config.get("Figures") or ():
        if not isinstance(figure, dict):
            continue
        for layer in figure.get("layers") or ():
            if not isinstance(layer, dict):
                continue
            shared = layer.get("share_data")
            if isinstance(shared, str) and shared.strip():
                names.add(shared.strip())
            names.update(_to_df_names(layer))
    return names


def _to_df_names(layer: dict[str, Any]) -> set[str]:
    """Names a layer's ``to_df`` steps publish, usable as a later ``source``."""
    names: set[str] = set()
    for block in layer.get("data") or ():
        if not isinstance(block, dict):
            continue
        steps = block.get("transform")
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict) or "to_df" not in step:
                continue
            spec = step.get("to_df")
            name = spec.get("name") if isinstance(spec, dict) else spec
            if isinstance(name, str) and name.strip():
                names.add(name.strip())
    return names


def _check_layer_sources(
    config: dict[str, Any],
    known_sources: set[str],
    bag: DiagnosticBag,
) -> None:
    """Catch ``source: df_smaples`` before it becomes a render-time KeyError."""
    if not known_sources:
        return

    for figure_index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict) or "type" in figure:
            # A `type:` figure has not been through figure_types expansion yet,
            # and that expansion injects its own share_data names.
            continue
        for layer_index, layer in enumerate(figure.get("layers") or ()):
            if not isinstance(layer, dict):
                continue
            base = join_path("Figures", figure_index, "layers", layer_index)
            for block_index, block in enumerate(layer.get("data") or ()):
                if not isinstance(block, dict):
                    continue
                source = block.get("source")
                sources = source if isinstance(source, list) else [source]
                for offset, item in enumerate(sources):
                    if not isinstance(item, str) or item in known_sources:
                        continue
                    where = join_path(base, "data", block_index, "source")
                    if isinstance(source, list):
                        where = join_path(where, offset)
                    near = did_you_mean(item, known_sources)
                    hint = f" Did you mean {near[0]!r}?" if near else ""
                    bag.error(
                        "JP-REF-001",
                        where,
                        f"unknown dataset source {item!r}.{hint}",
                        suggestion=(
                            "data[].source must name a root DataSet entry, or a name "
                            "published by another layer's share_data or by a "
                            "transform's to_df step."
                        ),
                        context={
                            "available_sources": sorted(known_sources),
                            "did_you_mean": near,
                        },
                    )


# --------------------------------------------------------------------------- #
# Column existence
# --------------------------------------------------------------------------- #


def _check_columns_exist(
    config: dict[str, Any],
    resolved_paths: dict[str, str],
    bag: DiagnosticBag,
    base_dir: str | None = None,
) -> None:
    """Answer "does column 'aa' exist?" before the renderer raises `name 'aa' is not defined`.

    Header reads only -- no rows are materialized. The demand map comes from
    :func:`jarvisplot.column_demand.plan_source_demand`, which attributes columns
    to the source a layer actually names instead of the union used for pruning.
    """
    from .column_demand import expression_texts, plan_source_demand
    from .column_probe import probe_dataset_columns
    from .expr_names import expr_namespace_names

    # Names an expression calls or reaches into, which no data file has: the
    # YAML's own `Functions`, and a namespace such as Operas' `pdg` in
    # `pdg.alphaEM`.
    not_columns = expr_namespace_names(expression_texts(config)) | {
        str(entry["name"]).strip()
        for entry in config.get("Functions") or ()
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }

    entries = {
        str(entry["name"]).strip(): entry
        for entry in config.get("DataSet") or ()
        if isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"].strip()
    }
    demand = plan_source_demand(config)

    for name, entry in entries.items():
        wanted = demand.get(name)
        path = resolved_paths.get(name) or ""
        generated = str(entry.get("type", "")).strip().lower() == "generated"
        if wanted is None or (not path and not generated):
            continue
        candidates = wanted.missing_candidates - not_columns
        if not candidates:
            continue

        probe = probe_dataset_columns(entry, path)
        if isinstance(entry.get("path"), list):
            for raw in entry["path"]:
                extra = probe_dataset_columns(entry, str(resolve_project_path(raw, base_dir)))
                probe.names.update(extra.names)
        if probe.error:
            bag.warning(
                "JP-COL-900",
                join_path("DataSet", _index_of(config, name), "path"),
                f"column names could not be checked for {name!r}: {probe.error}",
                suggestion="Fix the file or pass --no-columns to skip the column check.",
            )
            continue
        if not probe.supported or not probe.names:
            continue

        missing = sorted(c for c in candidates if not probe.resolves(c))
        if not missing:
            continue

        available = sorted(probe.names)
        fallback = join_path("DataSet", _index_of(config, name), "name")
        for column in missing:
            near = did_you_mean(column, available)
            hint = f" Did you mean {near[0]!r}?" if near else ""
            origins = wanted.where(column)
            for where in origins or [fallback]:
                bag.error(
                    "JP-COL-001",
                    where,
                    f"dataset {name!r} has no column {column!r}.{hint}",
                    suggestion=(
                        "Run `jplot data describe <file>` for the real column names; "
                        "that is the only reliable source."
                    ),
                    fix=(
                        Fix(op="set_value", path=where, old=column, to=near[0], confidence="heuristic")
                        if near and len(origins) == 1
                        else None
                    ),
                    context={
                        "dataset": name,
                        "column": column,
                        "did_you_mean": near,
                        "available_columns": available[:60],
                        "available_count": len(available),
                    },
                )


def _index_of(config: dict[str, Any], name: str) -> int:
    for index, entry in enumerate(config.get("DataSet") or ()):
        if isinstance(entry, dict) and str(entry.get("name", "")).strip() == name:
            return index
    return 0


# --------------------------------------------------------------------------- #
# Layer keys the renderer needs
# --------------------------------------------------------------------------- #


def _check_layer_keys(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """Report what a layer lacks before the render does -- or does not.

    The schema keeps ``axes``, ``method`` and ``data`` optional, but without
    ``axes`` the figure stops ("asks for axes 'None'"), without ``data`` a layer
    with expression coordinates stops, and without ``method`` the layer is
    quietly drawn as ``scatter``.
    """
    for figure_index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict) or "type" in figure:
            continue
        for layer_index, layer in enumerate(figure.get("layers") or ()):
            if not isinstance(layer, dict):
                continue
            base = join_path("Figures", figure_index, "layers", layer_index)
            name = layer.get("name", layer_index)
            if not layer.get("axes"):
                bag.error(
                    "JP-LAY-001",
                    join_path(base, "axes"),
                    f"layer {name!r} has no axes",
                )
            if not layer.get("method"):
                bag.warning(
                    "JP-MTH-004",
                    join_path(base, "method"),
                    f"layer {name!r} has no method and is drawn as 'scatter'",
                )
            coordinates = layer.get("coordinates")
            reads_table = isinstance(coordinates, dict) and any(
                isinstance(spec, dict) and "expr" in spec for spec in coordinates.values()
            )
            if reads_table and not layer.get("data"):
                bag.error(
                    "JP-LAY-002",
                    join_path(base, "data"),
                    f"layer {name!r} has expression coordinates and no data",
                )


# --------------------------------------------------------------------------- #
# Method coordinate contracts (B5)
# --------------------------------------------------------------------------- #


def _check_method_contracts(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """Enforce layers[].method coordinate requirements before render."""
    from .Figure.method_registry import METHOD_DISPATCH, normalize_method_key
    from .diagnostics import did_you_mean
    from .method_contracts import contract_for, missing_coordinates

    for figure_index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict) or "type" in figure:
            continue
        for layer_index, layer in enumerate(figure.get("layers") or ()):
            if not isinstance(layer, dict):
                continue
            method = layer.get("method")
            if not isinstance(method, str) or not method.strip():
                continue
            key = normalize_method_key(method)
            base = join_path("Figures", figure_index, "layers", layer_index)
            if key not in METHOD_DISPATCH:
                near = did_you_mean(key, METHOD_DISPATCH)
                hint = f" Did you mean {near[0]!r}?" if near else ""
                bag.error(
                    "JP-MTH-001",
                    join_path(base, "method"),
                    f"unknown method {method!r}.{hint}",
                    context={
                        "method": method,
                        "did_you_mean": near,
                        "available_methods": sorted(METHOD_DISPATCH)[:40],
                    },
                )
                continue

            missing = missing_coordinates(key, layer.get("coordinates"))
            if not missing:
                continue
            contract = contract_for(key) or {}
            required = list(contract.get("required") or ())
            for axis in missing:
                bag.error(
                    "JP-MTH-002",
                    join_path(base, "coordinates"),
                    f"method={key!r} requires coordinates.{axis}",
                    context={
                        "method": key,
                        "missing": axis,
                        "required": required,
                        "optional": list(contract.get("optional") or ()),
                    },
                )


# --------------------------------------------------------------------------- #
# Type-first correlation cards
# --------------------------------------------------------------------------- #


def _check_corrplot_contracts(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """Validate the corrplot formals that the open delegated schema cannot see.

    ``Figures[].corrplot`` is intentionally delegated because it is lowered
    into a layer style.  That used to mean a misspelled option, or an option
    valid on the square card but not the diamond card, survived ``validate``.
    The card's small ``Options`` block is the source of truth shared with
    ``jplot cap styles``.
    """
    for figure_index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict) or figure.get("type") != "correlation_matrix":
            continue

        variant = _corrplot_variant(figure, figure_index, bag)
        if variant is None:
            continue
        options = _load_corrplot_options(variant)
        if not options:
            continue

        formals = figure.get("corrplot")
        if not isinstance(formals, dict):
            continue
        base = join_path("Figures", figure_index, "corrplot")
        allowed = set(options)
        for key, value in formals.items():
            path = join_path(base, key)
            spec = options.get(key)
            if spec is None:
                near = did_you_mean(str(key), allowed)
                hint = f" Did you mean {near[0]!r}?" if near else ""
                bag.error(
                    "JP-COR-001",
                    path,
                    f"corrplot option {key!r} is not supported by the "
                    f"[corrplot, {variant}] card.{hint}",
                    suggestion=(
                        "Use a key from `jplot cap styles --json` or "
                        "`jplot man corrplot --json`."
                    ),
                    context={"style": ["corrplot", variant], "allowed": sorted(allowed)},
                )
                continue

            _check_corrplot_option_value(value, spec, path, variant, bag)

        for key, spec in options.items():
            if not isinstance(spec, dict) or "requires" not in spec or key not in formals:
                continue
            requirements = spec.get("requires")
            if not isinstance(requirements, dict) or formals.get(key) in (None, False):
                continue
            for required_key, required_value in requirements.items():
                actual = formals.get(required_key)
                if actual is None:
                    required_spec = options.get(required_key)
                    if isinstance(required_spec, dict):
                        actual = required_spec.get("default")
                if (
                    actual is not None
                    and str(actual).strip().lower() != str(required_value).strip().lower()
                ):
                    bag.error(
                        "JP-COR-004",
                        join_path(base, key),
                        f"corrplot option {key!r} requires {required_key}: "
                        f"{required_value!r}; got {actual!r}",
                        suggestion=f"Set {required_key}: {required_value} or remove {key}.",
                        context={"requires": {required_key: required_value}, "actual": actual},
                    )


def _corrplot_variant(
    figure: dict[str, Any], figure_index: int, bag: DiagnosticBag
) -> str | None:
    """Return the selected corrplot card variant, including the type default."""
    raw = figure.get("style_card", figure.get("style"))
    if raw is None:
        return "matrix"
    tokens = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    tokens = [str(token).strip().lower() for token in tokens]
    expected = {("corrplot", "matrix"), ("corrplot", "diamond")}
    selected = tuple(tokens)
    if selected in expected:
        return selected[1]
    bag.error(
        "JP-COR-002",
        join_path("Figures", figure_index, "style"),
        "correlation_matrix must use the square default or exactly one "
        "corrplot card: [corrplot, matrix] or [corrplot, diamond]",
        suggestion="Omit style for the square card, or set style: [corrplot, diamond].",
        context={
            "received": raw,
            "allowed": [["corrplot", "matrix"], ["corrplot", "diamond"]],
        },
    )
    return None


def _load_corrplot_options(variant: str) -> dict[str, Any]:
    path = Path(__file__).with_name("cards") / "corrplot" / f"{variant}.json"
    try:
        with path.open(encoding="utf-8") as handle:
            card = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(card, dict):
        return {}
    options = card.get("Options")
    options = options if isinstance(options, dict) else {}
    # Options describes constrained values; Style.corrplot remains the
    # authoritative complete key vocabulary (colours, sizes and typography
    # are legal too, even when they do not need an enum).
    style = (card.get("Style") or {}).get("corrplot")
    merged = {
        str(key): (options.get(key) if key in options else {})
        for key in (style or {})
    }
    merged.update(options)
    return merged


def _check_corrplot_option_value(
    value: Any,
    spec: dict[str, Any],
    path: str,
    variant: str,
    bag: DiagnosticBag,
) -> None:
    values = spec.get("values")
    if isinstance(values, list):
        if value is False and spec.get("false_alias") in values:
            return
        folded = {str(item).lower(): item for item in values}
        if not isinstance(value, str) or value.lower() not in folded:
            bag.error(
                "JP-COR-003",
                path,
                f"corrplot option must be one of {values}; got {value!r}",
                suggestion=f"Choose a value from `jplot cap styles --json` for the {variant} card.",
                context={"style": ["corrplot", variant], "values": values},
            )
        return

    kind = str(spec.get("type", ""))
    boolean_value = isinstance(value, bool) or (
        isinstance(value, str)
        and value.lower() in {"true", "false", "yes", "no", "1", "0"}
    )
    integer_or_null = value is None or (
        isinstance(value, int) and not isinstance(value, bool)
    )
    list_of_strings = value is None or (
        isinstance(value, (list, tuple))
        and all(isinstance(item, str) for item in value)
    )
    valid = (
        (kind == "boolean" and boolean_value)
        or (kind == "integer_or_null" and integer_or_null)
        or (kind == "list_of_strings" and list_of_strings)
    )
    if kind == "list_of_strings" and isinstance(value, (list, tuple)) and not valid:
        bad = [item for item in value if not isinstance(item, str)]
        bag.error(
            "JP-COR-003",
            path,
            f"corrplot option expects a list of variable names; "
            f"{len(bad)} item(s) are not strings: {bad!r}",
            suggestion="Quote names that YAML would read as numbers or booleans.",
            context={"style": ["corrplot", variant], "expected": kind, "received": value},
        )
        return
    if kind and not valid:
        bag.error(
            "JP-COR-003",
            path,
            f"corrplot option expects {kind}; got {type(value).__name__}",
            suggestion="Use the type and default shown by `jplot cap styles --json`.",
            context={"style": ["corrplot", variant], "expected": kind, "received": value},
        )


# --------------------------------------------------------------------------- #
# Silently-ignored keys
# --------------------------------------------------------------------------- #


def _check_ignored_keys(config: dict[str, Any], bag: DiagnosticBag) -> None:
    """Report keys the runtime accepts into the dict but never reads.

    These are worse than errors: the figure still renders, just not the way the
    config says. The forwarding address comes from the schema's
    ``x-jarvis-ignored`` annotation, so that knowledge lives in exactly one place.

    Reported as warnings because they are already ignored today -- promoting them
    to errors would fail configs that have looked fine for months. G2/R3 upgrades
    them once V2 is allowed to break.
    """
    figure_ignored = ignored_properties(FIGURE_SCHEMA)
    coord_ignored = ignored_properties(LAYER_SCHEMA, "$defs", "coordinateSpec")

    for index, figure in enumerate(config.get("Figures") or ()):
        if not isinstance(figure, dict):
            continue
        figure_path = join_path("Figures", index)
        _report_ignored(figure, figure_path, figure_ignored, bag)

        for layer_index, layer in enumerate(figure.get("layers") or ()):
            if not isinstance(layer, dict):
                continue
            coordinates = layer.get("coordinates")
            if not isinstance(coordinates, dict):
                continue
            layer_path = join_path(figure_path, "layers", layer_index, "coordinates")
            for axis, spec in coordinates.items():
                if isinstance(spec, dict):
                    _report_ignored(spec, join_path(layer_path, axis), coord_ignored, bag)


def _report_ignored(
    node: dict[str, Any],
    path: str,
    ignored: dict[str, str],
    bag: DiagnosticBag,
) -> None:
    for key, belongs_to in ignored.items():
        if key not in node:
            continue
        bag.warning(
            "JP-OWN-001",
            join_path(path, key),
            f"{key!r} is accepted here but never read; it has no effect",
            suggestion=f"Move it to {belongs_to}.",
            context={"belongs_to": belongs_to},
        )

#!/usr/bin/env python3 

from __future__ import annotations
from typing import Optional, Dict
from .cli import CLI
from loguru import logger
import os, sys
from .config import ConfigLoader
from .data_loader import DataSet
from .core_assets import load_cmaps, load_interpolators, load_styles
from .Figure.data_pipelines import SharedContent, DataContext
from .cache_store import ProjectCache
from .pie_contract import has_pie_layer
from .Figure.preprocessor import DataPreprocessor
from .utils.pathing import resolve_project_path
from .core_runtime import (
    default_parse_data_output as runtime_default_parse_data_output,
    expand_figure_types as runtime_expand_figure_types,
    plan_dataset_required_columns as runtime_plan_dataset_required_columns,
    prebuild_correlations as runtime_prebuild_correlations,
    prepare_project_layout as runtime_prepare_project_layout,
    prepare_usage_plan as runtime_prepare_usage_plan,
    parse_hdf5_metadata_and_renew_yaml as runtime_parse_hdf5_metadata_and_renew_yaml,
)


# Loguru installs sink zero unless the host opted out of automatic setup.
_console_sink = None if os.getenv("LOGURU_AUTOINIT", "1").lower() in {
    "0", "false", "no", "off", "n", "f",
} else 0


def _close_console():
    global _console_sink
    if _console_sink is not None:
        try:
            logger.remove(_console_sink)
        except ValueError:
            pass  # The host may already have removed it.
        _console_sink = None


def _format_console_record(record):
    module = record["extra"].get("module", "No module")
    message = str(record["message"]).replace("{", "{{").replace("}", "}}").replace("<", "\\<")
    return f"\n\n<cyan>{module}</cyan> \n\t-> <green>{record['time']:MM-DD HH:mm:ss.SSS}</green> - [<level>{record['level']}</level>] >>> \n<level>{message}</level>\n"


class JarvisPLOT():
    def __init__(self, *, prog: str = "jplot", argv=None) -> None:
        self.yaml       =   ConfigLoader()
        self.style      =   {}
        self.cli        =   CLI(prog=prog)
        self.argv       =   argv
        self.compact_console = False
        self.logger     =   None
        self.dataset: list[DataSet] = []
        self.shared     =   None
        self.ctx        =   None
        self.workdir: Optional[str] = None
        self.cache: Optional[ProjectCache] = None
        self.dataset_registry: Dict[str, DataSet] = {}
        self.preprocessor: Optional[DataPreprocessor] = None

    def init(self):
        try:
            return self._init()
        finally:
            if self.cache is not None:
                self.cache.close()
            if self.compact_console and getattr(self, "_sink", None) == _console_sink:
                _close_console()

    def _init(self):
        if self.argv is None:
            self.args = self.cli.args.parse_args()
        else:
            self.args = self.cli.args.parse_args(self.argv)

        # Initialize logger early
        self.init_logger()

        if self._is_flowchart_command():
            self.render_flowchart()
            return

        load_cmaps(self.load_path, logger=self.logger)

        self.load_yaml()

        # sys.exit()
        if self.args.parse_data:
            if self.args.out is not None and self.args.inplace:
                self.logger.error("Conflicting arguments: --out and --inplace. Please choose only one.")
                sys.exit(2)
            if self.args.inplace:
                self.args.out = self.yaml.path
            elif self.args.out is None:
                # Never rewrite the input unless --inplace says so: the
                # parsed copy goes next to it.
                self.args.out = runtime_default_parse_data_output(self.yaml.path)
            runtime_parse_hdf5_metadata_and_renew_yaml(self)
            return
        else:
            runtime_expand_figure_types(self)
            runtime_prepare_project_layout(self)
            if getattr(self.args, "no_logo", False):
                self.logger.warning(
                    "--print: accepting all settings for final output (without the logo). "
                    "After all enabled figures are saved successfully, the cache entries "
                    f"used or created by this run will be deleted from {self.cache.root} "
                    "once all workdir readers finish. If rendering fails, no immediate cleanup "
                    "is requested; normal age and capacity limits still apply."
                )
            self.load_dataset(eager=False)
            if self.shared is None:
                self.shared = SharedContent(logger=self.logger)
            self.ctx = DataContext(self.shared)
            for dts in self.dataset:
                self.dataset_registry[dts.name] = dts
                self.ctx.register(
                    dts.name,
                    lambda _shared, _d=dts: _d.get_data(),
                    release_fn=dts.release,
                )

            # Register external functions (e.g. lazy-loaded interpolators) into the expression runtime.
            interpolators = load_interpolators(
                self.yaml.config,
                yaml_dir=self.yaml.dir,
                shared=self.shared,
                logger=self.logger,
            )
            signature = interpolators.cache_signature(self.cache) if interpolators else None
            for dts in self.dataset:
                dts.function_signature = signature
            self.preprocessor = DataPreprocessor(
                self.ctx,
                cache=self.cache,
                dataset_registry=self.dataset_registry,
                function_signature=signature,
                logger=self.logger,
                base_dir=self.workdir or self.yaml.dir,
            )
            # Style cards can supply the render layers, so load them before
            # planning columns, while every dataset is still lazy.
            self.style = load_styles(self.load_path, logger=self.logger, figures=self.yaml.config["Figures"])
            runtime_plan_dataset_required_columns(self)
            self.prebuild_profile_pipelines()
            runtime_prebuild_correlations(self)
            runtime_prepare_usage_plan(self)

            self.plot()

    def _is_flowchart_command(self) -> bool:
        command = getattr(self.args, "file", None)
        return isinstance(command, str) and command.strip().lower() == "flowchart"

    def render_flowchart(self) -> None:
        flowchart_file = getattr(self.args, "flowchart_file", None)
        if not flowchart_file:
            self.logger.error("No input flowchart JSON file specified. Usage: jplot flowchart path-to-flowchart.json")
            sys.exit(2)
        from .flowchart import render_flowchart_file

        try:
            render_flowchart_file(
                flowchart_file,
                output_path=getattr(self.args, "out", None),
                logger=self.logger,
            )
        except Exception as e:
            self.logger.error(f"Flowchart rendering failed: {e}")
            if getattr(self.args, "debug", False):
                import traceback

                self.logger.debug(traceback.format_exc())
            sys.exit(2)

    def prebuild_profile_pipelines(self):
        """Traverse figures once and prebuild profile pipelines."""
        if self.preprocessor is None:
            return
        try:
            stats = self.preprocessor.prebuild_profiles(self.yaml.config or {})
            self.logger.debug(
                "Prebuild profile pipelines finished -> tasks={tasks}, hits={hits}, miss={miss}".format(
                    tasks=stats.get("tasks", 0),
                    hits=stats.get("hits", 0),
                    miss=stats.get("miss", 0),
                )
            )
        except Exception as e:
            self.logger.warning(f"Prebuild profile pipelines failed: {e}")

    def load_path(self, path):
        return resolve_project_path(path)

    def plot(self):
        failures: list[str] = []
        rendered = 0
        report_figures: list[dict] = []
        for fig in self.yaml.config["Figures"]:
            from .Figure.figure import Figure
            if isinstance(fig, dict) and fig.get('type') == 'forest':
                from .Figure.forest_runtime import ForestFigure
                figobj = ForestFigure()
            else:
                figobj = Figure()
            figobj._yaml_dir = self.yaml.dir
            figobj.config = self.yaml.config
            figobj.logger = self.logger
            figobj.jpstyles = self.style
            figobj.context = self.ctx
            figobj.preprocessor = self.preprocessor
            if getattr(self.args, "no_logo", False):
                figobj.print = True

            fig_name = (
                (fig.get("name") if isinstance(fig, dict) else None)
                or getattr(figobj, "name", None)
                or "<noname>"
            )
            try:
                setup = figobj.from_dict(fig)
                if setup:
                    if getattr(self.args, "design", False):
                        figobj.design = True
                    if getattr(self.args, 'debug', False) and has_pie_layer(fig) and 'debug' not in fig:
                        figobj.debug = True
                    self.logger.debug(f"Loaded figure settings for {figobj.name}")
                    # Collect post-transform observations during layer load.
                    figobj.health_observations = []
                    if isinstance(fig, dict) and isinstance(fig.get("frame"), dict):
                        figobj._yaml_frame = fig.get("frame")
                    figobj.plot()
                    rendered += bool(figobj.fmts)
                    self._evaluate_render_health(figobj)
                    self._maybe_write_agent_digest(fig, figobj)
                    # Always drop temporary expand stash after a successful figure.
                    if isinstance(fig, dict):
                        from .agent_digest import strip_digest_axes_stash

                        strip_digest_axes_stash(
                            fig,
                            yaml_path=getattr(self.yaml, "path", None),
                            figure_name=str(getattr(figobj, "name", None) or fig_name),
                            logger=self.logger,
                        )
                    if getattr(self.args, "report", False):
                        report_figures.append(
                            self._figure_report_block(figobj, fig_name)
                        )
                else:
                    if getattr(figobj, "_setup_status", None) == "disabled":
                        self.logger.warning(f"Skip figure {fig_name}: disabled in YAML.")
                    else:
                        msg = f"Skip figure {fig_name}: setup failed before plotting."
                        self.logger.error(msg)
                        failures.append(str(fig_name))
            except Exception as e:
                self.logger.error(f"Figure {fig_name} failed: {e}")
                failures.append(str(fig_name))
                if getattr(self.args, "debug", False):
                    import traceback

                    self.logger.debug(traceback.format_exc())
                continue
            finally:
                # A figure that failed after plt.figure() was never closed and
                # stayed in pyplot's registry for the rest of the run.
                self._close_figure(figobj)
        if (report_figures or failures) and getattr(self.args, "report", False):
            self._write_render_report(report_figures, failures=failures)
        if failures:
            self.logger.error(
                f"Render failed for {len(failures)} figure(s): {', '.join(failures)}"
            )
            sys.exit(1)
        if rendered:
            self._summary_logger().info(f"Rendered {rendered} figure(s)")
        if rendered and getattr(self.args, "no_logo", False) and self.cache is not None:
            stats = self.cache.clear_used()
            self.logger.info(
                "--print: final figures saved; cache cleanup finished "
                f"(removed={stats['removed']}, failed={stats['failed']}, "
                f"deferred={stats['deferred']})."
            )

    @staticmethod
    def _close_figure(figobj) -> None:
        mpl_fig = getattr(figobj, "fig", None)
        if mpl_fig is None:
            return
        try:
            import matplotlib.pyplot as plt

            plt.close(mpl_fig)
        except Exception:
            pass

    def _evaluate_render_health(self, figobj) -> None:
        """Run JP-VIZ rules on post-transform observations collected during plot."""
        try:
            from .render_health import evaluate_health

            observations = getattr(figobj, "health_observations", None) or []
            if not observations:
                return
            bag = evaluate_health(observations)
            figobj.health_diagnostics = bag
            for diag in bag:
                level = str(getattr(diag, "level", "") or "").lower()
                msg = f"{diag.code}: {diag.message}"
                if level == "error":
                    self.logger.error(msg)
                elif level == "warning":
                    self.logger.warning(msg)
                else:
                    self.logger.info(msg)
        except Exception as exc:
            self.logger.debug(f"render health evaluation skipped: {exc}")

    def _figure_report_block(self, figobj, fig_name: str) -> dict:
        from .render_health import report_to_dict

        bag = getattr(figobj, "health_diagnostics", None)
        observations = getattr(figobj, "health_observations", None) or []
        block = report_to_dict(observations, diagnostics=bag)
        block["figure"] = str(fig_name)
        if hasattr(figobj, 'forest_layout'):
            block['forest'] = figobj.forest_layout
        return block

    def _write_render_report(self, figures: list, *, failures: list[str]) -> None:
        """Ephemeral JP-VIZ / layer ledger for agents; delete after final plots."""
        import json
        from pathlib import Path

        yaml_path = getattr(self.yaml, "path", None)
        if yaml_path:
            out = Path(str(yaml_path)).expanduser().with_suffix(".render-report.json")
        else:
            out = Path(self.workdir or ".") / "jplot.render-report.json"
        payload = {
            "kind": "jplot_render_report",
            "ephemeral": True,
            "note": (
                "Ephemeral render-health report (JP-VIZ + layer observations). "
                "Delete this file after final plots are accepted — not part of "
                "the deliverable figure set."
            ),
            "yaml_path": str(yaml_path) if yaml_path else None,
            "failures": list(failures),
            "figures": figures,
        }
        try:
            out.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
            self.logger.warning(
                f"Render report written -> {out} "
                "(ephemeral: delete after final plots)"
            )
        except Exception as exc:
            self.logger.warning(f"could not write --report file: {exc}")

    def _maybe_write_agent_digest(self, figure_cfg, figobj) -> None:
        """Write figure-level agent_output digest after a successful plot."""
        try:
            from .agent_digest import (
                load_figure_source_dataframe,
                maybe_write_figure_digest,
                parse_agent_output,
            )
            from .cli import JPLOT_VERSION

            if not isinstance(figure_cfg, dict):
                return
            # Do not load the source dataframe just to discover that no agent
            # digest was requested. This matters after rendering releases the
            # last layer's source data.
            root_config = getattr(self.yaml, "config", {}) or {}
            root_output = root_config.get("output", {}) if isinstance(root_config, dict) else {}
            if parse_agent_output(figure_cfg, root_output=root_output) is None:
                return
            # Prefer raw YAML figure block (pre type-expand may have type: fields).
            # After expand_figure_types, config figures are already expanded; still OK.
            df = load_figure_source_dataframe(self, figure_cfg)
            if df is None and hasattr(figobj, "context") and figobj.context is not None:
                # last resort: first registered dataset
                reg = getattr(self, "dataset_registry", {}) or {}
                for ds in reg.values():
                    if hasattr(ds, "get_data"):
                        df = ds.get_data()
                        break
            maybe_write_figure_digest(
                figure_cfg=figure_cfg,
                config=getattr(self.yaml, "config", {}) or {},
                dataframe=df,
                base_dir=getattr(self.yaml, "dir", None) or self.workdir,
                yaml_path=getattr(self.yaml, "path", None),
                logger=self.logger,
                jplot_version=str(JPLOT_VERSION),
            )
        except Exception as exc:
            # Non-strict failures already logged inside helper; strict re-raises.
            self.logger.warning(f"agent_output digest step failed: {exc}")

    def load_yaml(self):
        # If no YAML file provided, keep the message short (full help is jplot -h).
        yaml_path = getattr(self.args, "file", None)
        if not yaml_path:
            prog = getattr(self.cli.args, "prog", None) or "jplot"
            self.logger.error(
                "No input YAML file specified.\n"
                f"  usage: {prog} <file>\n"
                f"         {prog} <command> [args]\n"
                f"         {prog} -h"
            )
            sys.exit(2)
        resolved = os.path.abspath(yaml_path)
        try:
            self.parser_yaml(resolved)
        except FileNotFoundError:
            self.logger.error(f"YAML file not found: {resolved}")
            sys.exit(2)
        except OSError as e:
            self.logger.error(f"Failed to open YAML file '{resolved}': {e}")
            sys.exit(2)

    def _summary_logger(self):
        if self.compact_console:
            return self.logger.bind(summary=True)
        return self.logger

    def init_logger(self) -> None:
        # Leave application-owned sinks intact when called from a host.
        global _console_sink
        _close_console()
        compact = self.compact_console and not self.args.debug
        debug = self.args.debug

        def stream_filter(record):
            if not record["extra"].get("to_console", False):
                return False
            if debug:
                return True
            if compact and not record["extra"].get("summary"):
                return record["level"].no >= logger.level("WARNING").no
            return record["level"].no >= logger.level("INFO").no

        def custom_format(record):
            if compact and record["level"].name == "INFO":
                return "JarvisPLOT [INFO] {message}\n"
            return _format_console_record(record)

        # stderr, not stdout: stdout is reserved for machine output so a caller
        # can pipe `--json` straight into a parser while still seeing the log.
        self._sink = _console_sink = logger.add(
            sys.stderr,
            filter=stream_filter,
            format=custom_format,
            colorize=sys.stderr.isatty(),
            enqueue=True,
            level="DEBUG" if self.args.debug else "INFO"
        )
        self.logger = logger.bind(module="JarvisPLOT", to_console=True, JPlot=True)
        self.logger.debug("JarvisPLOT logging initialized")
        if self.args.debug:
            self.logger.debug("JarvisPLOT run in debug mode!")

    def parser_yaml(self, file):
        self.yaml.file = os.path.abspath(file)
        self.yaml.load()
        self.logger.debug("Resolved YAML file -> {}".format(self.yaml.path))

    def load_dataset(self, eager: bool = False):
        dts = self.yaml.config['DataSet']
        data_root = self.workdir or self.yaml.dir
        for dt in dts:
            dataset = DataSet()
            dataset.logger = self.logger
            dataset.compact_console = self.compact_console and not getattr(self.args, "debug", False)
            dataset.full_load = bool(getattr(self.args, "parse_data", False))
            dataset.setinfo(dt, data_root, eager=eager, cache=self.cache)
            self.dataset.append(dataset)

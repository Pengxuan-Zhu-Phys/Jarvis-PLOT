# Jarvis-PLOT

Jarvis-PLOT renders scientific figures from YAML and multi-page A4 reports
from JSON. Use it on its own or with **Jarvis-HEP**. Style cards control
the physical layout so a batch of figures can share the same dimensions,
axis alignment and typography.

Current source candidate: **2.2.1** (`jplot -v` reports the installed version).
Release history: [CHANGELOG.md](https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT/blob/main/CHANGELOG.md). Documentation: [Jarvis-PLOT overview](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/jarvisplot/).

---

## Installation

```bash
pip install JarvisPLOT
```

Python 3.10 or later is required. The standard installation includes the
`jarvisplot` Python package, the `jplot` command and PDF reporting.
Figures, reports and flowcharts share one font library. Install the
redistributable standard set with `jplot fonts install standard`. That
catalog is Fira Code and Liberation Sans, pinned by version and checksum.
Helvetica and Arial remain host fonts. When Helvetica is missing, resolution
tries Arial, Liberation Sans, Nimbus Sans, then DejaVu Sans. When Arial is
missing, resolution tries Liberation Sans at the same weight. Each
substitution is reported. Custom report cards that name TrueType filenames
still require those files, or a replacement declared in `alternatives`.
The `fallbacks` field covers missing glyphs inside an available face.

```bash
jplot -v
jplot fonts install standard
jplot fonts check
```

## Command-Line Usage

Human help uses the same fixed-column Rich panels as Jarvis-HEP V2 / Portal;
`jplot -h` prints the verb map, and `jplot <verb> -h` opens one verb.

Render with a bare path — there is no `jplot run`:

```bash
jplot path/to/config.yaml
jplot path/to/config.yaml --rebuild-cache
jplot path/to/config.yaml --print
```

Everything else is discovery and judgement, in three groups.

**Discover** — find out what is legal before writing anything:

```bash
jplot data describe samples.csv     # columns, dtypes, ranges (HDF5 tree too)
jplot data head samples.csv -n 5    # real sample rows
jplot data eval 'exp(LogL)' --data samples.csv    # sandbox an expr
jplot data suggest-axes samples.csv # scale / lim hints for frame.ax
jplot cap                           # section index
jplot cap methods                   # all | methods | transforms | types
jplot cap styles                    #   | styles | cmaps | funcs | cli
jplot man                           # manual index
jplot man workflow                  # topic page
jplot man scatter                   # one method's contract
jplot explain JP-COL-001            # a diagnostic code
```

**Draft & edit** — scaffold or address a YAML by name:

```bash
jplot template list                 # template kinds
jplot template show posterior_2d    # one template + its slots
jplot suggest --data samples.csv --kind posterior_2d
jplot config paths plot.yaml        # named addresses in this file
jplot config get plot.yaml 'Figures[p].style'
jplot config set plot.yaml 'Figures[p].frame.ax.xlim' '[0, 10]' --write
jplot config expand plot.yaml --figure p --write   # type: → layers
```

**Judge** — check without rendering:

```bash
jplot dryrun plot.yaml              # load data + transforms, row ledger, JP-VIZ health
jplot doctor plot.yaml              # internal YAML checks + light dryrun in one pass
```

Every one of these takes `--json`.

### Default fonts

The shared card recommends **Helvetica** (`@sans`), **STIXGeneral** (`@serif`),
**Fira Code** (`@mono`), **Arial** (`@body`) and **STIX** MathText (`@math`).
A component that names an alias follows the card. Its size, weight, style
and alignment stay on the component. Changing `@mono` updates every figure,
report and flowchart reference together. A literal family or an explicit
filename stays pinned to that request.
Normal YAML rendering applies the card automatically. Explicit YAML fonts
and sizes take precedence. `check` and `resolve` report the requested family,
the selected file and any declared substitution.
`jplot fonts check` covers the role defaults and the shared aliases,
including publication branding weights. `--strict` rejects a declared
substitution. PDF embedding requires the selected standalone font file.

### Migrating font settings from 2.2.0

A Matplotlib family such as `sans` in a legacy tick setting keeps its
generic meaning. Use `"@sans"` in YAML to follow the shared Jarvis alias.
Quote aliases that start with `@`.

Check the face you actually intend to print. For example, run
`jplot fonts resolve Helvetica --weight 600 --style italic --json`.
Some Helvetica collections have Bold Oblique at 700 and no semibold at
600. Earlier versions could silently draw the 700 face. If Bold Oblique
is what you want, request `weight: 700` and use the style reported for
that face. If you need semibold, install or select a family with a real
600 face. Check the final choice with `jplot fonts check plot.yaml --json`.

A completed font check with a missing face returns 1. Invalid input or a
damaged registry returns 2. The JSON diagnostic identifies the bad input.
Restore the registry from a known good copy or use a fresh `JARVIS_HOME`.
The checker leaves the damaged file untouched.

### Font commands

```bash
jplot fonts                         # typography card and shared aliases
jplot fonts list                    # alias overview: requested, selected, status
jplot fonts list --all --json       # every discovered face
jplot fonts list --source managed
jplot fonts show title --json       # current defaults for one role
jplot fonts show --recommended --json
jplot fonts resolve @mono --weight 600 --json
jplot fonts resolve Helvetica --weight bold --json
jplot fonts check --json
jplot fonts check report.json --strict
jplot fonts install standard        # Fira Code and Liberation Sans
jplot fonts install ./MyFace-Regular.ttf
jplot fonts remove FACE_ID --dry-run
jplot fonts set mono "Fira Code"
jplot fonts set roles.title.size_pt 9
jplot fonts set roles.title.size_pt null  # inherit the plot style's size
jplot fonts reset mono
jplot fonts reset                   # remove all personal overrides
jplot man fonts --json
```

Personal overrides persist in `~/.jarvis/plot-fonts.json`. Managed files
live in `~/.jarvis/fonts/files/` and `~/.jarvis/fonts/registry.json`
(`JARVIS_HOME` overrides the directory). Queries never create those files
and never download a font. `size_pt: null` preserves the plot style's
canvas-specific size; `recommended_size_pt` is drafting advice.
Font discovery sees managed copies, system fonts and Matplotlib's bundled
faces. TTC face selection preserves the requested weight and slant.
`$...$` uses MathText; an external LaTeX compiler has its own font configuration.

Other Jarvis projects can call the same resolver without a subprocess:

```python
from jarvisplot.fonts import FontManager, resolve_font

face = resolve_font("@mono", weight=600)
FontManager().install_standard(dry_run=True)
```

### Design-Reference Overlay

Set `debug: true` on a figure and Jarvis-PLOT draws a dimension overlay on top
of it: every axes box labelled with its rect and its size in centimetres, page
margins, the colorbar gap, and an "axes layout" panel. It is meant for checking
a layout, so a figure with `layers: []` is a legitimate use.

```yaml
Figures:
  - name: layout_check
    debug: true
    style: [a4paper_2x1, rectcmap]
    layers: []
```

The style card's `Debug` block decides what the annotations look like and which
of them appear; a per-figure `debug:` mapping overrides the card for that figure
only. See `jplot man debug-overlay` and [The design overlay](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/style/#the-design-overlay).

`jplot plot.yaml --debug` also enables pink layout guides for pie figures when
YAML leaves `debug` unset. The guides mark the canvas, spacing and pie or donut
diameters in millimetres.

`jplot plot.yaml --design` adds a column grid to every figure. Existing YAML
styles and debug guides work as before. When both overlays are enabled,
the design grid replaces duplicate pie and forest column lines.

## Publication Layout System

Choose `style: [publication_2x1, rect]` for a single panel on the publication
grid. Existing `a4paper` and `gambit` styles retain their original figure
dimensions. Text in all three families aligns to the visible glyph outlines,
so the positions of some labels may change slightly.

Save this example as `decay.yaml`. It generates its own data.

```yaml
version: '0.3'
DataSet:
  - name: signal
    type: generated
    generate:
      columns:
        t: {linspace: [0, 10, 101]}
        y: {expr: "exp(-0.3*t)"}
Figures:
  - name: decay
    style: [publication_2x1, rect]
    frame:
      ax:
        title: Exponential decay
        labels: {x: Time (s), y: Amplitude}
    layers:
      - name: curve
        axes: ax
        method: plot
        data: [{source: signal}]
        coordinates: {x: {expr: t}, y: {expr: y}}
output: {dir: ./plots, formats: [pdf, png]}
```

```bash
jplot decay.yaml --design
jplot decay.yaml
```

The first command draws a grid and labels the component frames. The second
writes clean artwork to the same filenames in `plots/`. Use separate
`output.dir` values to keep both sets.

| Layout | Use | Axes |
| --- | --- | --- |
| `rect` | Single panel | `ax` |
| `rectRatio` | Comparison with a ratio panel on the same X scale | `ax`, `axr` |
| `rectcmap` | Panel with a vertical colorbar | `ax`, `axc` |
| `rectMarginal` | Shared scales with left and bottom marginals | `ax`, `axl`, `axb`, `axc` |
| `rect_5x1` | Five stacked panels | `ax0` through `ax4` |
| `dynesty_runplot` | Nested sampling diagnostics | `ax0` through `ax4` |
| `Ternary` | Equilateral composition plot | `axtri` |
| `TernaryCmap` | Composition plot with a vertical colorbar | `axtri`, `axc` |

### Reading the grid

The A4 reference page has 12 columns. A module measures 40 × 30 pt,
with 5 × 5 pt cells and 3 pt gutters. A six-column figure spans
6 × 40 + 5 × 3 = 255 pt. The `rect` canvas spans six rows, or 195 pt.

The [publication cards](jarvisplot/cards/publication/) place components by
ID. In [rect.json](jarvisplot/cards/publication/rect.json), `AX01` is the
plotting panel and `XL01` holds its X label. A component takes its defaults
from `components.json`. The layout card supplies the fields specific to
that figure. The artwork and the design guides use the same coordinates.

Page coordinates start at the upper left. `C0.8` marks the start of the
first column gutter and `C1.0` marks its end. A trailing `G` in a span
includes the final gutter. Ternary axes use local coordinates along each
edge, with the second coordinate pointing outwards.

## For Coding Agents

Jarvis-PLOT is built so a coding agent can drive it without ever seeing a
rendered figure. The rule is **the agent writes the YAML itself**; the CLI's job
is to say what is legal and to judge what was written. There is no verb that
generates a finished config for you.

Every discovery and judging verb prints **one JSON envelope on stdout**, with
humans and logs on stderr:

```json
{"api_version": 1, "kind": "cap.methods", "ok": true,
 "data": {...}, "diagnostics": [], "error": null}
```

`--json` turns it on, and it is **already the default when stdout is not a
TTY** — piping is enough.

The loop `jplot man` prints is:

Before drafting, inspect `jplot fonts show --json` and `jplot fonts check --json`
for the typography defaults and actual installed font choices.

1. `jplot data describe <file> --json` — column names from the real file. Never
   invent one; a wrong name is a hard error, not a warning.
2. `jplot cap methods|styles|cmaps|funcs|transforms|types --json` — the legal
   strings, read live from the registries rather than from documentation.
3. Edit the YAML in an editor (or `jplot config set … --write`). Reach for a
   `type:` macro first, drop to explicit `layers` when the macro cannot say it.
4. `jplot doctor <file> --json` — YAML checks + light dryrun in one pass. Diagnostics
   carry `JP-*` codes; `jplot explain JP-XXX-NNN` expands any of them.
5. `jplot <file>` — render, only when the figure itself is needed.

`jplot man --json` is the machine-readable manual: a topic index, plus
live pages for every registered layer method and transform step
(`jplot man scatter`, `jplot man transform.profile`, `jplot man PDF1D`). Method contracts come from
the same registry `jplot cap methods` reads, so a man page cannot drift from the
code.

For compact legends and keys composed from real layers, use
`jplot man legend --json`. Declare `legend: {object, label, role}` on each drawing layer; components
with the same object regroup automatically using card templates such as
`band_line`, `line_errorbar` and `error_bounds`. The role is optional for a
single-component object. `frame.<axes>.legend` owns card selection, `order`,
`ncols`, position and spacing. JSON cards provide
reusable defaults, and YAML can override them. See
[Legend cards](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/style/#legend-cards) and the
[self-contained example](Example/compact_legend.yaml).

For continuous one-dimensional distributions from raw samples, use `PDF1D`
(CDF plus PDF) or `CDF1D` in a data transform. `coordinates.x` owns `expr`,
`lim`, and `grid`; optional `repeat` computes independent batch means and
standard deviations. See [CDF1D and PDF1D](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/transforms/#cdf1d-and-pdf1d) and the
[runnable example](Example/pdf_cdf_1d.yaml).
Reconstruction defaults to adaptive true CDF anchors and `monotone_c2`
interpolation (C2 CDF / C1 PDF). Set `anchors: all` and `interpolation: pchip`
to reproduce the original all-node reconstruction.

Two things worth knowing before trusting a config:

- `jplot doctor` checks YAML contracts, source paths and column headers, then
  performs a light dryrun. Heavy transforms and final layout require rendering
  the YAML and inspecting the figures.
- The numeric digest channel for Jarvis-Agent is a *different*, still-frozen
  bridge. The surface above is what ships today.

---

## Report Rendering

`jplot report` lays out headings, paragraphs, columns, tables, formulas
and figures from JSON cards. Each block has a component ID (`cid`) that
connects the document, design guides and exported layout data.

### Build the Design References

From the repository root or an unpacked source distribution, run

```bash
jplot report build Example/publication/components.json --out output/pdf --both
```

The [report card](Example/publication/components.json) renders the eight
figures in [standard.yaml](Example/publication/standard.yaml). Each page
pairs the final artwork with its annotated view at the same physical size
and lists component dimensions. The ninth page shows how text aligns to
visible ink. For a paper proof, print at 100% with page scaling disabled.

The command writes `JarvisPLOT-Flow-Print.pdf` and
`JarvisPLOT-Flow-Design.pdf` to `output/pdf/`. The design PDF adds page
guides without moving the content. Each `pages/NN/` directory includes
the page layout, Markdown, a CID map and figure previews.

### Work with your own report

```bash
jplot report validate report.json --both --json
jplot report inspect report.json --both --json
jplot report formats report.json --json
jplot report build report.json --out report-out --both
```

`validate` and `inspect` leave the output directory untouched. If a block
overflows, use its CID in the diagnostic to find the block and adjust its
card. A failed build preserves the previous output. Omit `--both` for
print only or use `--design` for design only.

For individual component examples, run `jplot report manual` with a manual
card and `--cid H101`. Use `jplot report proof` to compare page styles and
`jplot report frame` for fixed pages. See `jplot report -h` for the full
command list.

The packaged examples live under `jarvisplot/cards/report/`. Draft 3 is
`report-components/report.json`. Draft 2 remains readable at
`report.flow.json`. Draft 1 fixed pages use `jplot report frame`.

## Flowchart Rendering

Render a Jarvis-HEP flowchart scene JSON (produced by HEP scan tooling — this is
not general plot YAML):

```bash
jplot flowchart path/to/scene.json
# optional output path:
jplot flowchart path/to/scene.json -o path/to/out.png
```

Library form:

```python
from jarvisplot import render_flowchart, render_flowchart_file
```

### Project Workdir and Cache

- You can set `project.workdir` in YAML.
- If `output.dir` is omitted, Jarvis-PLOT defaults to `<workdir>/plots/`.
- Data cache is stored in `<workdir>/.cache/`.
- `--print` accepts the current settings and renders final figures without the logo. After all enabled figures are saved successfully, it requests deletion of this run's cache payloads. Cleanup waits until every reader of the workdir has finished. Rendering failures or a run with no enabled figures do not request immediate cleanup; ordinary age and capacity limits still apply. Unrelated entries and source fingerprints are retained unless the whole idle cache is evicted.
- Profiling pipelines are prebuilt once and reused from cache when source fingerprint and profile settings are unchanged.
- Profiling uses a fast two-stage grid reduction (`pregrid` + render `bin`) for large datasets.

Plot caches are automatically registered in `~/.jarvis/plot.json` (or
`$JARVIS_HOME/plot.json`). The registry groups caches by workdir and records
associated YAML paths and last use; payloads stay in their original directories.
This includes caches created by `data describe` and default `dryrun --with-data`
exports. Sizes are calculated when listing, rather than stored in the registry.

```bash
jplot cache list
jplot cache scan ~/plots               # register existing plot caches
jplot cache clean --workdir /path/to/project    # this directory and all nested projects; repeatable
jplot cache clean --all --older-than 30         # unused for at least 30 days
jplot cache clean --all --dry-run               # preview; no deletion/index changes
jplot cache clean --all                         # clean all registered inactive caches
jplot cache -h
jplot man cache
```

Automatic maintenance runs when a cache session starts and closes. The default
global budget is **5 GiB** of registered cache file sizes; idle workdirs unused
for **30 days** expire. Above the budget, the least recently used idle workdirs
are removed until usage falls to 80% of the limit (4 GiB by default). Active
workdirs may temporarily exceed the budget and are reconsidered after closing.
Eviction works on whole workdirs; it does not track each file's access time.
There is no background timer, and unregistered caches require `cache scan` first.

Configure positive finite limits in `~/.jarvis/plot-cache.json`
(`$JARVIS_HOME/plot-cache.json` when overridden):

```json
{"max_size_gib": 5, "max_age_days": 30}
```

`JP_CACHE_MAX_GIB` and `JP_CACHE_MAX_AGE_DAYS` override the corresponding file
settings. For example, `JP_CACHE_MAX_GIB=10 JP_CACHE_MAX_AGE_DAYS=14 jplot plot.yaml`.
`jplot cache list` shows the effective policy; its JSON adds `data.policy`.
Invalid limits fail before rendering or automatic deletion.

`--rebuild-cache` requires exclusive access for the entire session and reports
an error if the workdir is active. A normal session also reports an error if a
rebuild holds the exclusive lease. Rebuild and cleanup remove only owned cache
components, preserving source files, figures, and unrelated `.cache` content.
Interrupted temporary writes and superseded HDF5 generations are reclaimed
when the workdir becomes idle. Failure to acquire a lifetime lock stops cache
use; index-registration failures with a valid lock remain warnings.

`--workdir PATH` selects registered caches in PATH itself and all of its
subdirectories, even when PATH has no cache of its own. Repeat it to select
multiple directory trees; overlapping selections are deduplicated. Use
`cache scan PATH` first for old caches that have not been registered.

All cache subcommands accept `--json` and use the existing CLI envelope and
exit codes (0 success/partial, 1 failure, 2 usage). Non-TTY stdout defaults to
JSON; human results go to stderr. Active caches are skipped (`ok: null` when
the remaining operation succeeds), and records for missing paths or unmarked
`.cache` directories containing only empty Jarvis-PLOT component directories
are pruned during cleanup. Only marked
Jarvis-PLOT components are removed; source data,
plots, and unrelated `.cache` content are retained. Failed deletions retain
their registry entries; nonempty unmarked directories remain invalid and are
not deleted. Scanning adopts legacy caches only when the four
pipeline directories and a compatible `manifest.json` identify them; old
unmarked twin-only directories need a new `dryrun --with-data` run to register.
An explicitly supplied `--out-dir` is an export directory and is not registered.
Concurrent registry writes use a lock and atomic replacement. Registration
failures warn without preventing rendering.

### Example: Ternary Layouts

```bash
jplot ./Example/gambit_2x1.yaml
```

This layout reference uses bundled style cards and renders without external data.

### Example: Dynesty Runplot

Jarvis-PLOT includes a reusable dynesty runplot format. With a dataset named
`dynesty`, the figure can use the built-in card without writing axes or layer
details:

```yaml
DataSet:
- name: dynesty
  path: path/to/dynesty_result.csv
  type: csv

Figures:
- name: dynesty_logL_vs_logX
  enable: true
  style:
  - a4paper_2x1
  - dynesty_runplot
```

See [Diagnostics of a nested-sampling run](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/figure-types/#diagnostics-of-a-nested-sampling-run)
for the five panels and the columns they need.

---

## Notes

- Figures are saved automatically to the output paths defined in the YAML configuration.
- Common output formats include PNG and PDF (backend-dependent).
- Saved figures include file metadata such as `Creator: Jarvis-PLOT, powered by Jarvis-HEP` and `Jarvis-PLOT version: X.Y.Z`; the PNG `Description` also includes both fields for macOS Finder compatibility.
- Jarvis-PLOT works in headless environments (SSH, batch jobs) without any GUI backend.

---

## Requirements

### Python
- **Python ≥ 3.10** (tested on 3.10–3.13)

### Required Packages
- `numpy`
- `pandas`
- `polars`
- `matplotlib`
- `pyyaml`
- `jsonschema`
- `scipy` — numerical utilities
- `h5py` — required for loading HDF5 data files
- `shapely`
- `sympy`
- `loguru`
- `deepmerge`
- `ruamel.yaml>=0.18` — round-trip YAML editing for `jplot config set`
- `rich` — the fixed-column help and manual panels
- `Jarvis-Operas>=1.1.4`

### Github Page
[https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT](https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT)

### Documentation
[https://pengxuan-zhu-phys.github.io/Jarvis-Docs/](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/)

---

## Pie and donut

The native `pie` layer draws shares from a label and a value column in one CSV. Set `style.inner_radius` on the layer for a donut. The Swiss-column style places names and percentages below the chart in source order. See the [pie and donut example](Example/pie/plot.yaml) or `jplot man pie --json`.

The web cards have five pixel sizes for a 1440 px desktop grid. Use `style: [web2x1, pie]` for a full circle or `style: [web2x1, half_pie]` for an upper semicircle on the 687 × 360 px canvas. Both use `method: pie` and support `inner_radius` and interaction exports. See the [web example](Example/web/plot.yaml).

## BeefCOT desktop web charts

Set `web_grid: beefcot` on each Web figure to use the 1440 CSS px desktop
preset. The content starts at page x = 104 px. The five spans, from
`web1x1` through `web6x1`, are 1232, 608, 400, 296 and 192 px. The browser
provides the 16 px space between canvases. The default `legacy` preset
keeps the original Web dimensions. Export DPI changes raster resolution
while preserving vector geometry. The resolved presets and nominal sizes
are listed by `jplot cap styles --json`.

For the 1136 CSS px BeefCOT **report** content area, explicitly choose
`web_grid: beefcot_report` (available since 2.1.15). It uses
80 px columns, 16 px gutters and an 8 px vertical baseline:

| Span | Style | Width (CSS px) |
| --- | --- | ---: |
| 3c | `[web4x1, rect]` | 272 |
| 4c | `[web3x1, rect]` | 368 |
| 6c | `[web2x1, rect]` | 560 |
| 12c | `[web1x1, rect]` | 1136 |

The existing `beefcot` selector retains its 1232 px desktop content width.
Both BeefCOT grids choose rectangular-axis ticks from the final plot size
and measured labels. Histograms use their native bin edges, count axes use
integers, and authored positions, labels and formats take priority. Defaults
are 5 CSS px outward major ticks, 2.5 px minor ticks and 1 px strokes.
Run `jplot Example/web/ticks/plots.yaml` to compare SVG and PNG at 272 and
560 CSS px in `Workshop/web-ticks/`.
Dense categorical labels in the report grid rotate vertically when needed;
the canvas grows to fit their measured height. SVG units are points
(`CSS px × 72/96`); display a raster at its CSS width rather than its
high-DPI bitmap width. Both the SVG and its interaction overlay use the
same final viewBox.

Since 2.1.16, `[web3x1, rect]` with `web_grid: beefcot_report`
accepts `web_preset: diagnostic` (368 × 232 CSS px, growing in 8 px steps
to preserve authored animal IDs) or `web_preset: hist_cover` (368 × 200,
plot corners at `(40, 28)` and `(352, 156)`). Omit the option to retain the
existing layout. These cards export CSS-pixel SVG viewBoxes and matching
interaction coordinates; `output.dpi: 192` gives 2× PNGs. Per-layer native
colors, markers and line styles keep their normal YAML precedence.

Set `frame.ax.ticks.y.semantic: count` for nonnegative integer automatic
ticks, including an empty plot containing only a threshold. Without an
explicit range, an empty count axis uses 0–1. `semantic: continuous` keeps
fractional values; explicit ticks and ranges take priority. Both BeefCOT Web
grids support this per-axis option. Three self-contained examples are in
[`Example/web/report-cards`](Example/web/report-cards), including an empty
threshold chart.

Web cards use a light chart surface, titles sized for each span, and
13 px tick and legend text. Rectangular plots place the legend in the
header and use light horizontal guides. Pies place the legend beside the
chart on wide cards and below it on compact cards. Labels inside a Web pie
use contrasting text without a box by default. With `labels: inside`, Web
pies display every positive slice's name and percentage, even when labels
cross a slice edge or overlap. Long names wrap at the canvas edge. Set
`label_overflow: hide` in the layer's `style` to omit labels that do not fit
their slice. Use `web_green` for a
sequential color scale or `web_balance` with symmetric limits for a signed
scale centered on zero.

With `labels: inside`, a quoted CSV label can contain line breaks. The
percentage is appended on its own line after the label.

`[web1x1, rect]` and the smaller Web `rect` cards accept a native right
Y axis through `frame.ax_right`. Use `axes: ax` or `axes: ax_right` on
each `plot` or `bar` layer. The axes share X limits, positions and labels
from `frame.ax`. A categorical X uses numeric positions in the data and
`frame.ax.ticks.x: {positions: [...], labels: [...]}`. Dual-axis layers
sort by those X positions and share a legend configured on `frame.ax`.
Set each side's `ylim`, `labels.y`, `labels.ylabel` and `ticks.y`
independently. A tick format uses Python's format syntax, for example
`format: '{x:,.0f}'`. Omitted limits use each axis's enabled layers.
Use `enable: false` on a Web rectangular layer to hide its marks and
legend item. Explicit limits stay in effect. Chart height can grow to
fit long or rotated X labels.

On `[web1x1, rect]` with `web_grid: beefcot`, set
`web_layout: right_legend` for a 192 px legend column. On the 1232 px
canvas, the chart occupies x = 0–1024 and the legend x = 1040–1232.
The plot runs from x = 104 to 1024 with one Y axis, or to 920 when
`frame.ax_right` occupies the last chart column. Native legend items
start at the top of the plot and wrap to one item per row. Layer
visibility and axis limits do not change the horizontal layout.

Set `web_vertical_fit: content` on a BeefCOT `rect`, `rectcmap` or
`half_pie` figure to fit the height while keeping its CSS width. It
can be combined with `web_layout: right_legend`. A rectangular plot
with no header starts at 18 px. Equal-aspect plots derive their height
from the visible X and Y spans, and the colorbar follows the plot
vertically. Half pies fit the canvas around the arc, title and legend.
Choose `frame.axes.ax.aspect: equal` for a heatmap with square cells
on a unit-spaced grid. Omit the option for the card's standard layout.

The `[web1x1, rectcmap]` and `[web2x1, rectcmap]` styles provide a
vertical `axc`. Bind `imshow` or `scatter` with `colorbar: axc` and set
`frame.axc.color` for a shared color scale. Use `frame.axc.label.ylabel`
for its units and `frame.axc.ticks.y` for tick positions and formatting.
An image accepts a 2D matrix or a table carrying grid metadata. Missing
cells are transparent. Set `style.radius_px` on a `bar`, `pcolor` or
`pcolormesh` layer for rounded exposed column ends or isolated mesh
cells. Use zero for square corners. Shared edges stay flush.

On a Web `bar` layer, use `style: {segment_gap_px: 2, radius_px: 4}`
for gaps between stacked segments and four rounded corners per segment.
Pass the original `height` and `bottom` values. Each touching pair with the
same column width splits the gap evenly, using the larger request from the
two layers. Zero-height segments are skipped, and short segments reduce
the gap and radius to fit. The stack's outer bounds and exported values
stay at the original coordinates. The default gap is `0`.

With `output.interaction: true`, web rectangular plots export SVG hit
targets and a matching `.interaction.json` for columns, image or mesh
cells, bubbles and line markers. Provide `coordinates.id: {expr: run_id}`
for stable row identity through filtering and reordering, and give each layer
a unique name. `layer.interaction.units` maps value keys to unit strings
and `accessible: true` adds focusable SVG targets with titles. The sidecar
uses SVG viewBox units. Its per-axis `data_to_svg` matrix maps
`[x, y, 1]` to the exported coordinates for linear axes. Marks contain
`id`, `row_id`, `series`, `axes`, `values`, `units`, `svg_point`,
`label_anchor` and `hit_region`. Apply a hit region's `clip_bounds`
when present and use its fill and stroke properties for outlined symbols.
Interactive image cells use nearest or none interpolation. Interactive marks
use the chart's own data transform and rectangular viewport.
The host can group marks by `row_id`, transform anchors with the SVG's
screen matrix, and clamp its own tooltip to its container.

Native Web `hist` layers also export `histograms[].bins`, including stable
IDs, `left`/`right` boundaries, `left_closed`/`right_closed`, `count` and
native `height`. Bins are left-closed and right-open except for the final
right-closed bin. Zero-count bins remain in this metadata and have no
visible hit area. Empty input preserves axes and threshold layers. Supply
fixed `style.bins` to keep bin identities across filters. Interactive
`histtype` supports `bar` and `barstacked`; step histograms remain static.

The report examples include a [3c feature histogram](Example/web/report/input-features.yaml),
a [6c product dispersion histogram with threshold](Example/web/report/product-dispersion.yaml),
and a [4r forest table with shared header](Example/web/report/forest-table.yaml).
They use reproducible synthetic fixtures and write to `Workshop/web-report/`.

With `web_layout: right_legend`, the interaction JSON also includes a
`legend` array when its entries have interactive series. Each row has an
`id`, the original `label`, a `series` array matching `marks[].series`, and
`bounds` (`x, y, width, height` in viewBox units). To highlight a series on
hover or keyboard focus, place SVG hit areas over the legend rows and draw
the matching mark paths with their original clipping. This works when the
chart SVG is displayed as an `<img>` with an interactive overlay.

Run `jplot doctor Example/web/desktop/plots.yaml --json` followed by
`jplot Example/web/desktop/plots.yaml` to render the [1440 px desktop
examples](Example/web/desktop/plots.yaml). The command writes SVG, PNG,
PDF and JPEG files to `Example/web/desktop/figures/`.

## License

MIT License

Create a continuous forest figure with `type: forest`, a generic row table, optional points and multiple supplied intervals per row. Native YAML supports class-specific interval lanes, CSV value annotations, explicit `x.ticks`, opt-in MathText, header notes and a shared-format legend. The default Swiss-column card uses 82.5 mm width and 5.5 mm row pitch; every row shares one numerical x domain. See [Forest figures](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/figure-types/#forest), [native examples](Example/forest/README.md), or `jplot man forest --json`.

For an HTML table, add `web_rows: {width_px: 560, row_height_px: 32}` to
the forest figure. The native canvas also exports `<name>.web/header.svg`
and one SVG per row. `<name>.layout.json` provides `web_rows.rows`, a stable
mapping from source row keys to filenames, plus the shared `x_to_css`
transform and plot bounds. The HTML table supplies group labels and summary
values. Build from the complete target data, then reuse these assets during
sorting, filtering and pagination. If rendering a subset again, pass the
saved `shared_domain` and `shared_ticks` as `x.lim` and `x.ticks` to retain
the scale. See [the Web row example](Example/forest/web-rows.yaml).

AI agents: start with `jplot man agent-readme --json` for the official-package YAML workflow and missing-feature reporting instructions. Feature requests include the installed version from `jplot --version`; the CLI does not send email automatically.

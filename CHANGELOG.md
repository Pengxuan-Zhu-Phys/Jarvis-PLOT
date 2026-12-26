# Changelog

Release history of the `JarvisPLOT` distribution (import package `jarvisplot`,
CLI `jplot`). User guides and reference documentation are available in
the [online documentation](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/jarvisplot/).

## 2.2.3 — 2026-12-27
### Data and diagnostics

- When a dataset spans several CSV files, the load summary now lists the
  file count and the first and last paths. Previously it showed only the
  first file.
- Successful loads and renders now log at INFO. Detailed figure setup and
  font diagnostics appear at DEBUG. Redirected console output omits terminal
  color codes.
- Embedded applications can set `plotter.compact_console = True` before
  calling `plotter.init()`. The console then summarizes CSV loads and the
  number of figures rendered. Warnings and errors remain visible.
- JarvisPLOT preserves logging sinks added by the host application and
  routes flowchart font diagnostics through the renderer's logger.

## 2.2.2 — 2026-12-20

### Data and diagnostics

- Changing an interpolation table or its settings invalidates cached results
  that use it. Web row IDs retain leading zeros when a plot cache exists.
  Dataset CSV and Parquet exports also run on cache hits.
- Reading selected columns across multiple CSV files preserves rows from
  files that lack those columns. A filter such as `y` uses the column with
  that name when present. Use YAML booleans for constant filters.
- A failed `add_column` expression now fails the figure even when a column
  with the same name already exists. The render report records failures
  even if no figure succeeded.
- HDF5 input rejects conflicting column names. Layer counts in render
  reports reflect the rows collected for drawing.
- Perfect positive and negative Pearson correlations return a two-sided
  p-value of zero for more than two valid observations.

### Rendering and fonts

- Batch rendering loads the requested styles, reuses unchanged legend
  cards and colour maps, and avoids an extra canvas draw during tick setup.
  Edits to a parent legend card take effect on the next load.
- Running processes pick up font alias changes made by another process
  on the next lookup.

## 2.2.1 — 2026-12-18

### Rendering and compatibility

- Batch rendering releases each layer's references immediately. Small layers
  use normal Python cycle collection. Large frames still trigger an explicit
  collection. Ordinary figures avoid reparsing YAML for absent digest metadata.
- Keep Matplotlib's generic `sans` on legacy ticks. Write `"@sans"` in YAML
  to use the shared font setting. An unavailable weight now fails explicitly.
  If an old Helvetica 600 italic request produced Bold Oblique, request 700
  for that face or select an installed family that supplies 600 italic.
- Font resolution rechecks source and extracted files after replacement or
  deletion. A changed file invalidates dependent measurements. Identical text
  artists share a face lookup during each pinning pass.
- Malformed documents, invalid font overrides and damaged font registries
  produce structured errors and exit 2 in the font CLI. A completed check
  with unavailable faces still exits 1.

### Fonts

- Figures, reports and flowcharts share one font library under
  `JARVIS_HOME`. The aliases `@sans`, `@serif`, `@mono`, `@body` and
  `@math` select Helvetica, STIXGeneral, Fira Code, Arial and the `stix`
  MathText set. A component keeps its own size, weight, style and alignment.
- `jplot fonts list` shows that alias overview. `list --all`, `--filter`
  and `--source` open the face inventory. `fonts install` and
  `fonts remove` manage copies under `fonts/files/`. Operating-system
  fonts stay where they are.
- `jplot fonts check` now includes the shared aliases and publication
  branding weights together with the existing role defaults. Declared
  substitutions pass in the default check and fail with `--strict`.
  PDF embedding requires the selected standalone font file.
- Packaged figure and flowchart cards refer to `@mono` and `@sans`.
  Existing YAML that names a literal family is unchanged. Report cards
  that name font filenames, alternatives and glyph fallbacks still load.
  The packaged report card binds Title and Body to `@body`, and Semi
  and Reg to `@mono`.
- `jplot fonts install standard` downloads the pinned Fira Code and
  Liberation Sans faces after checking the license and SHA-256. A second
  run reuses files whose checksums already match and does not download
  them again. Rendering never downloads a font.
- Font checks and rendering share one resolution. An exact static face
  matches family, weight and style with no numeric tolerance. A document
  check uses the report and figure loaders, including a custom font card,
  and a missing card fails with the same exit code as report validation.
  Report PDF compatibility uses ReportLab embedding, not a name-table
  probe. An explicit font collection keeps the face that was selected.
- Ink measurement and drawing both disable hinting for that operation,
  so the outline and the bitmap share the same advances. Alignment
  tolerances are unchanged.
- Report font preflight and report preparation share one font-card
  check. Figure, report, and flowchart drawing use one acceptance
  decision, so a missing or undeclared face is not replaced by a nearby
  file. Managed collection faces are tracked per face. Unchanged font
  files are hashed once per cache generation. `jplot fonts check --json`
  returns a JSON envelope and exit code 2 for invalid documents.

## 2.2.0 — 2026-12-17
### Publication figures

- Select `publication_2x1` in YAML to align panels, labels, legends and
  colorbars on a 5 pt grid. The eight layouts cover single panels, ratios,
  color maps, marginal distributions, five-panel stacks, Dynesty diagnostics
  and ternary plots with or without a colorbar.
- Use `jplot plot.yaml --design` to inspect component IDs and boundaries on
  publication figures. The same flag adds grid guides to existing styles.
  Existing `a4paper` and `gambit` YAML files keep their original dimensions.
- Ratio and marginal panels share the corresponding axis limits and ticks.
  Legends support groups and group titles. Ternary tick labels and axis
  titles follow each edge at its actual length.
- Text alignment now uses the visible glyph outlines. Labels may shift
  slightly in existing figures, especially for rotated text and numbers
  with uneven side bearings.

### A4 reports

- `pip install JarvisPLOT` includes PDF reporting. Build multi-page reports
  from JSON cards with headings, columns, tables, equations and figures.
  Print and design PDFs share the same page layout.
- Run `jplot report validate` to check a card before rendering. Reports
  identify layout problems by component ID and export Markdown, layout
  data and individual figure previews alongside the PDF.
- The source distribution includes the nine-page Design References.
  Each layout appears at print size beside its annotated view and a table
  of component dimensions. The final page explains text alignment.

### Examples

- Web examples include their YAML and CSV inputs. Render them locally
  with `jplot` to regenerate the images and interaction data. The old
  browser preview pages and static A4 demo have been removed.

## 2.1.17 — 2026-12-13
- Axis headers support `frame.ax.subtitle` alongside `title`. The defaults
  align titles left and subtitles right and move a colliding subtitle to a
  second row. The default gap above the axes is 0.5 pt. Both accept
  Matplotlib Text properties in their own `*_params`.

- A4 paper figures aim for four to six labeled major ticks on automatic linear
  axes and colorbars. Explicit tick positions and labels take precedence.

- The A4 2x1 rectcmap card uses 1 pt between the colorbar and its tick
  labels and 1.5 pt between the tick labels and the colorbar title.

- Classic flowcharts use the same Jarvis-HEP icon and Fira Code lettering as
  the plot cards. The two credit lines align at the right and span the icon height.
  The badge has equal left and top margins on the exported page. Flowchart
  bounds account for rendered labels when allocating space around the graph.

- Automatic cache maintenance removes a registered `.cache` folder that has
  no cache marker and contains only empty folders, as `jplot cache clean`
  does. Before, every plot run printed a warning for such a folder.

## 2.1.16

### Web report cards

- Two opt-in presets are available for `style: [web3x1, rect]` with
  `web_grid: beefcot_report`. Existing YAML keeps its current layout.
- `web_preset: diagnostic` fits a diagnostic plot into a 368 × 232 CSS px
  card. It grows in 8 px steps when animal-ID labels need more room.
  Legends use each layer’s marker, color and line style, and automatic
  tick selection accounts for threshold lines.
- `web_preset: hist_cover` draws a 368 × 200 CSS px histogram cover using
  the original histogram data, filters and bin edges. The plot spans
  (40, 28) to (352, 156) CSS px. Colors are configurable and the SVG
  includes an accessible title. Both presets align SVG and interaction
  coordinates. At 192 dpi the cover PNG is 736 × 400 pixels.
- On both BeefCOT Web grids, set `frame.ax.ticks.y.semantic: count`
  (or the corresponding X-axis key) for nonnegative integer ticks.
  An empty count axis defaults to 0 and 1, including plots containing
  only a threshold line. Explicit ticks and ranges take precedence.
  Use `continuous` for fractional values.

### Classic flowcharts

- `jplot flowchart` now sizes the canvas from the layout bounds and
  `units_per_inch`. The default PNG uses those dimensions. Icons, text
  and connections share one full-canvas Axes, so horizontal file links
  meet the module icons even on wide, shallow diagrams.
- The right margin after the output labels matches the left margin before
  the visible Parameters icon. The default `classic.variable_gap` is now
  `0.20` layout units (previously `0.22`).
- Variable markers sit **5 pt** from the measured label edge. Incoming
  lines meet the marker centers for both short and long variable names.

### Examples and validation

- The three runnable YAML examples cover a diagnostic card, a histogram
  cover and an empty count plot with a threshold. [Web report card examples](https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT/tree/main/Example/web/report-cards)
- Checked 26 diagnostic plots, two product covers and two dispersion plots
  against the Core3 and 12-feature RF BeefCOT Dataset Reports. Checks cover
  source coordinates, filtered histogram counts and eligible groups.
  All 18 classic flowchart regression tests passed, including marker
  spacing in PNG, SVG and PDF.

## 2.1.15

### Added

- Add the native `pie` layer for CSV shares, with an optional donut hole and a
  Swiss-column legend showing labels and percentages in source order.
- Show the pink Swiss-column grid and physical pie and donut dimensions with
  `jplot plot.yaml --debug`.
- Add five `web` styles for the 1440 px dashboard grid, partial pies and donuts,
  and optional interaction geometry keyed by CSV row IDs.
- Add the explicit `beefcot_report` Web grid: 1136 CSS px content width,
  80 px columns, 16 px gutters and an 8 px vertical baseline. Preserve the
  existing `beefcot` desktop geometry.
- Export native Web histogram bin IDs, unequal edges, interval closure,
  counts and exact SVG hit paths; retain zero-count bin metadata and support
  empty histograms with axes and threshold layers.
- Include runnable 3c input-feature, 6c product-dispersion and 4r shared-axis
  forest-table examples for BeefCOT report integration.
- Add opt-in Web forest row SVGs with CSS pixel sizing, a shared header
  axis, and stable row-key filenames recorded in the layout receipt.
- Add `style.segment_gap_px` for Web stacked bars. Insets and rounded
  segment paths use CSS pixels and match the exported hover targets.
- Add the optional BeefCOT desktop grid preset for Web rectangles, pies,
  half pies, and the new full-width and two-up colorbar cards.
- Add a native right Y axis to Web rectangular plots. Line and bar layers
  share X and keep independent Y limits, labels, and tick formatting.
- Export interactive Web columns, image and mesh cells, scatter points,
  and line markers with source IDs, SVG hit regions, and axis transforms.
- Add optional rounded Web column ends and isolated mesh cells, keeping
  stacked bars and adjacent cells flush.
- Allow plain inside pie labels with `label_box: false` and automatic
  contrast against the slice.
- Include runnable desktop examples and a 1440 px reference layout.
- Add the optional `right_legend` layout for full-width BeefCOT Web
  rectangles, with a fixed 192 px legend column and room for a right Y axis.
- Add opt-in content height for BeefCOT Web rectangles, colorbar plots
  and half pies. Keep square heatmap cells at the visible aspect ratio.
- Export right legend row bounds and their linked series for hover and
  keyboard highlights in Web Apps.

### Changed

- Accept `-V` as an additional version-query alias.
- Select BeefCOT Web ticks from the final plot size and measured label
  bounds. Use native histogram boundaries, integer count labels, visible
  5 px major and 2.5 px minor ticks, and preserve authored ticks and formats.
- Restyle Web charts for screen reading with a clearer title and legend,
  quieter axes, and legends beside pies on wide cards. Add coordinated
  sequential and diverging Web color ramps.
- Round Web pie segment ends and inset each slice to maintain a 1.5 px seam.

### Fixed

- Preserve style-card fonts and weights when filling packaged font defaults;
  explicit user role settings and local YAML retain their higher priority.
  Adjust the GAMBIT colorbar label to clear ticks with its intended fonts.
- Honor configured tick zorders on their owning axes so dense scatter layers
  cannot cover inward ticks; explicit grid axis ordering retains precedence.
- Report recovered macOS TTC timestamp and one-byte glyph-name padding quirks
  at debug level during font extraction, preserving other font diagnostics.
- Keep dataset summaries consistent with the active column selection instead
  of replaying text cached for an earlier projection.
- Terminate console log records with a newline so external font diagnostics
  and shell prompts do not attach to the final summary line.
- Preserve diagnostic columns for style-provided default layers, including
  Dynesty runplots rendered alongside parameter scatter plots, and bypass
  incomplete caches created by earlier runplot attempts.
- Reuse identical registered colormaps when initializing another plot in the
  same process, avoiding redundant overwrite warnings. Changed definitions and
  exceptional colors still follow the existing replacement policy.
- Fit all ten category labels on narrow report cards without dropping ticks.
- Keep names and percentages visible on small Web pie slices with inside
  labels. Set `label_overflow: hide` to omit labels that exceed their slice.
- Right-align rectangular Web legends with the plot and use a single
  row when it fits. Limit bubble key size to keep legend labels clear.
- Bind a Web `imshow` layer directly to its native colorbar, including
  signed values, missing cells, and all-zero color ranges.
- Preserve the calculated size of large flowcharts instead of squeezing them
  into a fixed page cap. Keep logos and node icons at their original pixel
  aspect ratio without compressing the main diagram.

## 2.1.14

### Fixed

- Render `pcolor` from named coordinates and keep Voronoi boundary fills from
  acquiring Matplotlib's default cycle colour.
- Load CSV path lists and apply `add_column.fillna` consistently across backends.
- Allow unambiguous HDF5 leaf names in expressions while retaining full paths.
- Make doctor honor HDF5 renaming and validity masks, load Functions, count literal
  coordinates, detect missing style axes and avoid duplicate path diagnostics.
- Advertise only supported `make_interp_2d` methods in capability metadata.

## 2.1.13 — 2026-10-29
### Fixed

- Branch flowchart connections from a module to its output files, and give each
  file's output variables a separate, spaced group centered on its file icon.
- Correct A4 ternary badge image paths on case-sensitive filesystems, including
  Linux, for the full-width, standard and colorbar cards.
- Keep the GAMBIT `rectcmap` colorbar label inside the page with Matplotlib 3.10
  while preserving its separation from tick labels.
- Allow forest footer legends to meet the badge at their shared grid boundary
  with macOS Helvetica and Matplotlib 3.10.9. Actual overlap with the badge or
  description remains an error.

## 2.1.12 — 2026-10-19

### Added

- Automatically manage registered plot caches with a default 5 GiB total budget
  and a 30-day idle limit. Configure `~/.jarvis/plot-cache.json` (under
  `JARVIS_HOME` when set), `JP_CACHE_MAX_GIB` or `JP_CACHE_MAX_AGE_DAYS`.
  `jplot cache list` reports the effective policy. Idle caches are reclaimed
  toward 80% of the budget; active caches remain protected.
- Show `-v` / `--version` without loading the plotting runtime. Structured
  `--json` version output is also available through `Jarvis plot`.

### Fixed

- Draw `voronoif` and `triplot` layers. `voronoif` takes `x`, `y` and an
  optional `where` mask for the selected region's hatched boundary; it has no
  `z` or colorbar. `triplot` works on rectangular and ternary axes.
- Evaluate built-in mathematical functions, including hyperbolic and inverse
  trigonometric functions, `Gauss`, `Normal` and `Heaviside`, on whole columns.
  Preserve the `Heaviside(x, H0=...)` keyword. Define `Pi`, `pi`, `E` and `Inf`,
  and publish them through `jplot cap funcs`.
- Avoid false missing-column errors for built-in functions, keyword argument
  labels, YAML `Functions`, Operas namespaces and columns produced by
  `significance` transforms.
- Accept `voronoi` and `adaptive` in `make_density_core`, and recognize the
  existing `profile_2d` reduction and grid options during YAML checks.
- Restore usable full-width `[a4paper_1x1, Ternary]` and
  `[gambit_1x1, Ternary]` cards. See the
  [runnable example](https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT/blob/main/Example/ternary_1x1.yaml).
- Print mappings containing quoted YAML strings with `jplot config get`.
- Keep `dynesty_runplot` y labels inside the page and the GAMBIT `rectcmap`
  colorbar label clear of its tick numbers.
- Protect caches used by concurrent plotting sessions. `--print` defers
  cleanup until readers finish, and rebuilding a busy cache reports an error
  without deleting it. Atomic writes prevent incomplete payloads and lost
  registry updates; interrupted temporary files are reclaimed when idle.
  Cache use reports an error if reliable locking is unavailable.
- Report missing layer axes or data before rendering. A layer without a method
  reports a warning and continues to use `scatter`.

### Compatibility and upgrade notes

- Use `jplot doctor <file>` in place of the removed `jplot validate <file>`
  command. Automatic `--fix` / `--fix-unsafe` YAML rewriting has been removed.
  `doctor` performs internal YAML checks and a light dryrun; configuration
  editing and suggestions also retain their internal checks.
- Remove boolean `frame.axlogo` entries from YAML. The field accepts a settings
  mapping only, including for forest figures. Use `jplot <file> --print` for
  final output without the badge.
- Lists in `frame` now replace the style card's lists in full. Review text,
  tick and other list overrides; include every entry you want to keep. This
  also fixes four-element axes rectangles being appended to the card's rectangle.
- `Min` / `Max` and their lowercase aliases are elementwise with multiple
  arguments; a single column argument reduces the whole column to one value.
  Lowercase `e` is a column name, not a built-in constant; use `E` for Euler's number.
- Text and JSON version reports display `Jarvis-PLOT`. The PyPI distribution
  name remains `JarvisPLOT`, and the import package remains `jarvisplot`.

### Documentation

- Include the public YAML examples and their supplied CSV data in the source
  distribution, including the repaired full-width ternary example.

## 2.1.11 — 2026-10-18

### Added

- Manage plot fonts with `jplot fonts show|list|resolve|check|set|reset` and
  `jplot man fonts`. The default font card uses Helvetica sans, STIXGeneral serif
  and STIX MathText. Explicit YAML fonts and sizes take precedence.
- Save personal font overrides in `~/.jarvis/plot-fonts.json`; `JARVIS_HOME`
  changes the configuration directory.
- When Helvetica is unavailable, use the first installed font among Arial,
  Liberation Sans, Nimbus Sans and DejaVu Sans. `check` and `resolve` report the
  selected font and the reason for substitution.

### Fixed

- Remove empty registered cache directories whose marker is missing while
  preserving unmarked directories that contain files.

### Changed

- Use the font card's MathText font for cut descriptions by default.
- Find the plotting guides and reference documentation in
  the [online documentation](https://pengxuan-zhu-phys.github.io/Jarvis-Docs/jarvisplot/jarvisplot/).
  Public examples remain available in `Example/`.

## 2.1.10 — 2026-10-13

- Native forest figures read multi-interval CSV sources and mappings,
  intervals-only rows, box/scatter coexistence and literal CSV value
  annotations. Values are plotted as supplied, never computed.
- Explicit shared x ticks, independent of grid divisions.
- MathText needs `math: true`; formula fonts are STIX by default with DejaVu
  Sans as an alternative, selected separately for legends and cut
  descriptions. Header notes, paragraphs and formulas are preserved, and
  layout uses the actual font, glyph and annotation bounds.
- TTC faces keep their weight and slant; an explicit font size governs
  measurement.
- Show consistent versions in the CLI, manuals, render reports and image
  metadata. SVG output includes Dublin Core metadata. Export reports drawing
  and I/O failures and retries only when a backend rejects metadata support.
- Packaged AI README (`jplot man agent-readme --json`), schema, manual and
  example updates.
- Include native forest examples in the source distribution.

Existing forest YAML needs no migration. Custom export metadata must use keys
the selected backend supports; invalid SVG keys are now reported.

## Earlier releases

See the [PyPI release history](https://pypi.org/project/JarvisPLOT/#history)
and [GitHub Releases](https://github.com/Pengxuan-Zhu-Phys/Jarvis-PLOT/releases).

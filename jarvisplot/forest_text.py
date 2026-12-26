"""Literal font metrics for forest's content-sized table columns."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import logging
from pathlib import Path
import re
from threading import get_ident


_font_logger = ContextVar("font_logger", default=None)


@contextmanager
def font_diagnostics(target):
    """Embedded renderers can route font diagnostics to their own logger."""
    token = _font_logger.set(target)
    try:
        yield
    finally:
        _font_logger.reset(token)


@contextmanager
def _ttc_metadata_logs(path):
    """Route fontTools' known, recovered TTC metadata quirks to debug."""
    from loguru import logger

    recovered = {
        'fontTools.ttLib.tables._h_e_a_d': {
            f"'{stamp}' timestamp seems very low; regarding as unix timestamp"
            for stamp in ('created', 'modified')
        },
        'fontTools.ttLib.tables._p_o_s_t': {'1 extra bytes in post.stringData array'},
    }
    owner = get_ident()

    def metadata_filter(record):
        # Other threads, severities and unrecognized diagnostics retain their
        # existing handlers and levels, even while this extraction is active.
        if record.thread != owner or record.levelno != logging.WARNING:
            return True
        message = record.getMessage()
        if message not in recovered.get(record.name, ()):
            return True
        target = _font_logger.get()
        if target is None:
            target = logger.bind(module='JarvisPLOT.Fonts', to_console=True, JPlot=True)
        target.debug(f'fontTools recovered TTC metadata in {path}: {message}')
        return False

    targets = [logging.getLogger(name) for name in recovered]
    for target in targets:
        target.addFilter(metadata_filter)
    try:
        yield
    finally:
        for target in targets:
            target.removeFilter(metadata_filter)


def font_path(family, weight, style='normal'):
    """Return the usable face for this family, including a TTC face.

    The cache key includes the font epoch and JARVIS_HOME, so a new alias
    mapping or another managed library cannot reuse the previous file.
    Extraction uses the file ``match_font`` already selected.
    """
    from .fontsys.epoch import font_generation

    epoch, home = font_generation()
    try:
        from .fontsys.resolver import _snapshot_identity

        face, identity = _font_path_cached(epoch, home, family, weight, style)
        if identity != _snapshot_identity(face):
            _font_path_cached.cache_clear()
            face, _ = _font_path_cached(epoch, home, family, weight, style)
        return face["file"]
    except ValueError as exc:
        raise ValueError(
            f'forest font {family!r} is unavailable; install it or explicitly select an installed family'
        ) from exc


def _clear_font_path_cache():
    _font_path_cached.cache_clear()


@lru_cache(maxsize=64)
def _font_path_cached(epoch, home, family, weight, style):
    from .fontsys.decision import require_face
    from .fontsys.resolver import _snapshot_identity

    face = require_face(family, weight, style, renderer="figure")
    return face, _snapshot_identity(face)


font_path.cache_clear = _clear_font_path_cache
font_path.cache_info = _font_path_cached.cache_info


def font_properties(size_pt, family, weight='normal', *, style='normal'):
    from matplotlib.font_manager import FontProperties
    return FontProperties(fname=font_path(family, weight, style), family=family, size=size_pt, weight=weight, style=style)


def text_metrics_mm(text, size_pt, family, weight, math=False, *, prop=None):
    """Return actual literal or opt-in MathText advance/overhang, in mm."""
    # MathText font selection can change between figures as other style cards
    # update rcParams. A metric cached under the prior font configuration must
    # never determine the physical slots of a later figure.
    signature = ()
    if math:
        from matplotlib import rcParams
        signature = tuple((name, rcParams.get('mathtext.'+name)) for name in
                          ('fontset', 'default', 'fallback', 'rm', 'it', 'bf', 'bfit', 'cal', 'sf', 'tt'))
    # Legend font properties may choose mathematical glyphs independently of
    # rcParams, or override the ordinary text family/weight/style. Cache their
    # immutable values instead of retaining a mutable FontProperties object.
    explicit = None if prop is None else (
        tuple(prop.get_family()), prop.get_style(), prop.get_variant(),
        prop.get_weight(), prop.get_stretch(), prop.get_size_in_points(),
        prop.get_file(), prop.get_math_fontfamily(),
    )
    from .fontsys.epoch import font_generation

    from .fontsys.faces import file_identity

    path = explicit[6] if explicit is not None else font_path(family, weight)
    if path:
        signature += (file_identity(Path(path)),)
    epoch, home = font_generation()
    return _text_metrics_mm_cached(epoch, home, text, size_pt, family, weight, math, signature, explicit)


@lru_cache(maxsize=4096)
def _text_metrics_mm_cached(epoch, home, text, size_pt, family, weight, math, math_signature, explicit):
    del epoch, home
    """Cache against both explicit font properties and active MathText fonts."""
    from matplotlib.textpath import TextToPath
    from matplotlib.path import Path
    from .forest_contract import MM_PER_PT
    if '\n' in text or '\r' in text or '\t' in text:
        raise ValueError(f'forest column text must be a single line without tabs: {text!r}')
    if explicit is None:
        prop = font_properties(size_pt, family, weight)
    else:
        from matplotlib.font_manager import FontProperties
        prop = FontProperties(family=explicit[0], style=explicit[1], variant=explicit[2],
                              weight=explicit[3], stretch=explicit[4], size=explicit[5],
                              fname=explicit[6], math_fontfamily=explicit[7])
    converter = TextToPath()
    from matplotlib.cbook import is_math_text
    ismath = bool(math and is_math_text(text))
    advance, _, _ = converter.get_text_width_height_descent(text, prop, ismath=ismath)
    vertices, codes = converter.get_text_path(prop, text, ismath=ismath)
    left = right = 0.0
    if len(vertices):
        bounds = Path(vertices, codes).get_extents()
        scale = prop.get_size_in_points()/100
        left = max(0, -bounds.x0*scale)
        right = max(0, bounds.x1*scale-advance)
    return advance*MM_PER_PT, left*MM_PER_PT, right*MM_PER_PT


def wrap_text(text, size_pt, family, weight, width_mm, math=False, *, prop=None):
    """Wrap copy at spaces, retaining blank lines and whole math expressions.

    MathText is explicit: dollar-delimited expressions are indivisible atoms,
    including their interior spaces. An oversized atom is kept intact so the
    native artist-bound check can report the required physical width.
    """
    result = []
    for paragraph in text.splitlines():
        current = ''
        words = paragraph.split()
        if math:
            # Split around complete formulas, then tokenize only ordinary text.
            # Prefix/suffix punctuation stays attached and unmatched or escaped
            # dollar signs remain literal rather than silently disappearing.
            chunks = re.split(r'((?<!\\)\$(?:\\.|[^$])*(?<!\\)\$)', paragraph)
            words, atom = [], ''
            for index, chunk in enumerate(chunks):
                if index % 2:
                    atom += chunk
                    continue
                for piece in re.split(r'(\s+)', chunk):
                    if piece.isspace():
                        if atom:
                            words.append(atom)
                            atom = ''
                    else:
                        atom += piece
            if atom:
                words.append(atom)
        for word in words:
            candidate = f'{current} {word}' if current else word
            advance, left, right = text_metrics_mm(candidate, size_pt, family, weight, math=math, prop=prop)
            if current and advance+left+right > width_mm:
                result.append(current)
                current = word
            else:
                current = candidate
        result.append(current)
    return result

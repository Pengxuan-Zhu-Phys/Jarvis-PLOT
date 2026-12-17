"""Read-only, stdlib-only source and distribution release gates; never publish or tag."""
import argparse
from email.parser import BytesParser
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile


LIVE_DOCS = {
    'README.md': 'Current source candidate:',
}


def check_source(root):
    """Check the project table, VERSION, README version line and latest CHANGELOG entry."""
    text = (root/'pyproject.toml').read_text(encoding='utf-8')
    project = re.search(r'(?ms)^\[project\]\s*(.*?)(?=^\[|\Z)', text)
    if project is None:
        raise ValueError('pyproject.toml: missing [project]')
    def field(name):
        match = re.search(rf'(?m)^{name}\s*=\s*[\"\x27]([^\"\x27]+)[\"\x27]\s*$', project[1])
        if match is None:
            raise ValueError(f'pyproject.toml: missing project.{name}')
        return match[1]
    if field('name') != 'JarvisPLOT':
        raise ValueError('Distribution name must be JarvisPLOT')
    version = field('version')
    if (root/'VERSION').read_text(encoding='utf-8').strip() != version:
        raise ValueError('VERSION and pyproject.toml disagree')
    changelog = (root/'CHANGELOG.md').read_text(encoding='utf-8')
    releases = re.findall(r'(?m)^##[ \t]+v?(\d+\.\d+\.\d+)(?=[ \t\u2014\u2013:-]|$)', changelog)
    if not releases or releases[0] != version:
        raise ValueError(f'CHANGELOG.md: latest release entry must be {version}')
    for relative, marker in LIVE_DOCS.items():
        lines = (root/relative).read_text(encoding='utf-8').splitlines()
        live = next((line for line in lines if line.startswith(marker)), '')
        if not re.search(rf'(?<![\d.]){re.escape(version)}(?![\d.])', live):
            raise ValueError(f'{relative}: live-version line must report {version}')
    return version


def tracked_files(root):
    """A checkout can also detect local files that match a packaging glob."""
    if not (root/'.git').exists():
        return None
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root)
    return set(paths.decode('utf-8').split('\0'))


def check_member(name, tracked):
    path = PurePosixPath(name)
    if (path.is_absolute() or str(path) != name or '\\' in name or
            any(part.startswith('.') for part in path.parts)):
        raise ValueError(f'Unexpected archive path: {name}')
    if tracked is not None and name not in tracked:
        raise ValueError(f'Untracked file in distribution: {name}')


def runtime_files(root):
    patterns = ('**/*.py', 'cards/**/*.json', 'cards/**/*.png',
                'Figure/cards/**/*.json', 'schema/**/*.json', 'manual_cards/**/*.yaml')
    return {file.relative_to(root).as_posix() for pattern in patterns
            for file in (root/'jarvisplot').glob(pattern) if file.is_file()}


def check_sdist(root, sdist):
    """Verify the runnable publication example and reject generated example files."""
    required = (
        'Example/publication/components.json',
        'Example/publication/font-alignment.json',
        'Example/publication/standard.yaml',
    )
    tracked = tracked_files(root)
    allowed = runtime_files(root) | {
        'pyproject.toml', 'VERSION', 'CHANGELOG.md', 'MANIFEST.in', 'README.md',
        'tools/check_release.py', 'tests/conftest.py', 'tests/report_support.py',
    }
    generated = {'setup.cfg', 'PKG-INFO'} | {
        folder + '/' + file for folder in ('JarvisPLOT.egg-info', 'jarvisplot.egg-info')
        for file in (
            'PKG-INFO', 'SOURCES.txt', 'dependency_links.txt', 'entry_points.txt',
            'requires.txt', 'top_level.txt',
        )
    }
    prefix = Path(sdist).name.removesuffix('.tar.gz')
    with tarfile.open(sdist, 'r:gz') as archive:
        members = {}
        for item in archive:
            if item.isdir():
                continue
            folder, _, name = item.name.partition('/')
            if folder != prefix or not item.isfile() or not name or name in members:
                raise ValueError(f'Unexpected source archive member: {item.name}')
            members[name] = item
            if name in generated:
                continue
            check_member(name, tracked)
            if name.startswith('Example/'):
                output = {'plots', 'figures'}.intersection(PurePosixPath(name).parts)
                if output or (name not in required and not name.endswith(('.yaml', '.csv', '.md'))):
                    raise ValueError(f'Unexpected example file in source distribution: {name}')
            elif name not in allowed and not re.fullmatch(r'tests/test_[^/]+[.]py', name):
                raise ValueError(f'Unexpected source distribution file: {name}')
        for name in required:
            if name not in members:
                raise ValueError(f'Source distribution is missing {name}')
            with archive.extractfile(members[name]) as stream:
                if stream.read() != (root/name).read_bytes():
                    raise ValueError(f'Source distribution has stale content: {name}')
    return {'sdist': str(sdist)}


def check_wheel(root, wheel, version):
    """Compare every native module and declared resource with the built wheel."""
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        metadata_paths = [name for name in names if name.endswith('.dist-info/METADATA')]
        if len(metadata_paths) != 1:
            raise ValueError('Wheel must contain one distribution metadata file')
        metadata = BytesParser().parsebytes(archive.read(metadata_paths[0]))
        if metadata['Name'] != 'JarvisPLOT' or metadata['Version'] != version:
            raise ValueError('Wheel name/version disagrees with source')
        prefix = metadata_paths[0].rsplit('/', 1)[0]
        if prefix.lower() != f'jarvisplot-{version}.dist-info':
            raise ValueError('Unexpected wheel metadata directory')
        entry = archive.read(prefix+'/entry_points.txt').decode('utf-8')
        if 'jplot = jarvisplot.client:main' not in entry:
            raise ValueError('Wheel is missing the official jplot entry point')
        dependencies = {re.split(r'[ <>=!~]', value, maxsplit=1)[0].lower()
                        for value in metadata.get_all('Requires-Dist', []) if ';' not in value}
        if not {'reportlab', 'pypdf', 'pymupdf'} <= dependencies:
            raise ValueError('Wheel must include PDF reporting dependencies by default')
        if 'report' in metadata.get_all('Provides-Extra', []):
            raise ValueError('Unexpected optional reporting dependency group')
        paths = runtime_files(root)
        tracked = tracked_files(root)
        metadata_files = {prefix+'/'+file for file in
                          ('METADATA', 'WHEEL', 'entry_points.txt', 'top_level.txt', 'RECORD')}
        if len(names) != len(archive.namelist()):
            raise ValueError('Duplicate wheel member')
        for name in sorted(names - metadata_files):
            check_member(name, tracked)
            if name not in paths:
                raise ValueError(f'Unexpected wheel file: {name}')
        for name in sorted(paths):
            path = root/name
            if name not in names:
                raise ValueError(f'Wheel is missing {name}')
            if archive.read(name) != path.read_bytes():
                raise ValueError(f'Wheel has stale content: {name}')
    return {'wheel': str(wheel), 'modules_and_resources': len(paths)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--sdist', type=Path, help='Source archive to verify before release')
    parser.add_argument('--wheel', type=Path, help='Built wheel to compare against the source')
    parser.add_argument('--tag', help='Optional release tag; must be VERSION or vVERSION')
    args = parser.parse_args(argv)
    try:
        version = check_source(args.root)
        if args.tag is not None and args.tag not in (version, 'v'+version):
            raise ValueError(f'Release tag {args.tag!r} does not match {version}')
        result = {'version': version, 'source': 'passed', 'publishes': False}
        if args.sdist:
            result.update(check_sdist(args.root, args.sdist))
        if args.wheel:
            result.update(check_wheel(args.root, args.wheel, version))
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f'Release check failed: {exc}\n')
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Version/resource drift is a release failure, not a successful local smoke."""
from pathlib import Path
import tarfile
import zipfile

import pytest

from tools.check_release import LIVE_DOCS, check_sdist, check_source, check_wheel, main


def source(tmp_path):
    (tmp_path/'pyproject.toml').write_text('[project]\nname = "JarvisPLOT"\nversion = "2.1.9"\n')
    (tmp_path/'VERSION').write_text('2.1.9\n')
    for relative, marker in LIVE_DOCS.items():
        path = tmp_path/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(marker+' **2.1.9**\n')
    (tmp_path/'CHANGELOG.md').write_text('# Changelog\n\n## Unreleased\n\n## 2.1.9 \u2014 2026-10-13\n\n## 2.1.8\n')
    module = tmp_path/'jarvisplot'/'version.py'
    module.parent.mkdir()
    module.write_text('VERSION = "2.1.9"\n')
    resource = tmp_path/'jarvisplot'/'manual_cards'/'agent-readme.yaml'
    resource.parent.mkdir()
    resource.write_text('id: agent-readme\n')
    return tmp_path


def wheel(root, *, omit=None, stale=None, pdf=True):
    target = root/'jarvisplot-2.1.9-py3-none-any.whl'
    with zipfile.ZipFile(target, 'w') as archive:
        metadata = 'Name: JarvisPLOT\nVersion: 2.1.9\n'
        if pdf:
            metadata += 'Requires-Dist: reportlab>=4\nRequires-Dist: pypdf>=4\nRequires-Dist: pymupdf>=1.24\n'
        archive.writestr('jarvisplot-2.1.9.dist-info/METADATA', metadata)
        archive.writestr('jarvisplot-2.1.9.dist-info/entry_points.txt', '[console_scripts]\njplot = jarvisplot.client:main\n')
        for path in (root/'jarvisplot').rglob('*'):
            if path.is_file():
                name = path.relative_to(root).as_posix()
                if name != omit:
                    archive.writestr(name, b'stale' if name == stale else path.read_bytes())
    return target


def test_live_source_and_changelog_agree():
    assert check_source(Path(__file__).resolve().parents[1])


def test_source_gate_rejects_version_and_live_doc_drift(tmp_path):
    root = source(tmp_path)
    assert check_source(root) == '2.1.9'
    (root/'VERSION').write_text('2.1.8\n')
    with pytest.raises(ValueError, match='disagree'):
        check_source(root)
    (root/'VERSION').write_text('2.1.9\n')
    # Historical text containing 2.1.9 must not mask a stale live-version line.
    (root/'README.md').write_text('Current source candidate: **2.1.8**\nOld note: 2.1.9\n')
    with pytest.raises(ValueError, match='live-version'):
        check_source(root)


def test_source_gate_requires_current_changelog_entry(tmp_path):
    root = source(tmp_path)
    # An older entry below the latest heading must not satisfy the gate.
    (root/'CHANGELOG.md').write_text('## Unreleased\n\n## 2.1.8 \u2014 2026-10-01\n\n## 2.1.9\n')
    with pytest.raises(ValueError, match='CHANGELOG'):
        check_source(root)
    (root/'CHANGELOG.md').unlink()
    with pytest.raises(OSError):
        check_source(root)


@pytest.mark.parametrize('damage', ['omit', 'stale'])
def test_wheel_gate_rejects_missing_or_stale_packaged_manual(tmp_path, damage):
    root = source(tmp_path)
    name = 'jarvisplot/manual_cards/agent-readme.yaml'
    with pytest.raises(ValueError, match='missing|stale'):
        check_wheel(root, wheel(root, **{damage: name}), '2.1.9')


def test_wheel_and_tag_gates_are_read_only(tmp_path, capsys):
    root = source(tmp_path)
    artifact = wheel(root)
    assert check_wheel(root, artifact, '2.1.9')['modules_and_resources'] == 2
    assert main(['--root', str(root), '--wheel', str(artifact), '--tag', 'v2.1.9']) == 0
    assert '"publishes": false' in capsys.readouterr().out
    with pytest.raises(SystemExit) as failure:
        main(['--root', str(root), '--tag', 'v2.1.8'])
    assert failure.value.code == 1


def test_wheel_requires_reporting_by_default(tmp_path):
    root = source(tmp_path)
    with pytest.raises(ValueError, match='reporting dependencies'):
        check_wheel(root, wheel(root, pdf=False), '2.1.9')


def test_wheel_rejects_unexpected_files(tmp_path):
    root = source(tmp_path)
    artifact = wheel(root)
    with zipfile.ZipFile(artifact, 'a') as archive:
        archive.writestr('jarvisplot/cards/notes.txt', 'local')
    with pytest.raises(ValueError, match='Unexpected wheel file'):
        check_wheel(root, artifact, '2.1.9')


@pytest.mark.parametrize('extra', ['tools/local.py', 'tests/runner.yaml',
                                   'Example/web/figures/nested/data.csv', 'Example/.cache/plot.yaml'])
def test_sdist_rejects_local_files(tmp_path, extra):
    root = source(tmp_path)
    artifact = root/'sample.tar.gz'
    with tarfile.open(artifact, 'w:gz') as archive:
        archive.add(root/'VERSION', arcname='sample/'+extra)
    with pytest.raises(ValueError, match='Unexpected'):
        check_sdist(root, artifact)

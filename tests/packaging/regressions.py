"""Script-only host regressions; original mode must expose the audited PR-head defect.

Configure this directory directly and run ctest --output-on-failure. No engine build,
GPU, model, network, registry change, scheduled task or native executable is required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tarfile
import tempfile
import zipfile


parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--work', type=Path, required=True)
parser.add_argument('--bash', required=True)
parser.add_argument('--powershell', default='')
parser.add_argument('--cmake', required=True)
parser.add_argument('--finding', type=int, required=True)
parser.add_argument('--version', choices=['fixed', 'original'], required=True)
parser.add_argument('--original-ref', default='')
args = parser.parse_args()
root = args.root.resolve()
work = args.work.resolve()
assert work.is_relative_to(root), 'all test artifacts must stay in the checkout'


def source(name):
    if args.version == 'original':
        return subprocess.check_output(['git', 'show', f'{args.original_ref}:{name}'], cwd=root).decode('utf-8')
    return (root / name).read_text(encoding='utf-8')


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')
    return path


def run(command, **kwargs):
    env = os.environ.copy()
    # Windows PowerShell must build its own module path when launched from pwsh.
    env.pop('PSModulePath', None)
    env.pop('PSMODULEPATH', None)
    env.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    env.update(kwargs.pop('env', {}))
    return subprocess.run(command, cwd=tmp, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40, **kwargs)


def ok(result):
    assert result.returncode == 0, result.stdout[-2500:]


def ps_quote(path):
    return "'" + str(path).replace("'", "''") + "'"


def ps(code):
    script = write(tmp / 'driver.ps1', "$ErrorActionPreference = 'Stop'\n" + code +
                   '\nif ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }\n')
    return run([args.powershell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)])


def shell_path(path):
    value = str(path.resolve()).replace('\\', '/')
    if os.name == 'nt':
        value = '/' + value[0].lower() + value[2:]
    return value


def bash(script, *argv, env=None):
    return run([args.bash, shell_path(script), *argv], env=env or {})


def cmake(script):
    return run([args.cmake, '-P', str(write(tmp / 'check.cmake', script))])


def test_1():
    package = tmp / 'package'
    prefix = tmp / 'installed'
    config = prefix / 'config'
    # The original uninstaller recursively removes this prefix. Its resolved path
    # is checked here before invocation, and every artifact is inside the checkout.
    assert prefix.resolve().is_relative_to(work)
    for name in ('install.ps1', 'uninstall.ps1', 'strix-start.ps1', 'smoke.ps1'):
        write(package / name, source('packaging/windows/' + name))
    write(package / 'bin/strix-test.exe', 'installed executable fixture')
    write(package / 'bin/strix-modified.exe', 'original bytes')
    write(package / 'share/strix/support/build-test.txt', 'host fixture')
    for name in ('serve.args', 'devices.example.toml'):
        write(package / 'etc/strix' / name, source('packaging/windows/' + name))
    write(package / 'etc/strix/serve.toml', source('packaging/serve.toml'))
    write(prefix / 'existing.txt', 'pre-existing data')
    write(config / 'serve.args', 'user settings')
    command = f'& {ps_quote(package / "install.ps1")} -Prefix {ps_quote(prefix)} -ConfigDir {ps_quote(config)}\n'
    ok(ps(command))
    # Reinstall exercises ownership retention without adopting added content.
    ok(ps(command))
    write(prefix / 'model.gguf', 'user model')
    write(prefix / 'bin/strix-modified.exe', 'user modification')
    result = ps('function Get-ScheduledTask {}\n' +
                f'& {ps_quote(package / "uninstall.ps1")} -Prefix {ps_quote(prefix)}\n')
    ok(result)
    for name, content in [('existing.txt', 'pre-existing data'), ('model.gguf', 'user model'),
                          ('config/serve.args', 'user settings'), ('bin/strix-modified.exe', 'user modification')]:
        path = prefix / name
        assert path.is_file() and path.read_text() == content, f'uninstall lost {name}'
    assert not (prefix / 'bin/strix-test.exe').exists(), 'owned executable not removed'
    assert not (prefix / 'share').exists(), 'empty owned directories not removed'
    # A colliding pre-existing executable must survive installation too.
    write(prefix / 'bin/strix-test.exe', 'pre-existing executable')
    assert ps(command).returncode != 0
    assert (prefix / 'bin/strix-test.exe').read_text() == 'pre-existing executable'


def test_2():
    unit = source('packaging/linux/strix.service.in')
    command = next(line.split('=', 1)[1] for line in unit.splitlines() if line.startswith('ExecStart='))
    argv = shlex.split(command.replace('@STRIX_PKG_BINDIR@', '/usr/bin')
                              .replace('@STRIX_PKG_SYSCONFDIR@', '/etc/strix')
                              .replace('${STRIX_MODEL}', 'model.gguf')
                              .replace('$STRIX_SERVE_ARGS', ''))
    # Contract check of the actual installed command, without loading a model.
    assert argv[0] == '/usr/bin/strix', f'service does not use unified strix entrypoint: {argv[0]}'
    assert argv[1] == 'serve', f'service does not invoke serve subcommand: {argv}'
    assert '--serve-config' in argv, 'service does not pass --serve-config'
    cfg_idx = argv.index('--serve-config')
    assert cfg_idx + 1 < len(argv) and argv[cfg_idx + 1] == '/etc/strix/serve.toml'


def test_3():
    packaging = source('packaging/StrixPackaging.cmake')
    block = packaging.split('    # DEB\n', 1)[1].split('    # RPM:', 1)[0]
    # Simulate the Debian database on this host, executing the actual dependency rules.
    block = block.replace('EXISTS "/etc/debian_version"', 'TRUE')
    header = '''cmake_minimum_required(VERSION 3.24)
macro(find_program)
endmacro()
set(STRIX_PACKAGE_BACKEND hip)
set(STRIX_DPKG_DEB present)
set(_strix_pkg_generators TGZ DEB)
'''
    extra_checks = ''
    if args.version == 'fixed':
        extra_checks = '''
if(NOT CPACK_DEBIAN_HIP_PACKAGE_DEPENDS MATCHES "^strix-core, strix-tools, ")
    message(FATAL_ERROR "HIP DEB missing strix-core, strix-tools dependency")
endif()
if(NOT CPACK_DEBIAN_CUDA_PACKAGE_DEPENDS STREQUAL "strix-core, strix-tools")
    message(FATAL_ERROR "CUDA DEB missing strix-core, strix-tools dependency")
endif()
if(NOT CPACK_DEBIAN_HIP_PACKAGE_SUGGESTS STREQUAL "strix-docs")
    message(FATAL_ERROR "HIP DEB suggests should only list strix-docs")
endif()
'''
    result = cmake(header + 'set(STRIX_DPKG_SHLIBDEPS present)\n' + block + '''
if(NOT CPACK_DEBIAN_HIP_PACKAGE_SHLIBDEPS)
    message(FATAL_ERROR "HIP ABI scan disabled")
endif()
if(CPACK_DEBIAN_HIP_PACKAGE_DEPENDS MATCHES "libc6|libstdc|libgcc-s1")
    message(FATAL_ERROR "unversioned runtimes replace the ABI scan")
endif()
''' + extra_checks)
    ok(result)
    missing = cmake(header + 'set(STRIX_PACKAGING ON)\nset(STRIX_DPKG_SHLIBDEPS FALSE)\n' + block)
    assert missing.returncode != 0 and 'HIP DEBs require' in missing.stdout
    # A development configure without the shlibs scan drops the HIP DEB generator instead of failing.
    development = cmake(header + 'set(STRIX_DPKG_SHLIBDEPS FALSE)\n' + block + '''
if("DEB" IN_LIST _strix_pkg_generators OR NOT "TGZ" IN_LIST _strix_pkg_generators)
    message(FATAL_ERROR "development configure kept the HIP DEB generator")
endif()
''')
    ok(development)


def metadata(ds=True):
    # Execute the production CMake metadata generator with installation stubbed out.
    packaging = source('packaging/StrixPackaging.cmake')
    begin = packaging.find('    # Launcher and smoke share')
    if begin < 0:
        # Original artifacts had no metadata. Do not invent it in the fixture.
        return
    block = packaging[begin:packaging.index('    install(FILES "${_strix_pkg_dir}/windows/smoke.ps1"', begin)]
    dest = tmp / 'package/share/strix/support'
    dest.mkdir(parents=True, exist_ok=True)
    ok(cmake('cmake_minimum_required(VERSION 3.24)\nmacro(install)\nendmacro()\n' +
             f'set(_strix_pkg_out "{dest.as_posix()}")\nset(STRIX_CUDA_DS41_ONLY {"ON" if ds else "OFF"})\n' + block))


def test_4():
    package = tmp / 'package'
    config = package / 'config'
    write(config / 'serve.args', source('packaging/windows/serve.args'))
    write(package / 'bin/strix-cuda-ds41-replica.exe', 'not executed')
    metadata()
    # Run the launcher's real argument parser and selection, stopping before device or process work.
    launcher = source('packaging/windows/strix-start.ps1').split('$devices =', 1)[0]
    launcher += '\n@{binary=$Binary; argv=@($argv)} | ConvertTo-Json -Compress\n'
    path = write(package / 'select.ps1', launcher)
    result = ps(f'& {ps_quote(path)} -ConfigDir {ps_quote(config)}\n')
    ok(result)
    selection = json.loads(result.stdout)
    assert selection['binary'] == 'strix-cuda-ds41-replica'
    assert '--bind' not in selection['argv'] and '--port' not in selection['argv']


def package_checker():
    workflow = source('.github/workflows/packages.yml')
    if args.version == 'fixed':
        check = 'bash packaging/smoke.sh --check-packages build/pkg-host'
        assert check in (line.strip() for line in workflow.splitlines())
        return write(tmp / 'check-packages.sh', check + '\n')
    start = workflow.index('      - name: Inspect package contents')
    end = workflow.index('\n      - name:', start + 1)
    lines = workflow[start:end].split('        run: |\n', 1)[1].splitlines()
    return write(tmp / 'check-packages.sh', '\n'.join(line[10:] for line in lines) + '\n')


def test_5():
    # Run the actual CI inspection step with deterministic archive-listing tools.
    checker = package_checker()
    write(tmp / 'packaging/smoke.sh', source('packaging/smoke.sh'))
    directory = tmp / 'build/pkg-host'
    names = ['strix-core.deb', 'strix-tools.deb', 'strix-core.rpm', 'strix-core.tar.gz']
    for name in names:
        write(directory / name, 'usr/bin/strix-tool\n')
    mock = tmp / 'mock-bin'
    for tool in ('dpkg-deb', 'rpm', 'tar'):
        path = write(mock / tool, '''#!/usr/bin/env bash
if [ "$#" -ne 2 ]; then exit 2; fi
case "$1" in -I|-qip) echo metadata; exit 0;; esac
if grep -q BROKEN "$2"; then exit 3; fi
cat "$2"
''')
        path.chmod(0o755)
    env = {'PATH': str(mock) + os.pathsep + os.environ['PATH']}
    ok(bash(checker, env=env))
    for name in names:
        archive = directory / name
        write(archive, 'usr/share/strix/lab/private.txt\n')
        assert bash(checker, env=env).returncode != 0, f'forbidden content accepted in {name}'
        write(archive, 'BROKEN\n')
        assert bash(checker, env=env).returncode != 0, f'listing error accepted in {name}'
        write(archive, 'usr/bin/strix-tool\n')


def test_6():
    script = write(tmp / 'smoke.sh', source('packaging/smoke.sh'))
    prefix = tmp / 'image/usr'
    (prefix / 'bin').mkdir(parents=True)
    manifest = prefix / 'share/strix/support/executables-tools.txt'
    write(manifest, 'strix-bitcalc-cmp\n')
    tool = write(prefix / 'bin/strix-bitcalc-cmp', '#!/usr/bin/env bash\necho "ModuleNotFoundError: No module named numpy" >&2\nexit 1\n')
    tool.chmod(0o755)
    command = ['--root', shell_path(tmp / 'image')]
    assert bash(script, *command).returncode != 0, 'missing numpy accepted as a successful load'
    write(tool, '#!/usr/bin/env bash\necho "usage: strix-bitcalc-cmp"\nexit 0\n')
    ok(bash(script, *command))
    write(tool, '#!/usr/bin/env bash\necho "unexpected failure" >&2\nexit 1\n')
    assert bash(script, *command).returncode != 0, 'arbitrary nonempty error accepted'
    write(tool, '#!/usr/bin/env bash\necho "usage: strix-bitcalc-cmp FILE" >&2\nexit 2\n')
    ok(bash(script, *command))
    for code in (1, 3, 64):
        write(tool, f'#!/usr/bin/env bash\necho "usage: strix-bitcalc-cmp FILE" >&2\nexit {code}\n')
        ok(bash(script, *command))
    for message, code in (('usage: another-tool FILE', 1),
                          ('failure\\nusage: strix-bitcalc-cmp FILE', 1),
                          ('usage: strix-bitcalc-cmp FILE', 124),
                          ('usage: strix-bitcalc-cmp FILE', 139),
                          ('usage: strix-bitcalc-cmp FILE\\nImportError: broken', 1)):
        write(tool, f'#!/usr/bin/env bash\nprintf "{message}\\n" >&2\nexit {code}\n')
        assert bash(script, *command).returncode != 0, (message, code)
    nohelp_manifest = write(manifest.with_name('without-help-tools.txt'),
                            'strix-inspect-gguf\nstrix-model-describe\nstrix-model-manifest\n')
    for name in nohelp_manifest.read_text().splitlines():
        nohelp_tool = prefix / 'bin' / name
        write(manifest, f'strix-bitcalc-cmp\n{name}\n')
        write(tool, '#!/usr/bin/env bash\necho "usage: strix-bitcalc-cmp"\n')
        for code in (1, 2):
            write(nohelp_tool, f'#!/usr/bin/env bash\n[ "$#" -eq 0 ] || exit 99\necho "model required" >&2\nexit {code}\n')
            nohelp_tool.chmod(0o755)
            ok(bash(script, *command))
        for message, code in (('', 1), ('model required', 0), ('failure', 3),
                              ('failure', 124), ('failure', 139),
                              ('error while loading shared libraries', 1)):
            write(nohelp_tool, f'#!/usr/bin/env bash\nprintf "{message}" >&2\nexit {code}\n')
            assert bash(script, *command).returncode != 0, (name, message, code)
        nohelp_tool.unlink()
    nohelp_manifest.unlink()
    write(manifest, 'strix-bitcalc-cmp\n')
    tool.unlink()
    assert bash(script, *command).returncode != 0, 'missing expected executable accepted'
    manifest.unlink()
    assert bash(script, *command).returncode != 0, 'empty bin accepted'


def test_7():
    package = tmp / 'package'
    write(package / 'bin/strix-cuda-ds41-replica.exe', 'not executed')
    manifest = package / 'share/strix/support/executables-cuda.txt'
    write(manifest, 'strix-cuda-ds41-replica.exe\n')
    path = write(package / 'smoke.ps1', source('packaging/windows/smoke.ps1'))
    metadata()
    log = tmp / 'processes.txt'
    # No executable is launched: emulate the process API and record its actual argv.
    mocks = '''function Start-Process {
param($FilePath, $ArgumentList, $RedirectStandardOutput, $RedirectStandardError,
      [switch]$NoNewWindow, [switch]$PassThru, $WindowStyle)
Add-Content -LiteralPath LOG_PATH -Value "$FilePath $ArgumentList"
if ($RedirectStandardOutput) { Set-Content -LiteralPath $RedirectStandardOutput -Value 'usage: fixture' }
if ($RedirectStandardError) { Set-Content -LiteralPath $RedirectStandardError -Value '' }
$p = [pscustomobject]@{ ExitCode = 0; HasExited = $true }
$p | Add-Member ScriptMethod WaitForExit { param($ms) return $true }
$p | Add-Member ScriptMethod Kill {}
return $p
}
'''.replace('LOG_PATH', ps_quote(log))
    result = ps(mocks + f'& {ps_quote(path)} -Prefix {ps_quote(package)} -EffectiveConfigArgs fixture\n')
    ok(result)
    calls = log.read_text(encoding='utf-8-sig')
    assert 'strix-cuda-ds41-replica.exe fixture --print-config' in calls, 'DeepSeek inspection skipped'
    health = ps(mocks + f'& {ps_quote(path)} -Prefix {ps_quote(package)} -ServeArgs fixture\n')
    assert health.returncode != 0 and 'no installed HTTP server' in health.stdout, health.stdout
    (package / 'bin/strix-cuda-ds41-replica.exe').unlink()
    missing = ps(mocks + f'& {ps_quote(path)} -Prefix {ps_quote(package)} -EffectiveConfigArgs fixture\n')
    assert missing.returncode != 0, 'explicit inspection without a server skipped'
    # Qwen inspection must reach the executable with its supported CLI option.
    metadata(ds=False)
    write(package / 'bin/strix-cuda-qwen-serve.exe', 'not executed')
    write(manifest, 'strix-cuda-qwen-serve.exe\n')
    inspected = ps(mocks + f'& {ps_quote(path)} -Prefix {ps_quote(package)} -EffectiveConfigArgs fixture\n')
    ok(inspected)
    assert 'strix-cuda-qwen-serve.exe fixture --print-effective-config' in log.read_text(encoding='utf-8-sig')


def test_9():
    package, prefix, config = tmp / 'package', tmp / 'installed', tmp / 'config'
    installer = write(package / 'install.ps1', source('packaging/windows/install.ps1'))
    for name in ('a', 'b'):
        write(package / f'bin/strix-{name}.exe', f'payload {name}')
    for name in ('serve.toml', 'serve.args', 'devices.example.toml'):
        write(package / 'etc/strix' / name, 'configuration fixture')
    command = f'& {ps_quote(installer)} -Prefix {ps_quote(prefix)} -ConfigDir {ps_quote(config)}\n'
    copy_failure = '''$script:copies = 0
function Copy-Item {
param($LiteralPath, $Path, $Destination, [switch]$Force)
$script:copies++
if ($script:copies -eq 2) { throw 'injected second-copy failure' }
if ($LiteralPath) { Microsoft.PowerShell.Management\\Copy-Item -LiteralPath $LiteralPath -Destination $Destination -Force:$Force }
else { Microsoft.PowerShell.Management\\Copy-Item -Path $Path -Destination $Destination -Force:$Force }
}
'''
    failed = ps(copy_failure + command)
    assert failed.returncode != 0 and 'injected second-copy failure' in failed.stdout
    assert not list((prefix / 'bin').glob('*.exe')), 'failed copy left unowned payload'
    ok(ps(command))
    manifest = prefix / 'install-manifest.json'
    old_manifest = manifest.read_bytes()
    old_payload = {p.name: p.read_bytes() for p in (prefix / 'bin').glob('*.exe')}
    write(package / 'bin/strix-a.exe', 'upgraded a')
    assert ps(copy_failure + command).returncode != 0
    assert manifest.read_bytes() == old_manifest, 'failed upgrade changed ownership'
    assert {p.name: p.read_bytes() for p in (prefix / 'bin').glob('*.exe')} == old_payload
    # Failure while preparing the new manifest must restore the whole old payload.
    manifest_failure = '''function Set-Content {
param($LiteralPath, $Path, $Value, [Parameter(ValueFromPipeline=$true)]$InputObject)
process {
if ($LiteralPath -like '*manifest.json') { throw 'injected manifest failure' }
Microsoft.PowerShell.Management\\Set-Content -Path $Path -Value $Value
}
}
'''
    failed = ps(manifest_failure + command)
    assert failed.returncode != 0 and 'injected manifest failure' in failed.stdout
    assert manifest.read_bytes() == old_manifest
    assert {p.name: p.read_bytes() for p in (prefix / 'bin').glob('*.exe')} == old_payload
    ok(ps(command))
    # OS integration fails after commit; a normal reinstall must still succeed.
    failed = ps("function New-ScheduledTaskAction { throw 'injected task failure' }\n" + command.rstrip() + ' -RegisterTask\n')
    assert failed.returncode != 0 and 'injected task failure' in failed.stdout
    ok(ps(command))
    invalid_config = write(tmp / 'config-file', 'existing file')
    fresh = tmp / 'fresh'
    failed = ps(f'& {ps_quote(installer)} -Prefix {ps_quote(fresh)} -ConfigDir {ps_quote(invalid_config)}\n')
    assert failed.returncode != 0
    assert not fresh.exists(), 'invalid ConfigDir mutated the prefix'


def test_10():
    package = tmp / 'package'
    script = write(package / 'smoke.ps1', source('packaging/windows/smoke.ps1'))
    manifest = write(package / 'share/strix/support/executables-cuda.txt', 'strix-a.exe\nstrix-b.exe\n')
    a = write(package / 'bin/strix-a.exe', 'never executed')
    b = write(package / 'bin/strix-b.exe', 'never executed')
    mocks = '''function Start-Process {
param($FilePath, $ArgumentList, $RedirectStandardOutput, $RedirectStandardError,
      [switch]$NoNewWindow, [switch]$PassThru)
Set-Content -LiteralPath $RedirectStandardOutput -Value 'usage: fixture'
Set-Content -LiteralPath $RedirectStandardError -Value ''
$p = [pscustomobject]@{ ExitCode = 0 }
$p | Add-Member ScriptMethod WaitForExit { param($ms) return $true }
return $p
}
'''
    command = mocks + f'& {ps_quote(script)} -Prefix {ps_quote(package)}\n'
    ok(ps(command))
    b.unlink()
    assert ps(command).returncode != 0, 'missing one expected executable accepted'
    a.unlink()
    assert ps(command).returncode != 0, 'missing all expected executables accepted'
    write(manifest, '')
    assert ps(command).returncode != 0, 'empty expected-executable manifest accepted'
    manifest.unlink()
    assert ps(command).returncode != 0, 'missing expected-executable manifest accepted'


def test_8():
    matrix = write(tmp / 'support.cmake', source('packaging/StrixSupportMatrix.cmake'))
    script = f'''cmake_minimum_required(VERSION 3.24)
include("{matrix.as_posix()}")
function(check system processor backend arch expected)
    set(CMAKE_SYSTEM_NAME "${{system}}")
    set(CMAKE_SYSTEM_PROCESSOR "${{processor}}")
    strix_support_status("${{backend}}" "${{arch}}" actual)
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "${{system}}/${{processor}}/${{backend}}/${{arch}}: ${{actual}}, wanted ${{expected}}")
    endif()
endfunction()
check(Linux x86_64 cuda 120 unqualified)
check(Windows AMD64 cuda 120 qualified)
check(Windows AMD64 cuda 120a-real qualified)
check(Windows AMD64 cuda sm_120-real qualified)
check(Windows ARM64 cuda 120 unqualified)
check(Windows AMD64 cuda 89 unqualified)
check(Linux x86_64 hip gfx1151 qualified)
check(Windows AMD64 hip gfx1151 unqualified)
check(Linux x86_64 hip gfx950 unqualified)
'''
    ok(cmake(script))


def test_11():
    floor = 'Ubuntu 24.04 (glibc 2.39, libstdc++6 14.2.0-4ubuntu2~24.04)'
    config = write(tmp / 'fixture' / 'CMakeLists.txt', f'''cmake_minimum_required(VERSION 3.24)
project(PackageReceipt VERSION 0.1.0 LANGUAGES NONE)
set(CMAKE_INSTALL_LIBDIR lib)
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(STRIX_HIP_ARCHS gfx1151 gfx950)
include("{(root / 'packaging/StrixPackaging.cmake').as_posix()}")
''')
    for mode, options in [('host', []), ('hip', ['-DSTRIX_ENABLE_HIP_RUNTIME=ON'])]:
        build = tmp / mode
        ok(run([args.cmake, '-S', str(config.parent), '-B', str(build),
                f'-DSTRIX_PACKAGE_ABI_FLOOR={floor}', *options]))
        receipt = (build / 'packaging' / f'build-{mode}.txt').read_text(encoding='utf-8')
        cpack = (build / 'CPackConfig.cmake').read_text(encoding='utf-8')
        if mode == 'host':
            assert f'abi-floor: {floor}\n' in receipt
            assert cpack.count(f'Build ABI floor: {floor}.') == 3
        else:
            assert 'abi-floor:' not in receipt and 'Build ABI floor:' not in cpack

    manifest = tmp / 'hip' / 'packaging' / 'hip-archs.txt'
    assert manifest.read_text(encoding='utf-8').splitlines() == [
        'gfx1151: qualified', 'gfx950: unqualified']
    packages = tmp / 'packages'
    expected = {}
    for component in ('core', 'tools', 'docs', 'hip'):
        for suffix in ('_0.1.0-1_amd64.deb', '-0.1.0-1.x86_64.rpm', '-0.1.0-1-linux-x86_64.tar.gz'):
            name = f'strix-{component}{suffix}'
            package = write(packages / name, name)
            if component == 'hip' and suffix.endswith('.tar.gz'):
                with tarfile.open(package, 'w:gz') as archive:
                    archive.add(manifest, arcname='usr/share/strix/support/hip-archs.txt')
            expected[name] = hashlib.sha256(package.read_bytes()).hexdigest()

    release = root / 'packaging' / 'release-assets.sh'
    ok(bash(release, shell_path(packages)))
    checksum_lines = (packages / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    assert checksum_lines == [f'{digest} *{name}' for name, digest in expected.items()], checksum_lines
    notes = (packages / 'release-notes.md').read_text(encoding='utf-8')
    assert notes.splitlines() == (['## Packages'] + [f'- `{name}`' for name in expected] +
                                   ['', '## Qualified targets', '- HIP gfx1151: qualified'])
    extra = write(packages / 'strix-extra_0.1.0-1_amd64.deb', 'unexpected')
    result = bash(release, shell_path(packages))
    assert result.returncode != 0 and 'Unexpected package' in result.stdout
    extra.unlink()
    (packages / 'strix-core_0.1.0-1_amd64.deb').unlink()
    result = bash(release, shell_path(packages))
    assert result.returncode != 0 and 'strix-core' in result.stdout

    # CUDA Linux + Windows release artifacts accepted, partial CUDA Linux and unexpected ZIP rejected.
    cuda_packages = tmp / 'packages-cuda'
    cuda_expected = {}
    cuda_manifest_linux = write(tmp / 'cuda-linux-archs.txt', '120: unqualified\n')
    cuda_manifest_win = write(tmp / 'cuda-win-archs.txt', '120: qualified\n')
    for component in ('core', 'tools', 'docs', 'hip', 'cuda'):
        for suffix in ('_0.1.0-1_amd64.deb', '-0.1.0-1.x86_64.rpm', '-0.1.0-1-linux-x86_64.tar.gz'):
            name = f'strix-{component}{suffix}'
            package = write(cuda_packages / name, name)
            if component == 'hip' and suffix.endswith('.tar.gz'):
                with tarfile.open(package, 'w:gz') as archive:
                    archive.add(manifest, arcname='usr/share/strix/support/hip-archs.txt')
            elif component == 'cuda' and suffix.endswith('.tar.gz'):
                with tarfile.open(package, 'w:gz') as archive:
                    archive.add(cuda_manifest_linux, arcname='usr/share/strix/support/cuda-archs.txt')
            cuda_expected[name] = hashlib.sha256(package.read_bytes()).hexdigest()
    win_zip_name = 'strix-cuda-0.1.0-windows-x86_64.zip'
    win_zip = cuda_packages / win_zip_name
    with zipfile.ZipFile(win_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(cuda_manifest_win, 'strix-cuda-0.1.0-windows-x86_64/share/strix/support/cuda-archs.txt')
    cuda_expected[win_zip_name] = hashlib.sha256(win_zip.read_bytes()).hexdigest()

    ok(bash(release, shell_path(cuda_packages)))
    cuda_checksums = (cuda_packages / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    assert cuda_checksums == [f'{digest} *{name}' for name, digest in cuda_expected.items()], cuda_checksums
    cuda_notes = (cuda_packages / 'release-notes.md').read_text(encoding='utf-8').splitlines()
    assert cuda_notes == (['## Packages'] + [f'- `{name}`' for name in cuda_expected] +
                          ['', '## Qualified targets', '- HIP gfx1151: qualified', '- CUDA 120: qualified']), cuda_notes

    extra_zip = write(cuda_packages / 'strix-extra-0.1.0-windows-x86_64.zip', 'unexpected')
    result = bash(release, shell_path(cuda_packages))
    assert result.returncode != 0 and 'Unexpected package' in result.stdout
    extra_zip.unlink()

    (cuda_packages / 'strix-cuda-0.1.0-1.x86_64.rpm').unlink()
    result = bash(release, shell_path(cuda_packages))
    assert result.returncode != 0 and 'strix-cuda' in result.stdout

    # package-targets.sh supports cuda-full mode.
    cuda_full_receipt = write(tmp / 'build-cuda-full.txt',
                              'executables:\n  core:strix\n  cuda:strix-cuda-qwen35-decode\n  cuda:strix-cuda-nemotron-cascade3\n')
    targets_res = bash(root / 'packaging' / 'package-targets.sh', shell_path(cuda_full_receipt), 'cuda-full')
    ok(targets_res)
    assert targets_res.stdout.splitlines() == ['strix-cuda-qwen35-decode', 'strix-cuda-nemotron-cascade3'], targets_res.stdout

    # package.cmd keeps ARCHS=120 default.
    pkg_cmd = (root / 'packaging' / 'windows' / 'package.cmd').read_text(encoding='utf-8')
    assert 'if "%ARCHS%"=="" set "ARCHS=120"' in pkg_cmd


def test_12():
    """Windows CUDA unified bundle merge and side-by-side qwen + ds41 install/uninstall."""
    def make_flavor(root_dir, flavor, exe_name, server_json, shared_core_bytes):
        for name in ('install.ps1', 'uninstall.ps1', 'strix-start.ps1', 'smoke.ps1'):
            write(root_dir / name, source('packaging/windows/' + name))
        for name in ('serve.args', 'devices.example.toml'):
            write(root_dir / 'etc/strix' / name, source('packaging/windows/' + name))
        write(root_dir / 'etc/strix/serve.toml', source('packaging/serve.toml'))
        write(root_dir / 'bin/strix.exe', shared_core_bytes)
        write(root_dir / 'bin/msvcp140.dll', 'shared-msvc-runtime-bytes')
        write(root_dir / 'bin' / exe_name, f'{flavor}-binary-bytes')
        write(root_dir / 'share/strix/support/executables-core.txt', 'strix.exe\n')
        write(root_dir / 'share/strix/support/executables-cuda.txt', f'{exe_name}\n')
        write(root_dir / 'share/strix/support/without-help-cuda.txt', '')
        write(root_dir / 'share/strix/support/cuda-archs.txt', '120: qualified\n')
        write(root_dir / 'share/strix/support/server.json', server_json + '\n')
        write(root_dir / 'share/strix/support/build-cuda.txt',
              'format: strix-package-build/1\n'
              'version: 0.1.0-0.gitdeadbeef0000\n'
              'revision: deadbeef00001111222233334444555566667777\n'
              f'build-mode: cuda-{flavor}\n'
              'archs:\n'
              '  120: qualified\n'
              'qualified: tuning and numerics measured on that hardware; unqualified: compiled only\n'
              'executables:\n'
              '  core:strix\n'
              f'  cuda:{exe_name[:-4]}\n')

    qwen_dir = tmp / 'pkg-qwen'
    ds41_dir = tmp / 'pkg-ds41'
    qwen_meta = '{"binary":"strix-cuda-qwen-serve","inspect":"--print-effective-config","health":true}'
    ds41_meta = '{"binary":"strix-cuda-ds41-replica","inspect":"--print-config","health":false}'
    make_flavor(qwen_dir, 'qwen', 'strix-cuda-qwen-serve.exe', qwen_meta, 'strix-core-build-qwen')
    make_flavor(ds41_dir, 'ds41', 'strix-cuda-ds41-replica.exe', ds41_meta, 'strix-core-build-ds41')

    smoke_mocks = '''function Start-Process {
param($FilePath, $ArgumentList, $RedirectStandardOutput, $RedirectStandardError,
      [switch]$NoNewWindow, [switch]$PassThru)
Set-Content -LiteralPath $RedirectStandardOutput -Value 'usage: fixture'
Set-Content -LiteralPath $RedirectStandardError -Value ''
$p = [pscustomobject]@{ ExitCode = 0 }
$p | Add-Member ScriptMethod WaitForExit { param($ms) return $true }
return $p
}
'''

    # 1. Side-by-side install in both orders (qwen -> ds41 and ds41 -> qwen).
    for label, first, second in [('qwen-then-ds41', qwen_dir, ds41_dir),
                                 ('ds41-then-qwen', ds41_dir, qwen_dir)]:
        prefix = tmp / f'installed-{label}'
        config = tmp / f'config-{label}'
        # Pre-existing unowned file with identical SHA-256 must be preserved without aborting or adoption.
        write(prefix / 'bin/msvcp140.dll', 'shared-msvc-runtime-bytes')
        ok(ps(f'& {ps_quote(first / "install.ps1")} -Prefix {ps_quote(prefix)} -ConfigDir {ps_quote(config)}\n'))
        ok(ps(f'& {ps_quote(second / "install.ps1")} -Prefix {ps_quote(prefix)} -ConfigDir {ps_quote(config)}\n'))
        assert (prefix / 'bin/strix-cuda-qwen-serve.exe').is_file()
        assert (prefix / 'bin/strix-cuda-ds41-replica.exe').is_file()
        exes = (prefix / 'share/strix/support/executables-cuda.txt').read_text(encoding='utf-8').splitlines()
        assert set(exes) == {'strix-cuda-qwen-serve.exe', 'strix-cuda-ds41-replica.exe'}, exes
        meta = json.loads((prefix / 'share/strix/support/server.json').read_text(encoding='utf-8'))
        assert meta['binary'] == 'strix-cuda-qwen-serve' and meta['health'] is True, meta
        receipt = (prefix / 'share/strix/support/build-cuda.txt').read_text(encoding='utf-8')
        assert 'build-mode: cuda-all\n' in receipt
        assert 'cuda:strix-cuda-qwen-serve' in receipt and 'cuda:strix-cuda-ds41-replica' in receipt
        assert (prefix / 'share/strix/support/build-cuda-qwen.txt').is_file()
        assert (prefix / 'share/strix/support/build-cuda-ds41.txt').is_file()
        # Smoke test must check all merged executables.
        ok(ps(smoke_mocks + f'& {ps_quote(prefix / "smoke.ps1")} -Prefix {ps_quote(prefix)}\n'))
        # Uninstall must remove all owned files while keeping pre-existing unowned msvcp140.dll.
        ok(ps('function Get-ScheduledTask {}\n' +
              f'& {ps_quote(prefix / "uninstall.ps1")} -Prefix {ps_quote(prefix)}\n'))
        assert not (prefix / 'bin/strix-cuda-qwen-serve.exe').exists()
        assert not (prefix / 'bin/strix-cuda-ds41-replica.exe').exists()
        assert not (prefix / 'share').exists()
        assert (prefix / 'bin/msvcp140.dll').read_text(encoding='utf-8') == 'shared-msvc-runtime-bytes'

    # 2. Unified bundle via packaging/windows/merge-bundle.ps1.
    def zip_dir(src_dir, top_name, zip_path):
        with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(src_dir.rglob('*')):
                if item.is_file():
                    zf.write(item, f'{top_name}/{item.relative_to(src_dir).as_posix()}')

    qwen_zip = tmp / 'strix-cuda-qwen-0.1.0-windows-x86_64.zip'
    ds41_zip = tmp / 'strix-cuda-ds41-0.1.0-windows-x86_64.zip'
    zip_dir(qwen_dir, 'strix-cuda-qwen-0.1.0-windows-x86_64', qwen_zip)
    zip_dir(ds41_dir, 'strix-cuda-ds41-0.1.0-windows-x86_64', ds41_zip)
    out_dir = tmp / 'merged-out'
    merger = root / 'packaging/windows/merge-bundle.ps1'
    ok(ps(f'& {ps_quote(merger)} -QwenZip {ps_quote(qwen_zip)} -Ds41Zip {ps_quote(ds41_zip)} -OutDir {ps_quote(out_dir)}\n'))
    unified_zip = out_dir / 'strix-cuda-0.1.0-windows-x86_64.zip'
    unified_sha = out_dir / 'strix-cuda-0.1.0-windows-x86_64.zip.sha256'
    assert unified_zip.is_file() and unified_sha.is_file()
    expected_sha = hashlib.sha256(unified_zip.read_bytes()).hexdigest()
    assert unified_sha.read_text(encoding='utf-8').strip() == f'{expected_sha}  strix-cuda-0.1.0-windows-x86_64.zip'
    extracted = tmp / 'extracted-unified'
    with zipfile.ZipFile(unified_zip) as zf:
        zf.extractall(extracted)
    bundle_root = extracted / 'strix-cuda-0.1.0-windows-x86_64'
    unified_prefix = tmp / 'installed-unified'
    unified_config = tmp / 'config-unified'
    ok(ps(f'& {ps_quote(bundle_root / "install.ps1")} -Prefix {ps_quote(unified_prefix)} -ConfigDir {ps_quote(unified_config)}\n'))
    ok(ps(smoke_mocks + f'& {ps_quote(unified_prefix / "smoke.ps1")} -Prefix {ps_quote(unified_prefix)}\n'))
    ok(ps('function Get-ScheduledTask {}\n' +
          f'& {ps_quote(unified_prefix / "uninstall.ps1")} -Prefix {ps_quote(unified_prefix)}\n'))
    assert not unified_prefix.exists()

    # Conflicting non-bin file with different bytes must be rejected by merge-bundle.ps1.
    write(ds41_dir / 'etc/strix/serve.toml', 'conflicting-serve-toml')
    bad_ds41_zip = tmp / 'strix-cuda-ds41-bad.zip'
    zip_dir(ds41_dir, 'strix-cuda-ds41-0.1.0-windows-x86_64', bad_ds41_zip)
    conflict = ps(f'& {ps_quote(merger)} -QwenZip {ps_quote(qwen_zip)} -Ds41Zip {ps_quote(bad_ds41_zip)} -OutDir {ps_quote(out_dir)}\n')
    assert conflict.returncode != 0 and 'conflicting file' in conflict.stdout

    # 3. Generalized multi-family merge via -Archives (3 archives: qwen + ds41 + full).
    full_dir = tmp / 'pkg-full'
    full_meta = '{"binary":"strix-cuda-nemotron-cascade3","inspect":"--help","health":false}'
    make_flavor(full_dir, 'full', 'strix-cuda-nemotron-cascade3.exe', full_meta, 'strix-core-build-full')
    write(full_dir / 'bin/strix-h3-image-cuda.exe', 'h3-binary-bytes')
    write(full_dir / 'share/strix/support/executables-cuda.txt',
          'strix-cuda-nemotron-cascade3.exe\nstrix-h3-image-cuda.exe\n')
    full_zip = tmp / 'strix-cuda-full-0.1.0-windows-x86_64.zip'
    zip_dir(full_dir, 'strix-cuda-full-0.1.0-windows-x86_64', full_zip)
    out_all_dir = tmp / 'merged-all-out'
    ok(ps(f'& {ps_quote(merger)} -Archives @({ps_quote(qwen_zip)}, {ps_quote(ds41_zip)}, {ps_quote(full_zip)}) '
          f'-OutDir {ps_quote(out_all_dir)}\n'))
    all_zip = out_all_dir / 'strix-cuda-0.1.0-windows-x86_64.zip'
    all_sha = out_all_dir / 'strix-cuda-0.1.0-windows-x86_64.zip.sha256'
    assert all_zip.is_file() and all_sha.is_file()
    extracted_all = tmp / 'extracted-all'
    with zipfile.ZipFile(all_zip) as zf:
        zf.extractall(extracted_all)
    all_root = extracted_all / 'strix-cuda-0.1.0-windows-x86_64'
    all_exes = (all_root / 'share/strix/support/executables-cuda.txt').read_text(encoding='utf-8').splitlines()
    assert set(all_exes) == {
        'strix-cuda-qwen-serve.exe',
        'strix-cuda-ds41-replica.exe',
        'strix-cuda-nemotron-cascade3.exe',
        'strix-h3-image-cuda.exe',
    }, all_exes
    all_meta = json.loads((all_root / 'share/strix/support/server.json').read_text(encoding='utf-8'))
    assert all_meta['binary'] == 'strix-cuda-qwen-serve' and all_meta['health'] is True, all_meta
    all_receipt = (all_root / 'share/strix/support/build-cuda.txt').read_text(encoding='utf-8')
    assert 'build-mode: cuda-all\n' in all_receipt
    assert (all_root / 'share/strix/support/build-cuda-qwen.txt').is_file()
    assert (all_root / 'share/strix/support/build-cuda-ds41.txt').is_file()
    assert (all_root / 'share/strix/support/build-cuda-full.txt').is_file()
    all_prefix = tmp / 'installed-all'
    all_config = tmp / 'config-all'
    ok(ps(f'& {ps_quote(all_root / "install.ps1")} -Prefix {ps_quote(all_prefix)} -ConfigDir {ps_quote(all_config)}\n'))
    ok(ps(smoke_mocks + f'& {ps_quote(all_prefix / "smoke.ps1")} -Prefix {ps_quote(all_prefix)}\n'))
    ok(ps('function Get-ScheduledTask {}\n' +
          f'& {ps_quote(all_prefix / "uninstall.ps1")} -Prefix {ps_quote(all_prefix)}\n'))
    assert not all_prefix.exists()


with tempfile.TemporaryDirectory(prefix=f'package-685-{args.finding}-', dir=work) as directory:
    tmp = Path(directory).resolve()
    assert tmp.is_relative_to(work)
    try:
        globals()[f'test_{args.finding}']()
    except AssertionError:
        if args.version != 'original':
            raise
        print(f'finding {args.finding}: original defect reproduced')
    else:
        assert args.version == 'fixed', f'finding {args.finding}: regression did not fail on original source'
        print(f'finding {args.finding}: fixed regression passed')

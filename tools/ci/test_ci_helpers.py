"""Coverage, change classification, build dependencies and cache isolation in CI."""
import contextlib
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_msvc_deps  # noqa: E402
import ci_changes  # noqa: E402
import ctest_partition  # noqa: E402
import unittest_shard  # noqa: E402

# These projects use no compiler. Lint hosts without Ninja can exercise
# the same configure and automatic regeneration checks with CMake's default.
GENERATOR_ARGS = ['-G', 'Ninja'] if shutil.which('ninja') else []


def never(_path):
    return False


def always(_path):
    return True


class Classify(unittest.TestCase):
    def check(self, paths, code, hip, grep=never):
        self.assertEqual(ci_changes.classify(paths, grep), {'code': code, 'hip': hip}, paths)

    def test_empty_or_unknown_runs_everything(self):
        self.check([], True, True)

    def test_docs_only_skips_builds(self):
        self.check(['README.md', 'docs/models/x.md', 'docs/media/a.png', 'LICENSE'], False, False)

    def test_doc_read_by_a_test_runs_host_build(self):
        self.check(['docs/getting-started/engine-reference.md'], True, False, grep=always)

    def test_top_level_doc_is_not_grepped(self):
        self.check(['README.es.md'], False, False, grep=always)

    def test_one_code_path_turns_code_on(self):
        self.check(['docs/a.md', 'tools/ci/check_layering.py'], True, False)

    def test_hip_inputs(self):
        for path in ('src/core/x.cpp', 'include/strix/a.hpp', 'CMakeLists.txt', 'cmake/StrixDevice.cmake',
                     'src/hip_shared_expert_launcher.hip', 'tests/hip_launcher_tests.cpp',
                     'lab/uma_residency/hip_residency.hip', '.github/workflows/ci.yml', 'apps/x.cpp',
                     'data/devices/profiles.toml', 'data/profile/all_on.json', 'tools/build/hip_ccache.py',
                     'tools/ci/ccache_report.sh', 'tools/hip_dense_iu4_cols_probe.hip',
                     'src/cuda/core/nvfp4_reference.cpp', 'src/cuda/weight/runtime.cpp',
                     'tests/qwen35_host_guards/prepare.py',
                     'src/cuda/core/dense/dense.cu', 'src/qwen35/cuda/engine_prefill.cu'):
            self.check([path], True, True)

    def test_non_hip_paths(self):
        for path in ('src/cuda/qwen/a.cu', 'include/strix/k.cuh', 'src/cuda/host.cpp', 'tests/cuda/t.cpp',
                     'tools/strix-gate/x.py', 'scripts/bench/a.sh', 'tests/serve_cycles_tests.py',
                     'lab/transport/tcp.cpp', '.github/workflows/other.yml'):
            self.check([path], True, False)

    def test_codegen_and_scratch_contract_changes_run_hip_ci(self):
        for path in ('tools/gen_q8_rows_vopd.py', 'tools/gen_ds41_qk_asm.py', 'tools/ci/check_generated_asm.py',
                     'tools/check_kernel_scratch.py', 'tools/kernel_scratch_allowance.txt',
                     'tools/kernel_scratch_known.txt', 'tools/kernel_scratch_known_models.txt',
                     'tools/kernel_scratch_targets.txt'):
            self.check([path], True, True)


class CompilerDependencies(unittest.TestCase):
    def test_msvc_header_must_be_recorded_for_both_objects(self):
        def deps(obj):
            return (f'CMakeFiles\\test.dir\\{obj}: #deps 1, deps mtime 1234 (VALID)\n'
                    '    D:\\project\\src\\cpu\\core\\backend.hpp\n')

        first, second = check_msvc_deps.CONSUMERS
        report = deps(first) + deps(second)
        self.assertEqual(check_msvc_deps.missing_deps(report), [])
        for bad in ('', deps(first).replace('VALID', 'STALE'), deps(first).replace('#deps 1', '#deps 0'),
                    deps(first).replace('backend.hpp', 'other.hpp')):
            self.assertEqual(check_msvc_deps.missing_deps(bad + deps(second)), [first])

    def test_hip_cache_preserves_device_options_and_bypasses_response_files(self):
        launcher = pathlib.Path(__file__).resolve().parents[1] / 'build' / 'hip_ccache.py'
        probe = ('import json,os,sys; print(json.dumps([os.environ["CCACHE_NAMESPACE"],'
                 'os.environ.get("CCACHE_DISABLE"),sys.argv[1:]]))')
        env = os.environ.copy()
        env.pop('CCACHE_DISABLE', None)

        def launch(*options):
            result = subprocess.check_output([sys.executable, '-B', launcher, sys.executable, '-c', probe,
                                              *options], text=True, env=env)
            namespace, disabled, forwarded = json.loads(result)
            self.assertEqual(forwarded, list(options))
            return namespace, disabled

        base = launch('-DTEST=1', '-UTEST', '--offload-arch=gfx1151')
        self.assertIsNone(base[1])
        self.assertEqual(base, launch('-D', 'TEST=1', '-U', 'TEST', '--offload-arch=gfx1151'))
        self.assertNotEqual(base, launch('-UTEST', '-DTEST=1', '--offload-arch=gfx1151'))
        self.assertNotEqual(base, launch('-DTEST=0', '-UTEST', '--offload-arch=gfx1151'))
        self.assertNotEqual(base, launch('-DTEST=1', '-UTEST', '--offload-arch=gfx1100'))
        self.assertEqual(launch('@options.rsp')[1], '1')


class Configure(unittest.TestCase):
    def test_interpreter_reuse_is_local_to_a_successful_search(self):
        helper = pathlib.Path(__file__).resolve().parents[2] / 'cmake/StrixPython.cmake'
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            # Count real module loads, including from a fresh configure of the same tree.
            (src / 'FindPython3.cmake').write_text(
                'file(APPEND "${CMAKE_BINARY_DIR}/loads" "x")\n'
                'include("${CMAKE_ROOT}/Modules/FindPython3.cmake")\n')
            (src / 'CMakeLists.txt').write_text('''\
cmake_minimum_required(VERSION 3.20)
project(interpreter NONE)
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
include("${HELPER}")
strix_find_python_interpreter(QUIET)
strix_find_python_interpreter(REQUIRED)
function(child)
    strix_find_python_interpreter(QUIET)
endfunction()
child()
set(Python3_ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}")
strix_find_python_interpreter(REQUIRED)
set(Python3_Interpreter_FOUND FALSE)
strix_find_python_interpreter(REQUIRED)
if(NOT Python3_Interpreter_FOUND OR NOT TARGET Python3::Interpreter)
    message(FATAL_ERROR "Interpreter results did not reach the caller")
endif()
''')
            command = ['cmake', '-S', tmp, '-B', str(src / 'build'), *GENERATOR_ARGS,
                       f'-DHELPER={helper.as_posix()}', f'-DPython3_EXECUTABLE={pathlib.Path(sys.executable).as_posix()}']
            for attempt in (1, 2):
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((src / 'build/loads').read_text(), 'xxx' * attempt)
            disabled = subprocess.run([*command, '-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON'],
                                      capture_output=True, text=True)
            self.assertNotEqual(disabled.returncode, 0)
            self.assertIn('CMAKE_DISABLE_FIND_PACKAGE_Python3', disabled.stderr)


class Shard(unittest.TestCase):
    class Fake:
        def __init__(self, name):
            self.name = name

        def id(self):
            return self.name

    def test_shards_partition_every_test_once(self):
        tests = [self.Fake(f't{k:02d}') for k in range(37)]
        for count in (1, 2, 5, 8, 40):
            seen = []
            for index in range(count):
                seen += [t.id() for t in unittest_shard.shard(list(reversed(tests)), index, count)]
            self.assertEqual(sorted(seen), sorted(t.id() for t in tests), count)

    def test_shard_is_order_independent(self):
        tests = [self.Fake(n) for n in ('b', 'a', 'd', 'c')]
        self.assertEqual([t.id() for t in unittest_shard.shard(tests, 1, 2)], ['b', 'd'])

    def test_bad_arguments(self):
        self.assertEqual(unittest_shard.main(['x', 'm', '2', '2']), 2)
        self.assertEqual(unittest_shard.main(['x', 'm']), 2)

    def test_skip_fails_even_if_unittest_succeeds(self):
        class Case(unittest.TestCase):
            @unittest.skip('missing oracle')
            def test_missing(self):
                pass

        with mock.patch.object(unittest_shard, 'discover', return_value=[Case('test_missing')]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(unittest_shard.main(['x', 'm', '0', '1']), 1)

    def test_method_receipts_cover_the_discovered_ids_once(self):
        tests = [self.Fake(k) for k in ('c', 'a', 'b')]
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)
            (path / '0.json').write_text(json.dumps({'module': 'm', 'count': 2, 'passed': ['a', 'c']}))
            with self.assertRaises(ValueError):
                unittest_shard.verify('m', tests, path)
            for bad in ([], ['a'], ['b', 'b'], ['other']):
                (path / '1.json').write_text(json.dumps({'module': 'm', 'count': 2, 'passed': bad}))
                with self.assertRaises(ValueError):
                    unittest_shard.verify('m', tests, path)
            (path / '1.json').write_text(json.dumps({'module': 'm', 'count': 2, 'passed': ['b']}))
            unittest_shard.verify('m', tests, path)


class Scratch(unittest.TestCase):
    def test_allowance_requires_decoded_kernel_metadata(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        script = root / 'tools/check_kernel_scratch.py'
        allowance = root / 'tools/kernel_scratch_allowance.txt'
        for name, expected in (('README.md', 2), ('lab/cross_compile/out/probe.gfx1151.hsaco', 0)):
            with self.subTest(artifact=name):
                result = subprocess.run([sys.executable, '-I', '-B', str(script), '--quiet',
                                         '--allowance', str(allowance), str(root / name)],
                                        capture_output=True, text=True, timeout=15, check=False)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_missing_metadata_still_writes_csv_and_summary(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, summary = pathlib.Path(tmp) / 'k.csv', pathlib.Path(tmp) / 'summary.md'
            result = subprocess.run([sys.executable, '-I', '-B', str(root / 'tools/check_kernel_scratch.py'), '--quiet',
                                     '--allowance', str(root / 'tools/kernel_scratch_allowance.txt'),
                                     '--known', str(root / 'tools/kernel_scratch_known.txt'),
                                     '--csv', str(csv_path), '--summary', str(summary), str(root / 'README.md')],
                                    capture_output=True, text=True, timeout=15, check=False)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertTrue(csv_path.read_text(encoding='utf-8').startswith('name,private,'))
            self.assertIn('no AMDGPU kernel metadata', summary.read_text(encoding='utf-8'))

    def test_target_manifest_names_built_cmake_targets(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        manifest = scratch.load_targets(root / 'tools/kernel_scratch_targets.txt')
        targets = [target for target, _, _ in manifest]
        # The binaries the check covered before the manifest stay blocking.
        for legacy in scratch.LEGACY_TARGETS:
            self.assertIn((legacy, 'qwen', 'blocking'), manifest)
        families = {family for _, family, _ in manifest}
        self.assertGreater(len(families), 3, families)  # more than the Qwen binaries: sibling model families
        self.assertIn('inkling2', families)
        cmake = (root / 'CMakeLists.txt').read_text(encoding='utf-8')
        cmake += ''.join(path.read_text(encoding='utf-8') for path in sorted((root / 'cmake').glob('*.cmake')))
        workflow = (root / '.github/workflows/ci.yml').read_text(encoding='utf-8')
        job = workflow[workflow.index('  hip-offline-build:'):]
        build = job[:job.index('- name: Kernel scratch budget')]
        check = job[job.index('- name: Kernel scratch budget'):]
        for target, _, mode in manifest:
            with self.subTest(target=target):
                # Defined as a CMake target, and built by the job before its scratch step reads the tree.
                self.assertTrue(re.search(r'add_(executable|library)\(\s*%s[\s)]' % re.escape(target), cmake),
                                'not a CMake target')
                if mode == 'blocking':
                    self.assertTrue(re.search(r'\s%s\s' % re.escape(target), build), 'the job does not build it')
        self.assertIn('--targets tools/kernel_scratch_targets.txt --tree "$tree"', check)
        self.assertIn('--known tools/kernel_scratch_known.txt --known tools/kernel_scratch_known_models.txt', check)
        # The two lists are one list: no kernel in both, and together they parse.
        both = scratch.load_known_files([root / 'tools/kernel_scratch_known.txt',
                                         root / 'tools/kernel_scratch_known_models.txt'])
        self.assertGreaterEqual(len(both), len(scratch.load_known(root / 'tools/kernel_scratch_known.txt')))
        self.assertNotIn('"$tree/strix-hip-decode-token"', check)  # the manifest is the one list
        self.assertEqual(len(targets), len(set(targets)))

    def test_self_test_covers_the_manifest_check(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        result = subprocess.run([sys.executable, '-I', '-B', str(root / 'tools/check_kernel_scratch.py'), '--self-test'],
                                capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('target manifest and multi-model check', result.stdout)

    def test_known_list_parses_and_may_only_shrink(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        known = scratch.load_known(root / 'tools/kernel_scratch_known.txt')
        self.assertGreater(len(known), 0)
        self.assertEqual(scratch.known_growth(known, known), [])

    def test_known_rename_line_is_growth_only_against_the_old_base(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'tools'))
        try:
            import check_kernel_scratch as scratch
        finally:
            sys.path.pop(0)
        base = scratch.parse_known(['k_old private=16 vgpr_spill=2 sgpr_spill=0'])
        renamed = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_old'])
        self.assertEqual(scratch.known_growth(renamed, base), [])
        # A list that already carries the rename line, compared with itself, shows no growth.
        self.assertEqual(scratch.known_growth(renamed, renamed), [])
        # Real growth still fails: a raised value on the committed rename line, a raise during the rename,
        # a new name, and a rename line whose from= differs from the base's.
        raised = scratch.parse_known(['k_new private=32 vgpr_spill=2 sgpr_spill=0 from=k_old'])
        self.assertEqual(len(scratch.known_growth(raised, renamed)), 1)
        self.assertEqual(len(scratch.known_growth(raised, base)), 1)
        grown = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_old',
                                     'k_other private=8 vgpr_spill=0 sgpr_spill=0'])
        self.assertEqual(len(scratch.known_growth(grown, renamed)), 1)
        moved = scratch.parse_known(['k_new private=16 vgpr_spill=2 sgpr_spill=0 from=k_gone'])
        self.assertEqual(len(scratch.known_growth(moved, renamed)), 1)


class GeneratedFixture(unittest.TestCase):
    def test_extract_keeps_equal_outputs_and_tracks_the_generator(self):
        helper = pathlib.Path(__file__).resolve().parents[2] / 'tests/cmake/ExtractFixture.cmake'
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp)
            build = src / 'build'
            (src / 'CMakeLists.txt').write_text('''\
cmake_minimum_required(VERSION 3.20)
project(extract NONE)
include("${HELPER}")
strix_extract_fixture("${CMAKE_BINARY_DIR}/generated" "${CMAKE_SOURCE_DIR}/extract.py")
add_custom_target(check_slice DEPENDS "${CMAKE_BINARY_DIR}/generated/slice.inc")
''')
            script = src / 'extract.py'
            script.write_text('from pathlib import Path\nimport sys\n'
                              '(Path(sys.argv[1]) / "slice.inc").write_bytes(b"first")\n')
            command = ['cmake', '-S', tmp, '-B', str(build), *GENERATOR_ARGS,
                       f'-DHELPER={helper.as_posix()}', f'-DPython3_EXECUTABLE={pathlib.Path(sys.executable).as_posix()}']
            subprocess.run(command, check=True, stdout=subprocess.PIPE)
            output = build / 'generated/slice.inc'
            self.assertEqual(output.read_bytes(), b'first')
            # Make a rewrite detectable even on coarse timestamp filesystems.
            os.utime(output, (1000000000, 1000000000))
            stamp = output.stat().st_mtime_ns
            subprocess.run(command, check=True, stdout=subprocess.PIPE)
            self.assertEqual(output.stat().st_mtime_ns, stamp)
            script.write_text(script.read_text().replace('first', 'second'))
            subprocess.run(['cmake', '--build', build, '-j2', '--target', 'check_slice'],
                           check=True, stdout=subprocess.PIPE)
            self.assertEqual(output.read_bytes(), b'second')


class CtestPartition(unittest.TestCase):
    NAMES = ['a-tests', 'opt-e2e-0', 'b-tests', 'opt-e2e-1', 'opt-e2e-10x']
    RE = r'opt-e2e-[0-9]+'

    def test_split_is_a_full_match_partition_in_registration_order(self):
        kept, moved = ctest_partition.split(self.NAMES, self.RE)
        self.assertEqual(moved, ['opt-e2e-0', 'opt-e2e-1'])
        self.assertEqual(kept, ['a-tests', 'b-tests', 'opt-e2e-10x'])

    def write(self, d, name, obj):
        path = pathlib.Path(d) / name
        path.write_text(json.dumps(obj) + '\n', encoding='utf-8')
        return str(path)

    def run_cli(self, *argv):
        return ctest_partition.main(list(argv))

    def receipt(self, part_path, n, ok=True):
        sha = hashlib.sha256(pathlib.Path(part_path).read_bytes()).hexdigest()
        return {'inputs': {'expected_names': {'sha256': sha}}, 'expected_tests': n,
                'complete_coverage': ok, 'all_requested_tests_passed': ok}

    def test_split_rejects_disabled_kept_tests_before_build(self):
        with tempfile.TemporaryDirectory() as d:
            for kept_disabled in (False, True):
                tests = [{'name': name, 'properties': [{'name': 'DISABLED', 'value': value}]}
                         for name, value in [('a-tests', kept_disabled), ('opt-e2e-0', True)]]
                reg = self.write(d, 'reg.json', {'tests': tests})
                result = self.run_cli('split', '--registered', reg, '--moved-regex', self.RE,
                                      '--kept-out', d + '/k.json', '--moved-out', d + '/m.json')
                self.assertEqual(result, int(kept_disabled))

    def test_split_then_union_with_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            reg = self.write(d, 'reg.json', {'tests': [{'name': n} for n in self.NAMES]})
            kept, moved = str(pathlib.Path(d) / 'k.json'), str(pathlib.Path(d) / 'm.json')
            self.assertEqual(self.run_cli('split', '--registered', reg, '--moved-regex', self.RE,
                                          '--kept-out', kept, '--moved-out', moved), 0)
            ek = self.write(d, 'ek.json', self.receipt(kept, 3))
            em = self.write(d, 'em.json', self.receipt(moved, 2))
            self.assertEqual(self.run_cli('union', '--registered', reg, '--part', kept, '--part', moved,
                                          '--evidence', ek, '--evidence', em), 0)
            # A receipt that did not pass, a receipt for neither part, or a missing receipt fails.
            bad = self.write(d, 'bad.json', self.receipt(moved, 2, ok=False))
            self.assertEqual(self.run_cli('union', '--registered', reg, '--part', kept, '--part', moved,
                                          '--evidence', ek, '--evidence', bad), 1)
            other = self.write(d, 'other.json', {'inputs': {'expected_names': {'sha256': '0' * 64}}})
            self.assertEqual(self.run_cli('union', '--registered', reg, '--part', kept, '--part', moved,
                                          '--evidence', ek, '--evidence', other), 1)
            self.assertEqual(self.run_cli('union', '--registered', reg, '--part', kept, '--part', moved,
                                          '--evidence', ek), 1)

    def test_union_rejects_gaps_overlaps_and_unknown_names(self):
        reg = ['x', 'y', 'z']
        self.assertEqual(ctest_partition.check_union(reg, [('k', ['x', 'y'], 'a'), ('m', ['z'], 'b')], []), [])
        self.assertTrue(ctest_partition.check_union(reg, [('k', ['x'], 'a'), ('m', ['z'], 'b')], []))
        self.assertTrue(ctest_partition.check_union(reg, [('k', ['x', 'y'], 'a'), ('m', ['y', 'z'], 'b')], []))
        self.assertTrue(ctest_partition.check_union(reg, [('k', ['x', 'y'], 'a'), ('m', ['z', 'w'], 'b')], []))

    def test_split_refuses_an_empty_part(self):
        with tempfile.TemporaryDirectory() as d:
            reg = self.write(d, 'reg.json', {'tests': [{'name': 'a-tests'}]})
            out = [str(pathlib.Path(d) / 'k.json'), str(pathlib.Path(d) / 'm.json')]
            self.assertEqual(self.run_cli('split', '--registered', reg, '--moved-regex', self.RE,
                                          '--kept-out', out[0], '--moved-out', out[1]), 1)


if __name__ == '__main__':
    unittest.main()

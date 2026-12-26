#!/usr/bin/env python3
"""Hardware-free checks of scripts/pair/ds41-pair: config round trip, USB4 link verdicts from a fake sysfs, the
IOMMU and GPU probes, manifest parsing, fetch --verify-only and the smoke reference file."""
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'pair' / 'ds41-pair'


def load(test_root):
    os.environ['DS41_PAIR_TEST_ROOT'] = str(test_root)
    loader = importlib.machinery.SourceFileLoader('ds41_pair', str(SCRIPT))
    spec = importlib.util.spec_from_loader('ds41_pair', loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    mod.COLOR = False
    return mod


def put(base, rel, text):
    p = Path(base) / rel.lstrip('/')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


class PairSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'root'
        self.home = Path(self.tmp.name) / 'home'
        self.home.mkdir()
        os.environ['XDG_CONFIG_HOME'] = str(self.home / 'config')
        os.environ['XDG_STATE_HOME'] = str(self.home / 'state')
        os.environ['XDG_DATA_HOME'] = str(self.home / 'data')
        os.environ.pop('STRIX_PAIR_CONFIG', None)
        self.m = load(self.root)
        self.m.FAILS.clear()

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop('DS41_PAIR_TEST_ROOT', None)

    def link(self, name, speed, lanes, peer='node-b'):
        d = f'/sys/bus/thunderbolt/devices/{name}'
        for k, v in (('rx_speed', f'{speed} Gb/s'), ('tx_speed', f'{speed} Gb/s'), ('rx_lanes', str(lanes)),
                     ('tx_lanes', str(lanes)), ('device_name', peer)):
            put(self.root, f'{d}/{k}', v + '\n')

    def test_link_verdicts(self):
        self.link('0-2', '20.0', 2)
        self.link('1-2', '10.0', 2)
        self.link('2-1', '20.0', 1)
        put(self.root, '/sys/bus/thunderbolt/devices/0-0/rx_speed', '20.0 Gb/s\n')  # host router: not a link
        links = {l['name']: l for l in self.m.usb4_links()}
        self.assertEqual(sorted(links), ['0-2', '1-2', '2-1'])
        self.assertEqual(self.m.link_verdict(links['0-2'])[0], 'PASS')
        level, text = self.m.link_verdict(links['1-2'])
        self.assertEqual(level, 'WARN')
        self.assertIn('Gen2', text)
        self.assertIn('re-seat that cable with both nodes on', text)
        level, text = self.m.link_verdict(links['2-1'])
        self.assertEqual(level, 'WARN')
        self.assertIn('re-seat that cable', text)

    def netdev(self, name, carrier='1', **stats):
        d = f'/sys/class/net/{name}'
        put(self.root, f'{d}/carrier', carrier + '\n')
        for k in ('rx_packets', 'rx_errors', 'rx_dropped', 'rx_length_errors', 'tx_packets', 'tx_errors'):
            put(self.root, f'{d}/statistics/{k}', f'{stats.get(k, 0)}\n')

    def test_usb4_netdev_error_rate_verdicts(self):
        # Counters from #1437: box A thunderbolt0 erred on 0.39% of received frames under load.
        self.netdev('thunderbolt0', rx_packets=34157040, rx_errors=131691, rx_length_errors=3492)
        self.netdev('thunderbolt1', rx_packets=1000000, rx_errors=10)
        self.netdev('thunderbolt2', carrier='0')
        self.netdev('thunderbolt3')
        self.netdev('enp1s0', rx_packets=10, rx_errors=10)  # not a USB4 netdev
        devs = {d['name']: d for d in self.m.usb4_netdevs()}
        self.assertEqual(sorted(devs), ['thunderbolt0', 'thunderbolt1', 'thunderbolt2', 'thunderbolt3'])
        level, text = self.m.netdev_verdict(devs['thunderbolt0'])
        self.assertEqual(level, 'WARN')
        self.assertIn('0.39%', text)
        self.assertIn('marginal cable or retimer', text)
        self.assertEqual(self.m.netdev_verdict(devs['thunderbolt1'])[0], 'PASS')
        self.assertEqual(self.m.netdev_verdict(devs['thunderbolt2'])[0], 'WARN')
        self.assertEqual(self.m.netdev_verdict(devs['thunderbolt3'])[0], 'INFO')

    def test_usb4_netdev_one_way_dead_fails(self):
        self.netdev('thunderbolt0', rx_packets=100, tx_packets=100)
        self.netdev('thunderbolt1', rx_packets=100, tx_packets=100)
        replies = {'thunderbolt0': 0, 'thunderbolt1': 3}
        neigh = {'thunderbolt0': '10.40.0.1 lladdr 02:a3:5f:ea:2b:99 REACHABLE\n10.40.0.9 FAILED',
                 'thunderbolt1': '10.40.1.1 lladdr 02:a3:5f:ea:2b:9a STALE'}

        def fake_out(argv, timeout=30):
            return neigh[argv[-1]]

        def fake_run(argv, **kw):
            self.assertEqual(argv[:2], ['ping', '-n'])
            got = replies[argv[argv.index('-I') + 1]]
            return mock.Mock(returncode=0 if got else 1, stdout=f'3 packets transmitted, {got} received\n')

        buf = io.StringIO()
        with (mock.patch.object(self.m, 'out', side_effect=fake_out),
              mock.patch.object(self.m.shutil, 'which', return_value='/usr/bin/ping'),
              mock.patch.object(self.m.subprocess, 'run', side_effect=fake_run),
              contextlib.redirect_stdout(buf)):
            self.m.report_usb4_netdevs()
        text = buf.getvalue()
        self.assertEqual(self.m.FAILS, ['netdev'])
        self.assertIn('thunderbolt0: 10.40.0.1 resolves (ARP) but returns no echo replies', text)
        self.assertNotIn('10.40.0.9', text)  # an unresolved neighbour is not probed
        self.assertIn('thunderbolt1: 10.40.1.1 answers both ways (3 echo replies)', text)

        self.m.FAILS.clear()
        with (mock.patch.object(self.m.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO())):
            self.m.report_usb4_netdevs(probe=False)  # check --no-peer stays offline
        run.assert_not_called()
        self.assertEqual(self.m.FAILS, [])

    def test_gpu_target_decoding(self):
        put(self.root, '/sys/class/kfd/kfd/topology/nodes/0/properties', 'gfx_target_version 0\n')
        put(self.root, '/sys/class/kfd/kfd/topology/nodes/1/properties', 'cpu_cores_count 0\ngfx_target_version 110501\n')
        self.assertEqual(self.m.gpu_targets(), ['gfx1151'])

    def test_config_round_trip(self):
        models = Path(self.tmp.name) / 'models with space'
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '1', '--peer', 'user@node-a', '--model-dir', str(models),
                         '--profile', 'fast', '--http-port', '9000'])
        cfg = self.m.load_config(type('A', (), {'config': None})())
        self.assertEqual(cfg['RANK'], '1')
        self.assertEqual(cfg['PEER'], 'user@node-a')
        self.assertEqual(cfg['MODEL_DIR'], str(models.resolve()))
        self.assertEqual(cfg['PROFILE'], 'fast')
        self.assertEqual(cfg['HTTP_PORT'], '9000')
        self.assertEqual(cfg['PEER_MODEL_DIR'], cfg['MODEL_DIR'])
        text = Path(cfg['_path']).read_text()
        self.assertNotIn('PEER_MODEL_DIR=' + str(models.resolve()), text)  # derived defaults stay implicit
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--profile', 'default'])  # an update keeps the other keys
        cfg = self.m.load_config(type('A', (), {'config': None})())
        self.assertEqual((cfg['RANK'], cfg['PROFILE'], cfg['HTTP_PORT']), ('1', 'default', '9000'))
        moved = Path(self.tmp.name) / 'moved'
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--model-dir', str(moved)])  # the peer default follows the new directory
        cfg = self.m.load_config(type('A', (), {'config': None})())
        self.assertEqual(cfg['PEER_MODEL_DIR'], str(moved.absolute()))

    def test_iommu_off_fails_check(self):
        models = Path(self.tmp.name) / 'models'
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(models)])
        put(self.root, '/proc/cmdline', 'root=/dev/x ro amd_iommu=off quiet\n')
        put(self.root, '/proc/cpuinfo', 'model name\t: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S\n')
        put(self.root, '/proc/meminfo', 'MemTotal:       131072000 kB\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.m.main(['check', '--no-peer'])
        text = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertRegex(text, r'FAIL\s+iommu\s+disabled on the kernel command line')
        self.assertNotRegex(text.lower(), r'disable the iommu|set iommu=off')
        self.assertRegex(text, r'FAIL\s+usb4\s+no USB4 link up')

    def test_driver_with_current_module_builds_nothing(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(Path(self.tmp.name) / 'models')])
        put(self.root, '/sys/module/thunderbolt_stream/srcversion', 'ABC\n')
        put(self.root, '/sys/kernel/config/thunderbolt/stream/0-2.0/data0/rx_repost_batch', '0\n')
        put(self.root, '/sys/kernel/config/thunderbolt/stream/0-2.0/data0/gpu_direct', '0\n')
        put(self.root, '/proc/cmdline', 'ro quiet kho=off\n')
        put(self.root, '/sys/module/ttm/parameters/pages_limit', '30720000\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.m.main(['driver'])
        self.assertEqual(rc, 0)
        self.assertRegex(buf.getvalue(), r'PASS\s+driver\s+the running kernel already has')
        self.assertNotIn('sudo', buf.getvalue())
        put(self.root, '/sys/module/ttm/parameters/pages_limit', '15000000\n')  # default half of RAM: too small
        put(self.root, '/proc/cmdline', 'ro quiet\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.m.main(['driver'])
        text = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn('/etc/modprobe.d/ttm.conf', text)
        self.assertIn('options ttm pages_limit=30720000', next(Path(os.environ['XDG_DATA_HOME']).rglob('ttm.conf')).read_text())
        self.assertIn('kho=off', text)

    def test_driver_reuses_stock_stream_module(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(Path(self.tmp.name) / 'models')])
        put(self.root, '/sys/module/thunderbolt_stream/srcversion', 'STOCK\n')
        put(self.root, '/sys/kernel/config/thunderbolt/stream/0-2.0/data0/rx_repost_batch', '0\n')
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf), mock.patch.object(self.m, 'git_checkout', return_value=Path('driver')),
              mock.patch.object(self.m, 'out', return_value='render'),
              mock.patch.object(self.m, 'linux_tree') as linux, mock.patch.object(self.m.subprocess, 'run') as command):
            self.assertEqual(self.m.main(['driver', '--dry-run', '--yes-root']), 0)
        linux.assert_not_called()
        command.assert_not_called()
        self.assertIn('using the installed thunderbolt_stream', buf.getvalue())
        self.assertIn('systemctl enable usb4stream-pair.service', buf.getvalue())

    def test_doctor_checks_gpu_direct_without_writing_configfs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(Path(self.tmp.name) / 'models')])
        root = '/sys/kernel/config/thunderbolt/stream/0-2.0'
        put(self.root, f'{root}/data0/index', '0\n')
        put(self.root, f'{root}/data1/index', '1\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.m.main(['doctor', '--no-peer'])
        self.assertRegex(buf.getvalue(), r'WARN\s+gpu_direct\s+attribute absent .*USB4 host transport')
        self.assertFalse((self.root / root.lstrip('/') / 'data0/gpu_direct').exists())
        self.assertNotIn('gpu_direct', self.m.FAILS)
        attr0 = put(self.root, f'{root}/data0/gpu_direct', '0\n')
        attr1 = put(self.root, f'{root}/data1/gpu_direct', '1\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.m.main(['check', '--no-peer'])
        self.assertRegex(buf.getvalue(), r'PASS\s+gpu_direct\s+attribute on 2/2 configfs channels, 1 enabled')
        self.assertEqual([attr0.read_text(), attr1.read_text()], ['0\n', '1\n'])

    def test_dkms_dry_run_and_source_staging(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(Path(self.tmp.name) / 'models')])
        put(self.root, '/lib/modules/7.2.15/build/Module.symvers', 'symbols\n')
        buf = io.StringIO()
        with (contextlib.redirect_stdout(buf), mock.patch.object(self.m.platform, 'release', return_value='7.2.15'),
              mock.patch.object(self.m, 'git_checkout', return_value=Path('driver')),
              mock.patch.object(self.m.shutil, 'which', return_value='/usr/bin/dkms'),
              mock.patch.object(self.m, 'out', return_value=None),
              mock.patch.object(self.m, 'linux_tree') as linux, mock.patch.object(self.m.subprocess, 'run') as command):
            self.assertEqual(self.m.main(['driver', '--dkms', '--dry-run', '--yes-root']), 0)
        linux.assert_not_called()
        command.assert_not_called()
        self.assertIn('sudo dkms install -k 7.2.15', buf.getvalue())

        tree = Path(self.tmp.name) / 'kernel'
        paths = ('include/linux/thunderbolt.h', 'include/uapi/linux/strix_gpu_stream.h', 'COPYING',
                 'LICENSES/preferred/GPL-2.0', 'LICENSES/exceptions/Linux-syscall-note',
                 'drivers/thunderbolt/Makefile', 'drivers/net/thunderbolt/Makefile',
                 'drivers/thunderbolt/stream.c', 'drivers/net/thunderbolt/main.c')
        for path in paths:
            put(tree, path, path)
        put(tree, 'drivers/thunderbolt/thunderbolt.mod.c', 'previous build')
        put(tree, 'drivers/thunderbolt/thunderbolt.ko', 'previous build')
        source = Path(self.tmp.name) / 'dkms'
        self.m.stage_dkms_source(tree, source)
        for path in paths:
            self.assertEqual((source / path).read_text(), path)
        self.assertTrue((source / 'dkms.conf').is_file())
        self.assertTrue((source / 'sgu_step.h').is_file())
        self.assertTrue((source / 'patches/0001-sgu-batch-step-ioctl.patch').is_file())
        self.assertIn('SGU_IOC_STEP', (source / 'build.sh').read_text())
        self.assertFalse((source / 'drivers/thunderbolt/thunderbolt.mod.c').exists())
        self.assertFalse((source / 'drivers/thunderbolt/thunderbolt.ko').exists())

    def test_manifest_rejects_unsafe_paths(self):
        cache = Path(self.tmp.name) / 'cache'
        cache.mkdir()
        rev = 'a' * 40
        (cache / f'repo@{rev[:12]}.SHA256SUMS').write_text('0' * 64 + '  ../etc/passwd\n')
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.m.manifest('repo', rev, cache)
        (cache / f'repo@{rev[:12]}.SHA256SUMS').write_text('1' * 64 + '  ours-K4/a.safetensors\n' + '2' * 64 + ' *mixB.txt\n')
        entries = self.m.manifest('repo', rev, cache)
        self.assertEqual(entries, {'ours-K4/a.safetensors': '1' * 64, 'mixB.txt': '2' * 64})
        self.assertEqual(self.m.selected(entries, ['ours-K4/*']), ['ours-K4/a.safetensors'])

    def test_fetch_verify_only_uses_manifests(self):
        models = Path(self.tmp.name) / 'models'
        with contextlib.redirect_stdout(io.StringIO()):
            self.m.main(['init', '--rank', '0', '--model-dir', str(models)])
        data = Path(os.environ['XDG_DATA_HOME']) / 'strix-pair' / 'manifests'
        data.mkdir(parents=True)
        good = b'mix-B head\n'
        (models / 'ours-K5').mkdir(parents=True)
        (models / 'ours-K5' / 'index.json').write_bytes(good)
        (models / 'mixB.txt').write_bytes(b'tampered\n')
        for repo, rev, sub, patterns in self.m.jobs_for_pair():
            lines = []
            if repo == self.m.fetch_models.TRELLIS:
                lines = [hashlib.sha256(good).hexdigest() + '  ours-K5/index.json',
                         hashlib.sha256(b'mix\n').hexdigest() + '  mixB.txt', '3' * 64 + '  ours-K4/x']
            else:
                lines = ['4' * 64 + '  ' + p.replace('*', 'x') for p in patterns]
            (data / f'{repo}@{rev[:12]}.SHA256SUMS').write_text('\n'.join(lines) + '\n')
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.m.main(['fetch', '--verify-only', '--only', 'ours-K5/*', '--only', 'mixB.txt'])
        text = buf.getvalue()
        self.assertEqual(rc, 1)
        self.assertIn('ok       ours-K5/index.json', text)
        self.assertIn('MISMATCH mixB.txt', text)
        self.assertNotIn('ours-K4/x', text)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.m.main(['fetch', '--verify-only', '--only', 'ours-K5/*'])
        self.assertIn('ok       ours-K5/index.json (cached)', buf.getvalue())

    def test_smoke_reference_is_complete(self):
        ref = json.loads((ROOT / 'scripts' / 'pair' / 'ds41-smoke-reference.json').read_text(encoding='utf-8'))
        self.assertEqual(ref['schema'], 'ds41-pair-smoke-v1')
        self.assertIn('default', ref['profiles'])
        self.assertIsInstance(ref['token_ids'], list)
        self.assertTrue(0 < len(ref['token_ids']) <= ref['max_tokens'])
        digest = hashlib.sha256(json.dumps(ref['token_ids']).encode()).hexdigest()[:16]
        self.assertEqual(digest, ref['token_ids_sha256_16'])


class StreamSetupTests(unittest.TestCase):
    def _load(self):
        loader = importlib.machinery.SourceFileLoader('stream_setup', str(SCRIPT.with_name('setup-usb4stream-lab')))
        spec = importlib.util.spec_from_loader('stream_setup', loader)
        setup = importlib.util.module_from_spec(spec)
        loader.exec_module(setup)
        return setup

    def test_stock_and_patched_channels_publish_layout(self):
        setup = self._load()
        for supported in (False, True):
            with self.subTest(gpu_direct=supported), tempfile.TemporaryDirectory() as tmp:
                setup.ROOT = Path(tmp) / 'configfs'
                setup.LAYOUT = Path(tmp) / 'usb4stream-layout.json'
                channels = [f'{service}/{name}' for name in setup.STREAMS for service in setup.SERVICES]
                for index, key in enumerate(channels):
                    put(setup.ROOT, f'{key}/index', str(index))
                    put(setup.ROOT, f'{key}/in_hopid', '9\n')
                    put(setup.ROOT, f'{key}/out_hopid', '-1\n')
                    if supported:
                        put(setup.ROOT, f'{key}/gpu_direct', '1\n')
                warning = io.StringIO()
                with (mock.patch.object(setup.subprocess, 'run') as modprobe,
                      mock.patch.object(setup, 'find_describe', return_value=None),
                      contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(warning)):
                    self.assertEqual(setup.main(), 0)
                modprobe.assert_called_once_with(['modprobe', 'thunderbolt-stream'], check=True)
                layout = json.loads(setup.LAYOUT.read_text())
                for index, key in enumerate(channels):
                    self.assertEqual(layout[key]['device'], f'/dev/tbstream{index}')
                    self.assertEqual(layout[key]['configfs'], str(setup.ROOT / key))
                    self.assertEqual((setup.ROOT / key / 'in_hopid').read_text(), '9\n')
                    attr = setup.ROOT / key / 'gpu_direct'
                    if supported:
                        self.assertEqual(attr.read_text(), '0\n')
                    else:
                        self.assertFalse(attr.exists())
                self.assertEqual('using host USB4 streams' in warning.getvalue(), not supported)

    def test_mixed_profile_sets_gpu_poll_only_on_direct(self):
        setup = self._load()
        with tempfile.TemporaryDirectory() as tmp:
            setup.ROOT = Path(tmp) / 'configfs'
            setup.LAYOUT = Path(tmp) / 'usb4stream-layout.json'
            idx = 0
            for name in ('data0', 'data1'):
                for service in setup.SERVICES:
                    key = f'{service}/{name}'
                    put(setup.ROOT, f'{key}/index', str(idx))
                    idx += 1
                    put(setup.ROOT, f'{key}/in_hopid', '-1\n')
                    put(setup.ROOT, f'{key}/out_hopid', '-1\n')
                    put(setup.ROOT, f'{key}/gpu_direct', '0\n')
                    put(setup.ROOT, f'{key}/gpu_poll', '0\n')
                    put(setup.ROOT, f'{key}/ring_size', '512\n')
            stderr = io.StringIO()
            with (mock.patch.dict(os.environ, {'USB4STREAM_PROFILE': 'mixed'}, clear=False),
                  mock.patch.object(setup.subprocess, 'run'),
                  mock.patch.object(setup, 'find_describe', return_value=None),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr)):
                self.assertEqual(setup.main(), 0)
            for service in setup.SERVICES:
                self.assertEqual((setup.ROOT / service / 'data0/gpu_direct').read_text().strip(), '0')
                self.assertEqual((setup.ROOT / service / 'data0/gpu_poll').read_text().strip(), '0')
                self.assertEqual((setup.ROOT / service / 'data1/gpu_direct').read_text().strip(), '1')
                self.assertEqual((setup.ROOT / service / 'data1/gpu_poll').read_text().strip(), '1')

    def test_tri_profile_removes_stale_stream_and_prints_readback(self):
        setup = self._load()
        with tempfile.TemporaryDirectory() as tmp:
            setup.ROOT = Path(tmp) / 'configfs'
            setup.LAYOUT = Path(tmp) / 'usb4stream-layout.json'
            idx = 0
            for name in ('data0', 'data1', 'data2'):
                for service in setup.SERVICES:
                    key = f'{service}/{name}'
                    put(setup.ROOT, f'{key}/index', str(idx))
                    idx += 1
                    put(setup.ROOT, f'{key}/in_hopid', '-1\n')
                    put(setup.ROOT, f'{key}/out_hopid', '-1\n')
                    put(setup.ROOT, f'{key}/gpu_direct', '0\n')
                    put(setup.ROOT, f'{key}/gpu_poll', '0\n')
                    put(setup.ROOT, f'{key}/ring_size', '512\n')
            for service in setup.SERVICES:
                (setup.ROOT / service / 'data3').mkdir(parents=True, exist_ok=True)
            stderr = io.StringIO()
            with (mock.patch.dict(os.environ, {'USB4STREAM_PROFILE': 'tri', 'USB4STREAM_RING_SIZE': '2048'}, clear=False),
                  mock.patch.object(setup.subprocess, 'run'),
                  mock.patch.object(setup, 'find_describe', return_value=None),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr)):
                self.assertEqual(setup.main(), 0)
            layout = json.loads(setup.LAYOUT.read_text())
            self.assertEqual(len(layout), 6)
            for service in setup.SERVICES:
                self.assertFalse((setup.ROOT / service / 'data3').exists())
                self.assertEqual((setup.ROOT / service / 'data0/gpu_direct').read_text().strip(), '0')
                self.assertEqual((setup.ROOT / service / 'data0/gpu_poll').read_text().strip(), '0')
                self.assertEqual((setup.ROOT / service / 'data2/gpu_direct').read_text().strip(), '1')
                self.assertEqual((setup.ROOT / service / 'data2/gpu_poll').read_text().strip(), '1')
                self.assertEqual((setup.ROOT / service / 'data2/ring_size').read_text().strip(), '2048')
            self.assertIn('gpu_direct=1 gpu_poll=1 ring_size=2048', stderr.getvalue())

    def test_ebusy_probe_refuses_before_any_mutation(self):
        import errno as _errno
        setup = self._load()
        with tempfile.TemporaryDirectory() as tmp:
            setup.ROOT = Path(tmp) / 'configfs'
            setup.LAYOUT = Path(tmp) / 'usb4stream-layout.json'
            setup.LAYOUT.write_text('{"old": true}')
            put(setup.ROOT, '0-2.0/data0/ring_size', '1024\n')
            (setup.ROOT / '0-2.0/data3').mkdir(parents=True, exist_ok=True)
            real_write_text = Path.write_text

            def fail_busy(self_path, data, *args, **kwargs):
                if self_path.name == 'ring_size' and '0-2.0' in str(self_path):
                    raise OSError(_errno.EBUSY, 'Device or resource busy')
                return real_write_text(self_path, data, *args, **kwargs)

            stderr = io.StringIO()
            with (mock.patch.dict(os.environ, {'USB4STREAM_PROFILE': 'host'}, clear=False),
                  mock.patch.object(setup.subprocess, 'run'),
                  mock.patch.object(Path, 'write_text', fail_busy),
                  contextlib.redirect_stderr(stderr)):
                self.assertEqual(setup.main(), 1)
            self.assertIn('EBUSY', stderr.getvalue())
            self.assertTrue((setup.ROOT / '0-2.0/data3').exists())
            self.assertTrue(setup.LAYOUT.exists())

    def test_missing_gpu_direct_rolls_back_created_dirs_and_keeps_layout(self):
        setup = self._load()
        with tempfile.TemporaryDirectory() as tmp:
            setup.ROOT = Path(tmp) / 'configfs'
            setup.LAYOUT = Path(tmp) / 'usb4stream-layout.json'
            setup.LAYOUT.write_text('{"old": true}')
            for service in setup.SERVICES:
                for name in ('data0', 'data1'):
                    put(setup.ROOT, f'{service}/{name}/index', '0')
                    put(setup.ROOT, f'{service}/{name}/gpu_direct', '0\n')
                    put(setup.ROOT, f'{service}/{name}/ring_size', '1024\n')
            stderr = io.StringIO()
            with (mock.patch.dict(os.environ, {'USB4STREAM_PROFILE': 'tri'}, clear=False),
                  mock.patch.object(setup.subprocess, 'run'),
                  contextlib.redirect_stderr(stderr)):
                self.assertEqual(setup.main(), 1)
            self.assertIn('requires gpu_direct=1', stderr.getvalue())
            for service in setup.SERVICES:
                self.assertFalse((setup.ROOT / service / 'data2').exists())
                self.assertTrue((setup.ROOT / service / 'data0').exists())
            self.assertEqual(setup.LAYOUT.read_text(), '{"old": true}')

    def test_ring_size_below_32_rejected_for_direct_profiles(self):
        setup = self._load()
        for profile in ('mixed', 'tri'):
            stderr = io.StringIO()
            with (mock.patch.dict(os.environ, {'USB4STREAM_PROFILE': profile, 'USB4STREAM_RING_SIZE': '16'}, clear=False),
                  mock.patch.object(setup.subprocess, 'run'),
                  contextlib.redirect_stderr(stderr)):
                self.assertEqual(setup.main(), 2)
            self.assertIn('32..4096', stderr.getvalue())

    def test_service_unit_includes_environment_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            pair = load(tmp)
            staged = Path(tmp)
            with mock.patch.object(pair, 'out', return_value='render'):
                steps = pair.pair_service_steps(staged / 'driver', staged, [])
            unit = (staged / 'usb4stream-pair.service').read_text()
            self.assertIn('EnvironmentFile=-/etc/default/usb4stream-pair', unit)
            self.assertTrue(any('usb4stream-pair.service' in ' '.join(map(str, s)) for s in steps))


if __name__ == '__main__':
    unittest.main(verbosity=2)

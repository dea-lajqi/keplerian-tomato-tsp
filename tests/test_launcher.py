import contextlib
import errno
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import main
import project_launcher


class SolutionFormats(unittest.TestCase):
    def test_plain_and_wrapped_schedules(self):
        record = {'path':[0,2,1], 'dep':[0,1], 'tof':[1,2]}
        for data in (record, {'solution':record}, {'sol':record},
                     {'path':record['path'], 'transfers':[[0,2,0,1,10],[2,1,1,2,20]]}):
            with self.subTest(data=data):
                self.assertEqual(main.decode(data,3),record)

    def test_reject_malformed_and_inconsistent_schedules(self):
        for bad in (None, {'solution':[]}, {'path':[0,1], 'transfers':[[1,0,0,1]]},
                    {'path':[0,1], 'dep':[1], 'tof':[1], 'transfers':[[0,1,0,1]]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.decode(bad,2)

    def test_results_derive_finish_from_custom_nested_schedule(self):
        _,schedule,_ = main.read_record('easy')
        schedule['tof'][-1] += .125
        with tempfile.TemporaryDirectory() as directory:
            file=Path(directory)/'nested.json'
            file.write_text(json.dumps({'solution':schedule,'arrival_day':0}),encoding='utf-8')
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main.main(['--mode','results','--instance','easy','--solution',str(file)]),0)
        data=json.loads(output.getvalue())
        self.assertEqual(data['finish_days'],schedule['dep'][-1]+schedule['tof'][-1])


class LauncherControls(unittest.TestCase):
    def test_legacy_optimize_default_dispatch(self):
        with patch.object(main,'search',return_value=0) as old:
            self.assertEqual(main.main(['--instance','medium','--mode','optimize']),0)
        self.assertEqual(old.call_args.args[0].seconds,20)

    def test_reject_hard_search(self):
        output=io.StringIO()
        with contextlib.redirect_stderr(output), self.assertRaises(SystemExit) as exit_:
            main.main(['--instance','hard','--mode','optimize','--method','winning'])
        self.assertEqual(exit_.exception.code,2)
        self.assertIn('Hard supports validation',output.getvalue())

    def test_missing_bank_and_atlas_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for instance,flag,file,diagnostic in (('easy','--bank','missing.npz','missing.npz'),
                                                   ('medium','--atlas','missing','witnesses.npy')):
                log=io.StringIO()
                out=root/'output'
                with self.subTest(instance=instance), contextlib.redirect_stderr(log):
                    self.assertEqual(main.main(['--instance',instance,'--mode','optimize','--method','winning',
                                                flag,str(root/file),'--out',str(out)]),1)
                    self.assertFalse(out.exists())
                    self.assertIn(diagnostic,log.getvalue())
                    self.assertIn('docs/LAUNCHER.md',log.getvalue())

    def test_full_reproduction_reports_missing_historical_data_without_starting(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(project_launcher,'ROOT',Path(directory)):
            output=io.StringIO()
            with contextlib.redirect_stderr(output), patch.object(subprocess,'run') as launch:
                self.assertEqual(main.main(['--mode','reproduce','--instance','medium']),1)
            self.assertIn('partial-146-source.json',output.getvalue())
            launch.assert_not_called()

    def test_noninteractive_no_args_still_validates_all(self):
        with patch.object(sys,'argv',['main.py']), patch.object(sys.stdin,'isatty',return_value=False), \
                patch.object(main,'replay',return_value={'esa_valid':True,'strict_valid':True}) as replay:
            self.assertEqual(main.main(),0)
        self.assertEqual([call.args[0] for call in replay.call_args_list],list(main.SPECS))

    def test_visualizations_share_a_snapshot_of_a_changing_input(self):
        _,schedule,_ = main.read_record('easy')
        saved = json.dumps({'solution':schedule}).encode()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root/'nested.json'
            selected.write_bytes(saved)
            out = root/'charts'
            called = []

            def render(name, *arguments):
                snapshots = arguments[arguments.index('--solutions')+1]
                self.assertEqual((snapshots/'easy.json').read_bytes(),saved)
                called.append(name)
                selected.write_bytes(b'{}')
                return 0

            with patch.dict(sys.modules,{'matplotlib':ModuleType('matplotlib')}), \
                    patch.object(project_launcher,'load_evaluator'), patch.object(project_launcher,'script',side_effect=render), \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main.main(['--mode','visualize','--instance','easy','--solution',str(selected),
                                            '--out',str(out)]),0)
            self.assertEqual(called,['plot_results.py','plot_orbits.py'])

    @unittest.skipUnless(os.name=='posix','PTY test uses the Linux/WSL terminal API')
    def test_interactive_menu_in_real_pty(self):
        import pty
        import select
        import time

        parent,child=pty.openpty()
        process=subprocess.Popen([sys.executable,'-B',str(main.ROOT/'main.py')],stdin=child,stdout=child,
                                 stderr=child,cwd=main.ROOT)
        os.close(child)
        output=bytearray()
        try:
            os.write(parent,b'1\n7\n8\n')
            finish=time.monotonic()+10
            while time.monotonic()<finish:
                ready,_,_=select.select([parent],[],[],.2)
                if not ready:
                    continue
                try:
                    block=os.read(parent,65536)
                except OSError as exc:
                    if exc.errno!=errno.EIO:
                        raise
                    break
                if not block:
                    break
                output.extend(block)
            self.assertEqual(process.wait(timeout=2),0)
        finally:
            os.close(parent)
            if process.poll() is None:
                process.kill()
                process.wait()
        display=output.decode(errors='replace')
        self.assertIn('KEPLERIAN TOMATO TSP',display)
        self.assertIn('Mission (days)',display)
        self.assertIn('Archived Easy/Medium',display)


if __name__=='__main__':
    unittest.main()

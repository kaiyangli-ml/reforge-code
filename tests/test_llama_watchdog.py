import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime
import unittest

SCRIPT=Path(__file__).resolve().parents[1]/'llama/scripts/bo_watchdog.py'
spec=importlib.util.spec_from_file_location('bo_watchdog',SCRIPT)
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)

class WatchdogTests(unittest.TestCase):
    def make_db(self,p):
        db=sqlite3.connect(p)
        db.executescript("CREATE TABLE studies(study_id INTEGER,study_name TEXT); CREATE TABLE trials(study_id INTEGER,state TEXT,datetime_complete TEXT); INSERT INTO studies VALUES(1,'ours'); INSERT INTO studies VALUES(2,'other');")
        return db

    def test_counts_use_local_time_and_only_target_study(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'study.db';db=self.make_db(p);now=time.time()
            for study,state,t in [(1,'COMPLETE',now-2000),(1,'PRUNED',now-10),(2,'COMPLETE',now),(1,'RUNNING',None)]:
                db.execute('INSERT INTO trials VALUES(?,?,?)',(study,state,datetime.fromtimestamp(t).isoformat(' ') if t else None))
            db.commit();db.close()
            s=w.snapshot('sqlite:///'+str(p),'ours',now-1800)
            self.assertEqual(s['counts']['COMPLETE'],1)
            self.assertEqual(s['complete_in_window'],0)
            self.assertEqual(s['pruned_in_window'],1)
            self.assertTrue(w.is_livelock(s,1800,1800,100))
            self.assertFalse(w.is_livelock(s,1799,1800,100))
            self.assertFalse(w.is_livelock(s,1800,1800,1))
            self.assertFalse(w.is_livelock({**s,'complete_in_window':1},1800,1800,100))
            self.assertFalse(w.is_livelock({**s,'pruned_in_window':0},1800,1800,100))

    def test_live_prune_loop_is_stopped_and_database_retained(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'study.db';db=self.make_db(p);db.close();state=Path(td)/'state.json'
            code="import sqlite3,time,datetime; c=sqlite3.connect("+repr(str(p))+");\nwhile True:\n c.execute('INSERT INTO trials VALUES(1,?,?)',('PRUNED',datetime.datetime.now().isoformat(' ')));c.commit();time.sleep(.02)"
            cmd=[sys.executable,str(SCRIPT),'--storage-url','sqlite:///'+str(p),'--study','ours','--target','100','--state',str(state),'--window','.3','--interval','.05','--',sys.executable,'-c',code]
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=8)
            self.assertEqual(result.returncode,75,result.stderr)
            self.assertEqual(json.loads(state.read_text())['stop_reason'],'livelock')
            self.assertTrue(p.exists())
            self.assertTrue(state.with_name('event.json').exists())

    def test_livelock_automatically_runs_final_test_and_propagates_failure(self):
        for final_rc in (0, 3):
            with self.subTest(final_rc=final_rc), tempfile.TemporaryDirectory() as td:
                p=Path(td)/'study.db';db=self.make_db(p)
                db.execute("INSERT INTO trials VALUES(1,'COMPLETE','2000-01-01 00:00:00')");db.commit();db.close()
                state=Path(td)/'state.json';marker=Path(td)/'tested'
                code="import os,sys,pathlib,sqlite3,time,datetime;\nif os.environ.get('REFORGE_LLAMA_FINAL_AFTER_LIVELOCK'):\n pathlib.Path("+repr(str(marker))+").write_text('tested');sys.exit("+str(final_rc)+")\nc=sqlite3.connect("+repr(str(p))+")\nwhile True:\n c.execute('INSERT INTO trials VALUES(1,?,?)',('PRUNED',datetime.datetime.now().isoformat(' ')));c.commit();time.sleep(.02)"
                result=subprocess.run([sys.executable,str(SCRIPT),'--auto-finalize','--storage-url','sqlite:///'+str(p),'--study','ours','--target','100','--state',str(state),'--window','.3','--interval','.05','--',sys.executable,'-c',code],capture_output=True,text=True,timeout=8)
                self.assertEqual(result.returncode,final_rc,result.stderr)
                self.assertTrue(marker.exists())
                report=json.loads(state.read_text());self.assertEqual(report['counts']['COMPLETE'],1)
                self.assertEqual(report['state'],'final_test_complete' if final_rc==0 else 'final_test_failed')

    def test_successful_child_is_not_reported_as_livelock(self):
        with tempfile.TemporaryDirectory() as td:
            state=Path(td)/'state.json'
            result=subprocess.run([sys.executable,str(SCRIPT),'--storage-url','sqlite:///'+str(Path(td)/'absent.db'),'--study','ours','--target','100','--state',str(state),'--interval','.05','--',sys.executable,'-c','pass'],capture_output=True,text=True,timeout=8)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(state.read_text())['state'],'launcher_exited')
            self.assertFalse((Path(td)/'absent.db').exists())

if __name__=='__main__':unittest.main()

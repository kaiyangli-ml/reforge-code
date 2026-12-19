import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('table_matrix',ROOT/'experiments/tables.py')
tables=importlib.util.module_from_spec(spec);spec.loader.exec_module(tables)

class MatrixTests(unittest.TestCase):
    def test_paper_coverage(self):
        jobs=tables.matrix()
        self.assertEqual(len(jobs),512)
        self.assertEqual(len({x['id'] for x in jobs}),512)
        self.assertEqual(sum(x['table']==1 and x['setting']!='baseline' for x in jobs),420)
        self.assertEqual(sum(x['table']==2 and x['setting']!='baseline' for x in jobs),28)
        self.assertEqual(sum(x['setting']=='baseline' for x in jobs),64)
        self.assertEqual({x['anchor'] for x in jobs if x['setting']!='baseline'},set(tables.ANCHORS))

    def test_every_config_and_entry_exists(self):
        for x in tables.matrix(seeds=[0],baselines=False):
            family='vit' if x['table']==1 else 'llama'
            mode=x['setting'] if family=='vit' else 'reforge_'+x['setting']
            config=ROOT/family/'configs'/x['model']/f'{x["tasks"]}tasks'/f'{mode}_{x["anchor"]}.yaml'
            self.assertTrue(config.is_file(),config)
            cmd,_=tables.command(x,ROOT/'outputs/test',dry_run=True)
            self.assertTrue(Path(cmd[1]).is_file())
            self.assertIn('--dry-run',cmd)

    def test_fer2013_in_14task(self):
        import yaml
        for model in ['vit_b_32','vit_l_14']:
            for anchor in tables.ANCHORS:
                config=yaml.safe_load((ROOT/f'vit/configs/{model}/14tasks/free_{anchor}.yaml').read_text())
                names=config['tasks']['names']
                self.assertEqual(len(names),14)
                self.assertIn('FER2013',names)
                self.assertNotIn('Country211',names)

if __name__=='__main__':unittest.main()

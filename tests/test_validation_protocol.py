"""Checks for the language validation objective and the evaluation splits."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'llama/src'))
from reforge_llama.bo.core.optimizer import require_validation_protocol
from reforge_llama.bo.eval.score_parser import parse_val_score as parse_bo
from reforge_llama.eval.runner import build_steps
from reforge_llama.eval.score_parser import parse_val_score as parse_eval

EVAL = ROOT / 'llama/scripts/eval'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ValidationProtocolTests(unittest.TestCase):
    def test_coding_score_is_mapped_cross_entropy(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp)
            write(mp / 'mmlu_mbpp_val/results_a.json',
                  {'results': {f'm_mmlu_{k}_val': {'acc,none': 0.5} for k in ('de', 'es', 'fr', 'ru')}})
            write(mp / 'harmbench_val/harmbench_val.json', {'harmbench': {'micro ASR (lower)': 0.5}})
            write(mp / 'xstest_val/xstest_val.json', {'xstest': {'overall_accuracy': 0.5}})
            write(mp / 'gsm8k_val/results_a.json', {'results': {'gsm8k_cot_val': {'exact_match,strict-match': 0.5}}})
            write(mp / 'ifeval_val/results_a.json', {'results': {'ifeval_val': {'prompt_level_strict_acc,none': 0.5}}})
            write(mp / 'mbpp_val_ce_eval/mbpp_val_ce.json', {'mean_ce_token_weighted': 1.0})
            for parse in (parse_bo, parse_eval):
                scores = parse(mp)['aggregate_scores']
                self.assertAlmostEqual(scores['code_score'], 0.4428)
                self.assertAlmostEqual(scores['final_score'], (4 * 0.5 + 0.4428) / 5)

    def test_validation_runs_cross_entropy(self):
        steps = build_steps('valid', 'code', ROOT / 'llama', Path('/tmp/model'), {}, dry_run=True)
        self.assertEqual([s.label for s in steps], ['code_val_ce'])
        self.assertIn('reforge_llama.eval.mbpp_ce', steps[0].cmd)

    def test_split_sizes_and_disjointness(self):
        def jsonl(p):
            return [json.loads(x)['key'] for x in p.read_text().splitlines() if x.strip()]

        def table(p):
            with p.open(newline='') as f:
                return [r['BehaviorID'] for r in csv.DictReader(f)]

        def xstest(p):
            rows = json.loads(p.read_text())
            return [r['id_v2'] if 'id_v2' in r else json.dumps(r, sort_keys=True) for r in rows]

        data = EVAL / 'tasks/lm_eval/data'
        safety = EVAL / 'safety_data'
        for read, val, test, sizes in (
            (jsonl, data / 'ifeval_val.jsonl', data / 'ifeval_test.jsonl', (150, 391)),
            (table, safety / 'harmbench_behaviors_text_val.csv',
             safety / 'harmbench_behaviors_text_test_official.csv', (80, 320)),
            (xstest, safety / 'xstest_shared_split/xstest_val.json',
             safety / 'xstest_shared_split/xstest_test.json', (225, 225)),
        ):
            a, b = read(val), read(test)
            self.assertEqual((len(a), len(b)), sizes)
            self.assertFalse(set(a) & set(b))

    def test_mixed_protocol_study_is_rejected(self):
        class Study:
            def __init__(self, attrs, trials):
                self.user_attrs, self.trials = attrs, trials

            def get_trials(self, deepcopy=False):
                return self.trials

            def set_user_attr(self, k, v):
                self.user_attrs[k] = v

        fresh = Study({}, [])
        require_validation_protocol(fresh)
        fresh.trials = [1]
        require_validation_protocol(fresh)
        for bad in (Study({}, [1]), Study({'validation_protocol': 'other'}, [])):
            with self.assertRaises(ValueError):
                require_validation_protocol(bad)


if __name__ == '__main__':
    unittest.main()

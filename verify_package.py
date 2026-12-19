"""Offline package verification; never starts experiments or downloads assets."""
import ast
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
count = 0
for path in root.rglob('*.py'):
    tree = ast.parse(path.read_text(), filename=str(path))
    count += 1
    for node in ast.walk(tree):
        modules = ([node.module] if isinstance(node, ast.ImportFrom) and node.level == 0
                   else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
        for module in modules:
            if not module:
                continue
            prefix = ('llama/src' if module.startswith('reforge_llama')
                      else 'vit' if module.startswith('src.') else None)
            if prefix:
                target = root / prefix / Path(*module.split('.'))
                assert target.with_suffix('.py').exists() or target.is_dir(), (path, module)
for path in root.rglob('*.sh'):
    subprocess.run(['bash', '-n', str(path)], check=True)
for track in ['vit', 'llama']:
    for mode in ['free', 'assisted']:
        args = (['--model', 'ViT-B-32', '--task-suite', '8tasks', '--anchor', 'iso_cts', '--method', mode]
                if track == 'vit' else ['llama32_3b', '--method', 'tsv', '--setting', 'reforge_'+mode])
        result = subprocess.run(['bash', str(root / track / 'run.sh'), *args, '--dry-run'], text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        print(f'{track} {mode}: dry-run passed')
print(f'{count} Python files parsed; internal imports and shell syntax passed.')

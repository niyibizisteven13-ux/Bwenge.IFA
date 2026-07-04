import sys
from pathlib import Path
p = Path('docker-compose.prod.yml')
if not p.exists():
    print('docker-compose.prod.yml not found')
    sys.exit(2)
try:
    import yaml
except Exception:
    print('PyYAML not installed, attempting to install...')
    import subprocess
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pyyaml'])
    import yaml

data = None
with p.open('r', encoding='utf-8') as f:
    try:
        data = yaml.safe_load(f)
    except Exception as e:
        print('Failed to parse YAML:', e)
        sys.exit(3)

# Dump back in canonical form
try:
    s = yaml.safe_dump(data, sort_keys=False, default_flow_style=False, allow_unicode=True)
except TypeError:
    # Older PyYAML may not support sort_keys
    s = yaml.safe_dump(data, default_flow_style=False, allow_unicode=True)

# Write to a temp file then replace if changed
t = p.with_suffix('.normalized.yml')
with t.open('w', encoding='utf-8') as f:
    f.write(s)

orig = p.read_text(encoding='utf-8')
if orig.strip() == s.strip():
    print('No changes needed; compose file is already canonical.')
    t.unlink()
    sys.exit(0)
else:
    p.write_text(s, encoding='utf-8')
    print('Wrote normalized docker-compose.prod.yml (comments may have been removed).')
    sys.exit(0)

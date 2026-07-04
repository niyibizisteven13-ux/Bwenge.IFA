import json
import pathlib
import urllib.error
import urllib.request

root = pathlib.Path(__file__).parent.parent
env_path = root / '.env'
if not env_path.exists():
    raise FileNotFoundError(f'.env not found at {env_path}')

env = {}
for line in env_path.read_text().splitlines():
    line = line.strip()
    if not line or line.startswith('#'):
        continue
    if '=' not in line:
        continue
    key, value = line.split('=', 1)
    env[key.strip()] = value.strip().strip('"')

print('Loaded NIM env vars:')
for key in ['NVIDIA_NIM_BASE_URL', 'NVIDIA_NIM_MODEL', 'NVIDIA_NIM_API_KEY']:
    print(f'  {key}:', 'present' if env.get(key) else 'missing')

local_url = 'http://127.0.0.1:3000'
prompts = [
    'hey',
    'what is university of Rwanda',
    'yes go ahead',
    'medecine',
    'huye campus',
    'search news trending now in Rwanda',
]

print('\n=== /api/reason?debug=true results ===')
for prompt in prompts:
    print('\n--- PROMPT:', prompt, '---')
    body = json.dumps({'query': prompt, 'agentType': 'Compliance'}).encode('utf-8')
    req = urllib.request.Request(
        local_url + '/api/reason?debug=true',
        data=body,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            text = resp.read().decode('utf-8', errors='replace')
            print('STATUS', resp.status, resp.reason)
            print(text)
    except urllib.error.HTTPError as e:
        print('HTTP ERROR', e.code, e.reason)
        print(e.read().decode('utf-8', errors='replace'))
    except Exception as e:
        print('ERROR', repr(e))

print('\n=== Direct NIM raw responses ===')
if not env.get('NVIDIA_NIM_BASE_URL') or not env.get('NVIDIA_NIM_API_KEY') or not env.get('NVIDIA_NIM_MODEL'):
    print('Missing one or more NIM env vars, skipping direct NIM calls.')
else:
    for prompt in prompts[1:]:
        print('\n--- PROMPT:', prompt, '---')
        payload = json.dumps({
            'model': env['NVIDIA_NIM_MODEL'],
            'messages': [
                {'role': 'system', 'content': 'You are a helpful, honest assistant.'},
                {'role': 'user', 'content': prompt}
            ],
            'max_tokens': 200,
            'temperature': 0.2,
            'top_p': 0.9,
        }).encode('utf-8')
        req = urllib.request.Request(
            env['NVIDIA_NIM_BASE_URL'],
            data=payload,
            headers={
                'Content-Type': 'application/json',
                'Authorization': f"Bearer {env['NVIDIA_NIM_API_KEY']}"
            },
            method='POST'
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode('utf-8', errors='replace')
                print('STATUS', resp.status, resp.reason)
                print(body)
        except urllib.error.HTTPError as e:
            print('HTTP ERROR', e.code, e.reason)
            print(e.read().decode('utf-8', errors='replace'))
        except Exception as e:
            print('ERROR', repr(e))

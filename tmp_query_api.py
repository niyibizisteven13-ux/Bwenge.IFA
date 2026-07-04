import json
import urllib.request
import urllib.error

base = 'http://127.0.0.1:4580'
for q in ['hey', 'what is Rwanda stock exchange']:
    body = json.dumps({'query': q, 'agentType': 'Compliance'}).encode()
    req = urllib.request.Request(base + '/api/reason?debug=true', data=body, headers={'Content-Type': 'application/json'}, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            print('Q=', q)
            print(r.read().decode('utf-8', 'replace'))
            print('---')
    except Exception as e:
        print('ERR', q, e)
        print('---')

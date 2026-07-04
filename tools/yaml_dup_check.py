from collections import defaultdict
import re
p='docker-compose.prod.yml'
with open(p,'r',encoding='utf-8') as f:
    lines=f.readlines()
stack=[(0,defaultdict(list))]
errors=[]
for i,l in enumerate(lines,1):
    if l.lstrip().startswith('#'):
        continue
    m=re.match(r'^(\s*)([^:\n][^:]*):',l)
    if m:
        indent=len(m.group(1))
        key=m.group(2).strip()
        # find parent with indent<current
        while stack and stack[-1][0]>=indent:
            stack.pop()
        if not stack:
            stack=[(0,defaultdict(list))]
        cur=stack[-1][1]
        if key in cur:
            errors.append((i, key))
        cur[key].append(i)
        # push new level
        stack.append((indent, defaultdict(list)))

if errors:
    print('Duplicate keys detected:')
    for ln,k in errors:
        print(f'Line {ln}: {k}')
else:
    print('No duplicate mapping keys detected')

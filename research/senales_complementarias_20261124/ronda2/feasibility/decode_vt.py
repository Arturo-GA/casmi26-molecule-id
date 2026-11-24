import re, ast, base64, sys, os
src = open(sys.argv[1], encoding='utf-8').read()
i = src.index('_VT_FILES = ')
j = src.index('\n', i)
d = ast.literal_eval(src[i + len('_VT_FILES = '):j])
os.makedirs(sys.argv[2], exist_ok=True)
for k, v in d.items():
    b = base64.b64decode(v)
    open(os.path.join(sys.argv[2], k), 'wb').write(b)
    print(k, len(b))

import json

with open('tubes datmin.ipynb', encoding='utf-8') as f:
    c = json.load(f)

with open('notebook_code.py', 'w', encoding='utf-8') as out:
    for cell in c['cells']:
        if cell['cell_type'] == 'code':
            out.write(''.join(cell['source']) + '\n\n')

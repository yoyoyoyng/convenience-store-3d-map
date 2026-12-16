"""s22: 사진 검수로 교정한 상품명을 web3d/data/store.json 에 적용한다.

입력  outputs/s22_names/store_before_names.json  (교정 전 원본, 수정하지 않음)
      outputs/s22_names/names_reviewed.txt       ("번호 이름"; '-' 상품 아님, '?' 판독 불가, '=' OCR 이름 유지)
출력  web3d/data/store.json, outputs/s22_names/removed.json, outputs/s22_names/report.json
주의: s17b 를 다시 돌리면 store.json 이 OCR 원본 이름으로 돌아가므로 이 스크립트를 다시 실행할 것.
"""
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent
D = R / 'outputs/s22_names'
MERGE_M = 0.6
norm = lambda s: re.sub(r'\s+', '', s).lower()

store = json.load(open(D / 'store_before_names.json'))
names = {}
for l in open(D / 'names_reviewed.txt'):
    l = l.strip()
    if l and not l.startswith('#'):
        i, n = l.split(' ', 1)
        assert int(i) not in names, i
        names[int(i)] = n.strip()
assert set(names) == {int(p['id'][1:]) for p in store['products']}

kept, removed, renamed = [], [], 0
for p in store['products']:
    n = names[int(p['id'][1:])]
    if n in '-?':
        removed.append({'id': p['id'], 'ocr_name': p['name'], 'image': p['image'],
                        'reason': '상품 아님' if n == '-' else '사진으로 판독 불가'})
        continue
    p['ocr_name'] = p['name']
    if n != '=':
        renamed += norm(n) != norm(p['name'])
        p['name'] = n
    p['name_source'] = '사진 검수'
    kept.append(p)

# 같은 진열대에서 0.6 m 안에 있는 같은 이름 = OCR 오독으로 갈라졌던 같은 상품
groups = defaultdict(list)
for p in sorted(kept, key=lambda p: -p['n_observations']):
    for rep in groups[(p['fixture_id'], norm(p['name']))]:
        if p['xyz'] and rep['xyz'] and math.dist(p['xyz'], rep['xyz']) <= MERGE_M:
            rep['n_observations'] += p['n_observations']
            rep['name_variants'] = list(dict.fromkeys(rep['name_variants'] + p['name_variants']))
            rep['frames'] = sorted(set(rep['frames']) | set(p['frames']))
            rep.setdefault('merged_ids', []).append(p['id'])
            break
    else:
        groups[(p['fixture_id'], norm(p['name']))].append(p)
out = sorted((p for g in groups.values() for p in g), key=lambda p: p['id'])

cnt = Counter(p['fixture_id'] for p in out)
for f in store['fixtures']:
    if 'n_products' in f: f['n_products'] = cnt[f['id']]
# 지도 표시 : 온장고 네모는 지도에서 숨기고(상품 검색은 됨), 아래 벽에 전자레인지·커피머신 카운터 표시
for f in store['fixtures']:
    if f['id'] == 'X21': f['hide_on_map'] = True
    if f['id'] == 'W_BOTTOM':
        f.update(label='전자레인지 및 커피머신', user_label='전자레인지 및 커피머신', user_labeled=True, estimated=False,
                 categories=['편의시설'], facility=True, height=0.95)
store['products'] = out
store['meta']['n_products'] = len(out)
store['meta']['note'] = ('상품 위치는 자동 검출(YOLO+SfM), 상품명은 OCR 초안을 상품 사진과 대조해 교정함. '
    '사진으로도 읽을 수 없는 항목은 등록하지 않음. 진열대는 3D 재구성에서 자동 검출.')
json.dump(store, open(R / 'web3d/data/store.json', 'w'), ensure_ascii=False)
json.dump(removed, open(D / 'removed.json', 'w'), ensure_ascii=False, indent=1)
rep = {'before': len(names), 'renamed': renamed, 'name_ok': len(kept) - renamed,
       'merged_away': len(kept) - len(out), 'removed': dict(Counter(r['reason'] for r in removed)),
       'after': len(out), 'per_fixture': dict(cnt.most_common())}
json.dump(rep, open(D / 'report.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(rep, ensure_ascii=False, indent=1))

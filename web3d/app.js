import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import * as GS from './vendor/gaussian-splats-3d.module.js';

// world frame (s16): metres, y up, floor y = 0. Splat (s14/s19), fixtures (s18) and products (s17) share it.
const COLORS = { '라면': 0xf47c20, '음료수': 0x2f7bd8, '봉지과자': 0xd7262e, '생활용품': 0x2e9e5b,
  '냉장식품(우유·커피·도시락)': 0x22b5c4, '과자·초콜릿·젤리': 0xc04fd0, '계산대 주변': 0x777777, '편의시설': 0x22a39a, '진열대': 0xb8beba };

const $ = (id) => document.getElementById(id);
const store = await (await fetch('data/store.json')).json();
const fixtures = Object.fromEntries(store.fixtures.map((f) => [f.id, f]));
const products = store.products;
const norm = (s) => (s || '').normalize('NFKC').toUpperCase().replace(/[^0-9A-Z가-힣]/g, '');
products.forEach((p) => { p._key = norm(p.name); });
const mobile = () => innerWidth < 900;

// ---------- scene
const view = $('view');
const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(devicePixelRatio, mobile() ? 1.5 : 2));
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x20242a);
const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 200);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.495; controls.minDistance = 0.2; controls.maxDistance = 30;
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f8c, 1.6));

// photoreal gaussian splat
const splat = new GS.DropInViewer({ sharedMemoryForWorkers: false, gpuAcceleratedSort: false, dynamicScene: false });
scene.add(splat);
splat.addSplatScene(store.meta.splat, { showLoadingUI: false, progressiveLoad: true, splatAlphaRemovalThreshold: 8,
  onProgress: (pct) => { $('loadPct').textContent = `${Math.round(pct)}%`; } })
  .then(() => { splatReady = true; $('loading').hidden = true; })
  .catch((e) => { splatFailed = true; $('loading').textContent = '실사 3D를 불러오지 못했습니다 – 지도만 표시합니다.'; setMode('box'); console.error(e); });
let splatReady = false, splatFailed = false;

function label(text, pos, color = '#1d2320', scale = 1) {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  const fs = 44; g.font = `700 ${fs}px sans-serif`;
  const w = Math.ceil(g.measureText(text).width) + 28; c.width = w; c.height = fs + 22;
  g.font = `700 ${fs}px sans-serif`; g.fillStyle = 'rgba(255,255,255,0.9)';
  g.beginPath(); g.roundRect(0, 0, w, c.height, 16); g.fill();
  g.fillStyle = color; g.textBaseline = 'middle'; g.fillText(text, 14, c.height / 2 + 2);
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, sizeAttenuation: false }));
  const h = 0.032 * scale * (mobile() ? 1.25 : 1); sp.scale.set(h * w / c.height, h, 1); sp.position.copy(pos); sp.renderOrder = 10;
  return sp;
}

// fixtures: translucent pickable boxes on the real shelf footprints
const fxMeshes = [];
const productCount = {};
products.forEach((p) => { productCount[p.fixture_id] = (productCount[p.fixture_id] || 0) + 1; });
const catOf = (f) => (f.categories && f.categories[0]) || f.label;
for (const f of store.fixtures) {
  if (f.hide_on_map || !(productCount[f.id] || f.facility)) continue;               // only shelves with recognised products are interactive
  const pts = f.polygon.map(([x, z]) => new THREE.Vector3(x, 0, z));
  const c = pts.reduce((s, v) => s.add(v), new THREE.Vector3()).multiplyScalar(1 / pts.length);
  const len = pts[0].distanceTo(pts[1]), dep = pts[1].distanceTo(pts[2]);
  const h = Math.max(0.6, f.height || 1.6);
  const col = COLORS[catOf(f)] ?? COLORS['진열대'];
  const mat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.0, depthWrite: false });
  const m = new THREE.Mesh(new THREE.BoxGeometry(len, h, dep), mat);
  m.position.copy(c).setY(h / 2);
  m.rotation.y = -Math.atan2(pts[1].z - pts[0].z, pts[1].x - pts[0].x);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.9 }));
  m.add(edges);
  m.userData = { fixture: f, baseColor: col, edges, h };
  scene.add(m); fxMeshes.push(m);
  const short = f.label.replace(/\s*\(.*\)/, '') + (f.estimated ? '*' : '');
  m.userData.label = label(f.facility ? short : `${short} · ${productCount[f.id]}`, c.clone().setY(h + 0.25), '#1d2320', 0.8);
  m.userData.labelY = h + 0.25;
  m.userData.major = f.facility || productCount[f.id] >= (mobile() ? 30 : 20);
  scene.add(m.userData.label);
}
// map view: every shelf as a lit 3-D model (panels + boards), every registered product as a block at its measured position
const shelfMap = new THREE.Group(); scene.add(shelfMap);
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap; renderer.shadowMap.autoUpdate = false;
const sun = new THREE.DirectionalLight(0xffffff, 1.9); sun.castShadow = true; shelfMap.add(sun, sun.target);
const BLOCK = new THREE.BoxGeometry(0.11, 0.17, 0.11);
function buildShelf(m) {
  const f = m.userData.fixture, { width: L, height: H, depth: D } = m.geometry.parameters;
  const g = new THREE.Group(); g.position.set(m.position.x, 0, m.position.z); g.rotation.y = m.rotation.y; g.updateMatrixWorld();
  // open side of the shelf = side it was filmed from (fallback: towards the middle of the store)
  const from = g.worldToLocal(f.view ? new THREE.Vector3(...f.view.pos) : new THREE.Vector3(0, 0, 0));
  const side = from.z >= 0 ? 1 : -1;
  const col = new THREE.Color(m.userData.baseColor);
  const mats = [];
  const mat = (c) => { const x = new THREE.MeshLambertMaterial({ color: c }); mats.push(x); return x; };
  const body = mat(col), board = mat(col.clone().lerp(new THREE.Color(0xffffff), 0.72)), item = mat(0xffffff);
  const box = (w, h, d, x, y, z, mt) => {
    const b = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mt); b.position.set(x, y, z);
    b.castShadow = b.receiveShadow = true; g.add(b);
  };
  if (f.facility) {                                  // plain counter, no product shelves
    box(L, H - 0.05, D, 0, (H - 0.05) / 2, 0, body); box(L + 0.06, 0.05, D + 0.06, 0, H - 0.025, 0, board);
    m.userData.mats = mats; m.userData.out = new THREE.Vector3(0, 0, 0); shelfMap.add(g); return;
  }
  const T = 0.04, n = H > 1.6 ? 4 : 3, base = 0.14, gap = (H - base - T) / n;
  box(L, H, T, 0, H / 2, -side * (D / 2 - T / 2), body);                                   // back
  for (const e of [-1, 1]) box(T, H, D, e * (L / 2 - T / 2), H / 2, 0, body);              // ends
  box(L, base, D, 0, base / 2, 0, body); box(L, T, D, 0, H - T / 2, 0, body);              // plinth, top
  for (let i = 1; i < n; i++) box(L - 2 * T, 0.025, D - T, 0, base + i * gap, side * T / 2, board);
  const list = products.filter((q) => q.fixture_id === f.id && q.xyz);
  if (list.length) {
    const im = new THREE.InstancedMesh(BLOCK, item, list.length), o = new THREE.Object3D(), c = new THREE.Color();
    list.forEach((q, i) => {
      const v = g.worldToLocal(new THREE.Vector3(...q.xyz));
      const row = THREE.MathUtils.clamp(Math.floor((v.y - base) / gap), 0, n - 1);         // stand on the board below it
      o.position.set(THREE.MathUtils.clamp(v.x, -L / 2 + 0.11, L / 2 - 0.11), base + row * gap + 0.1, side * (D / 2 - 0.07 - (i % 2) * 0.1));
      o.updateMatrix(); im.setMatrixAt(i, o.matrix);
      im.setColorAt(i, c.copy(col).lerp(new THREE.Color(i % 3 ? 0xffffff : 0x222222), [0.25, 0.45, 0.65][i % 3]));
    });
    im.castShadow = true; g.add(im);
  }
  m.userData.mats = mats;
  m.userData.out = new THREE.Vector3(0, 0, side).applyAxisAngle(new THREE.Vector3(0, 1, 0), m.rotation.y);
  shelfMap.add(g);
}
fxMeshes.forEach(buildShelf);
let mode = 'box';   // box = floor-plan map (overview), real = photoreal view (after a shelf / product is chosen)
function styleFixtures() {
  for (const m of fxMeshes) {
    const on = highlighted.has(m.userData.fixture.id), any = highlighted.size > 0;
    m.material.opacity = mode === 'real' && on ? 0.22 : 0.0;
    m.userData.edges.material.opacity = mode === 'box' ? (on ? 0.9 : 0) : (any && !on ? 0.15 : 0.9);
    for (const x of m.userData.mats) { x.transparent = any && !on; x.opacity = any && !on ? 0.25 : 1; x.needsUpdate = true; }
    m.userData.label.visible = mode === 'box' ? (any ? on : m.userData.major) : on;
  }
}
function setMode(md) {
  if (md === 'real' && splatFailed) md = 'box';
  mode = md; splat.visible = md === 'real';
  $('modeBtn').hidden = md !== 'real';
  $('legend').hidden = md === 'real';
  $('loading').hidden = md !== 'real' || splatReady;
  $('hint').textContent = md === 'real' ? (mobile() ? '드래그로 둘러보기' : '드래그: 둘러보기 · ◀ 지도: 매장 지도로 돌아가기')
    : (mobile() ? '진열대를 누르면 실사로 보여 줘요' : '진열대를 누르면 실사 화면으로 보여 줍니다 · 상품명을 검색해 보세요');
  scene.background = new THREE.Color(md === 'real' ? 0x20242a : 0xf4f5f2);
  floor.material.color.set(md === 'real' ? 0xcfcac0 : 0xe9e4da);
  shelfMap.visible = md === 'box'; floor.visible = md === 'real';
  renderer.setPixelRatio(Math.min(devicePixelRatio, md === 'box' ? 3 : (mobile() ? 1.5 : 2)));   // map is cheap: draw it sharper
  for (const m of fxMeshes) {        // map labels sit in front of the open side so neighbouring shelves do not overlap
    const l = m.userData.label.position, o = m.userData.out;
    const edge = Math.abs(m.position.x - fc.x) > 0.35 * fs.x && Math.abs(o.x) > 0.7, back = m.position.z < fc.z - 0.35 * fs.z && o.z > 0.7;
    const d = md !== 'box' || back ? 0 : edge && mobile() ? 1.7 : 0.55;
    l.set(m.position.x + m.userData.out.x * d, m.userData.labelY, m.position.z + o.z * d + (md === 'box' && edge ? (mobile() ? 3.1 : 2.0) : 0));
  }
  styleFixtures();
}
// the glossy tile floor is not reconstructed (reflections) -> plain floor plane under the splat
const fb = new THREE.Box3(); fxMeshes.forEach((m) => fb.expandByObject(m));
const fs = fb.getSize(new THREE.Vector3()), fc = fb.getCenter(new THREE.Vector3());
const floor = new THREE.Mesh(new THREE.PlaneGeometry(fs.x + 1.2, fs.z + 1.2), new THREE.MeshBasicMaterial({ color: 0xcfcac0 }));
floor.rotation.x = -Math.PI / 2; floor.position.set(fc.x, -0.01, fc.z); scene.add(floor);

const mapFloor = new THREE.Mesh(new THREE.BoxGeometry(fs.x + 1.2, 0.12, fs.z + 1.2), new THREE.MeshLambertMaterial({ color: 0xe9e4da }));
mapFloor.position.set(fc.x, -0.07, fc.z); mapFloor.receiveShadow = true; shelfMap.add(mapFloor);
sun.position.set(fc.x - 4, 10, fc.z + 5); sun.target.position.set(fc.x, 0, fc.z);
Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 25 });
sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0015; renderer.shadowMap.needsUpdate = true;

// legend
$('legend').innerHTML = [...new Set(fxMeshes.map((m) => catOf(m.userData.fixture)))]
  .map((k) => `<div><i style="background:#${(COLORS[k] ?? 0xb8beba).toString(16).padStart(6, '0')}"></i>${k}</div>`).join('')
  + '<div style="color:#666">실사 = 영상으로 재구성한 3D · * = 영상으로 추정한 진열대</div>';

// product markers at their reconstructed 3-D positions
const markerGeo = new THREE.SphereGeometry(0.03, 16, 12);
const markers = new THREE.Group(); scene.add(markers);
const productPos = (p) => (p.xyz ? new THREE.Vector3(...p.xyz) : null);
function showMarkers(list, color = 0xffd400) {
  markers.clear();
  for (const p of list) {
    const pos = productPos(p); if (!pos) continue;
    const s = new THREE.Mesh(markerGeo, new THREE.MeshBasicMaterial({ color, depthTest: false }));
    s.renderOrder = 5; s.position.copy(pos); s.userData.product = p; markers.add(s);
  }
}

// ---------- camera
const bb = new THREE.Box3();
fxMeshes.forEach((m) => bb.expandByObject(m));
const roomC = bb.getCenter(new THREE.Vector3()).setY(0), roomS = bb.getSize(new THREE.Vector3());
function freeArea() {
  // screen region not covered by the header (top), the list panel (right on desktop) or the sheet (bottom on phones)
  const w = innerWidth, h = innerHeight, top = ($('top').offsetHeight || 120) + 6;
  return mobile() ? { x0: 0, x1: w, y0: top, y1: h * 0.66 } : { x0: 0, x1: w - 400, y0: top, y1: h };
}
function applyViewOffset() {
  const w = innerWidth, h = innerHeight, a = freeArea();
  camera.setViewOffset(w, h, w / 2 - (a.x0 + a.x1) / 2, h / 2 - (a.y0 + a.y1) / 2, w, h);
}
function resetView() {
  const a = freeArea();
  const vfov0 = THREE.MathUtils.degToRad(camera.fov), hfov0 = 2 * Math.atan(Math.tan(vfov0 / 2) * camera.aspect);
  const vfov = 2 * Math.atan(Math.tan(vfov0 / 2) * (a.y1 - a.y0) / innerHeight);
  const hfov = 2 * Math.atan(Math.tan(hfov0 / 2) * (a.x1 - a.x0) / innerWidth);
  const k = mode === 'box' ? (mobile() ? 1.3 : 1.12) : (mobile() ? 1.35 : 1.1);
  const dist = k * Math.max((roomS.x / 2) / Math.tan(hfov / 2), (roomS.z / 2) / Math.tan(vfov / 2)) + 1;
  const el = THREE.MathUtils.degToRad(mode === 'box' ? 52 : 50);   // map: tilted so the shelves read as 3-D
  const tz = 0;
  controls.target.copy(roomC).add(new THREE.Vector3(0, 0, tz));
  camera.position.copy(controls.target).add(new THREE.Vector3(0, dist * Math.sin(el), dist * Math.cos(el)));
  controls.update();
}
let fly = null;
function flyTo(target, dist = 4) {
  const az = Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z);
  const el = THREE.MathUtils.degToRad(45);
  dist *= mobile() ? 1.35 : 1.05;
  const dir = new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
  fly = { t: 0, p0: camera.position.clone(), q0: controls.target.clone(), q1: target.clone(), p1: target.clone().add(dir.multiplyScalar(dist)) };
}
function flyView(v, back = 1.0) {
  // v = {pos, target}: a real capture position from the videos (sharpest splat view)
  const q1 = new THREE.Vector3(...v.target), p1 = new THREE.Vector3(...v.pos);
  if (camera.aspect < 1 && back !== 1) p1.sub(q1).multiplyScalar(back).add(q1);   // portrait phone: show a bit more width
  fly = { t: 0, p0: camera.position.clone(), q0: controls.target.clone(), q1, p1 };
}
function goReal() { if (mode !== 'real') setMode('real'); }
function goMap() { setMode('box'); resetView(); }
function flyFacing(f, target, dist) {
  // look at a shelf from the aisle side: the side of the footprint the products were filmed from
  const list = products.filter((p) => p.fixture_id === f.id && p.xyz);
  const c = new THREE.Vector3(...f.center.length === 2 ? [f.center[0], 0, f.center[1]] : f.center);
  const pc = list.length ? list.reduce((s, p) => s.add(new THREE.Vector3(p.xyz[0], 0, p.xyz[2])), new THREE.Vector3()).multiplyScalar(1 / list.length) : c;
  const a0 = new THREE.Vector3(f.axis[0][0], 0, f.axis[0][1]), a1 = new THREE.Vector3(f.axis[1][0], 0, f.axis[1][1]);
  const along = a1.clone().sub(a0).normalize();
  let n = new THREE.Vector3(-along.z, 0, along.x);
  if (pc.clone().sub(c).dot(n) < 0) n.negate();
  dist *= mobile() ? 1.35 : 1.05;
  const p1 = target.clone().add(n.multiplyScalar(dist * 0.8)).setY(target.y + dist * 0.6);
  fly = { t: 0, p0: camera.position.clone(), q0: controls.target.clone(), q1: target.clone(), p1 };
}
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h); camera.aspect = w / h;
  camera.fov = camera.aspect < 1 ? 68 : 55;        // wider view on portrait phones
  applyViewOffset(); camera.updateProjectionMatrix();
}
addEventListener('resize', resize); resize(); resetView();
window.__dbg = { THREE, camera, controls, splat, scene, roomC, roomS };

let highlighted = new Set();
function setHighlight(ids) { highlighted = new Set(ids); styleFixtures(); }
renderer.setAnimationLoop((t) => {
  if (fly) {
    fly.t = Math.min(1, fly.t + 0.035); const e = 1 - Math.pow(1 - fly.t, 3);
    camera.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.q0, fly.q1, e);
    if (fly.t >= 1) fly = null;
  }
  const pulse = 0.5 + 0.5 * Math.sin(t / 220);
  for (const m of fxMeshes) if (highlighted.has(m.userData.fixture.id)) m.userData.edges.material.opacity = 0.5 + 0.5 * pulse;
  markers.children.forEach((s) => s.scale.setScalar(1 + 0.35 * Math.sin(t / 180)));
  controls.update(); renderer.render(scene, camera);
});

// ---------- UI
const sheet = $('sheet');
$('grip').onclick = () => sheet.classList.toggle('expanded');
$('resetBtn').onclick = () => { goMap(); setHighlight([]); markers.clear(); };
$('modeBtn').onclick = () => goMap();
const levelTxt = (p) => p.shelf_level ? `${p.shelf_level}단 (아래에서, 총 ${p.shelf_levels_total}단)` : '칸 정보 없음';
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function itemHTML(p) {
  const f = fixtures[p.fixture_id];
  return `<div class="item" data-id="${p.id}"><img loading="lazy" src="${p.image}" alt="">
    <div><div class="t">${esc(p.name)}</div>
    <div class="s"><span class="badge">${f ? esc(f.label) + (f.estimated ? '*' : '') : '진열대 미배정'}</span>${levelTxt(p)}</div></div></div>`;
}
function bindItems() {
  $('sheetBody').querySelectorAll('.item').forEach((el) => {
    el.onclick = () => openProduct(products.find((p) => p.id === el.dataset.id));
  });
}
function search(q) {
  const k = norm(q);
  if (!k) { $('sheetTitle').textContent = '상품 검색 또는 진열대를 선택하세요'; $('sheetSub').textContent = `등록 상품 ${products.length}개`; $('sheetBody').innerHTML = ''; setHighlight([]); markers.clear(); if (mode === 'real') goMap(); return; }
  const hits = products.filter((p) => p._key.includes(k)).sort((a, b) => b.n_observations - a.n_observations);
  $('sheetTitle').textContent = `“${q}” 검색 결과 ${hits.length}개`;
  const fids = [...new Set(hits.map((p) => p.fixture_id).filter(Boolean))];
  $('sheetSub').textContent = fids.length ? `진열대: ${[...new Set(fids.map((i) => fixtures[i].label))].join(', ')}` : '';
  $('sheetBody').innerHTML = hits.length ? hits.slice(0, 200).map(itemHTML).join('') : '<div class="empty">찾는 상품이 없습니다. (영상에서 상품명이 확인된 상품만 검색됩니다)</div>';
  bindItems(); setHighlight(fids); showMarkers(hits);
  const pts = hits.filter((p) => p.xyz);
  // any hit -> straight to the photoreal view: one product = its capture view, one shelf = the shelf view,
  // several shelves = the best-observed hit (the list lets the user jump to the others)
  const top = hits.find((p) => p.view);
  if (hits.length === 1 && hits[0].view) { goReal(); flyView(hits[0].view, 1.3); }
  else if (fids.length === 1 && fixtures[fids[0]].view) { goReal(); flyView(fixtures[fids[0]].view); }
  else if (top) { goReal(); flyView(top.view, 1.3); }
  else if (mode === 'real') goMap();
}
let timer; $('q').addEventListener('input', (e) => { clearTimeout(timer); timer = setTimeout(() => search(e.target.value.trim()), 180); });
$('clearBtn').onclick = () => { $('q').value = ''; search(''); };

function openFixture(f) {
  const list = products.filter((p) => p.fixture_id === f.id);
  $('sheetTitle').textContent = f.label + (f.estimated ? ' (추정)' : '');
  $('sheetSub').textContent = f.facility ? '편의시설' : `등록 상품 ${list.length}개 · 진열대 ID ${f.id}`;
  const by = {};
  list.forEach((p) => { (by[p.shelf_level || 0] ||= []).push(p); });
  const keys = Object.keys(by).map(Number).sort((a, b) => (b || -1) - (a || -1));
  $('sheetBody').innerHTML = list.length ? keys.map((l) => `<div class="lvl">${l ? `${l}단 (아래에서 ${l}번째)` : '칸 정보 없음'} · ${by[l].length}개</div>` +
    by[l].sort((a, b) => b.n_observations - a.n_observations).map(itemHTML).join('')).join('')
    : `<div class="empty">${f.facility ? '상품 진열대가 아닌 이용 시설입니다.' : '이 진열대에서 이름이 인식된 상품이 없습니다.'}</div>`;
  bindItems(); setHighlight([f.id]); if (list.length <= 40) showMarkers(list, 0x00c2ff); else markers.clear();
  const m = fxMeshes.find((x) => x.userData.fixture.id === f.id);
  if (f.facility) { goMap(); return; }              // filmed too little for a clean photoreal view
  goReal();
  if (f.view) flyView(f.view);
  else if (m) flyFacing(f, m.position.clone().setY(0.9), Math.max(2.6, m.geometry.parameters.width * 1.1));
  if (!mobile()) sheet.classList.add('expanded');
}
function openProduct(p) {
  $('mImg').src = p.image; $('mName').textContent = p.name;
  const f = fixtures[p.fixture_id];
  const rows = [['진열대', f ? `${f.label} [${f.id}]` : '진열대 미배정'], ['진열 칸', levelTxt(p)],
    ['촬영 구역(CLIP)', p.frame_zone], ['상품명 확인', p.name_source || 'OCR'], ['OCR 원본 인식명', (p.name_variants || []).join(', ')], ['OCR 신뢰도', p.ocr_score],
    ['관측 횟수', `${p.n_observations}회 (영상 프레임)`],
    ['3D 좌표 (m)', p.xyz ? p.xyz.map((v) => v.toFixed(2)).join(', ') + (p.position_approx ? ' (근사)' : '') : '좌표 없음'],
    ['원본', `${p.source.video} / ${p.source.frame}`]];
  $('mInfo').innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join('');
  $('modal').hidden = false;
  if (f) setHighlight([f.id]);
  showMarkers([p]);
  const pos = productPos(p);
  if (pos || p.view) goReal();
  if (p.view) flyView(p.view, 1.3); else if (pos && f) flyFacing(f, pos, 1.6); else if (pos) flyTo(pos, 2);
}
$('modalClose').onclick = () => { $('modal').hidden = true; };
$('modal').onclick = (e) => { if (e.target.id === 'modal') $('modal').hidden = true; };

// category chips (one per labelled shelf, largest first)
$('chips').innerHTML = fxMeshes.map((m) => m.userData.fixture).sort((a, b) => (productCount[b.id] || 0) - (productCount[a.id] || 0))
  .map((f) => `<button data-f="${f.id}">${esc(f.label)}${f.estimated ? '*' : ''}</button>`).join('');
$('chips').querySelectorAll('button').forEach((b) => { b.onclick = () => openFixture(fixtures[b.dataset.f]); });

// picking (tap without drag)
const ray = new THREE.Raycaster(); let down = null;
renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; $('hint').style.display = 'none'; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return;
  const v = new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  ray.setFromCamera(v, camera);
  const mk = ray.intersectObjects(markers.children)[0];
  if (mk) return openProduct(mk.object.userData.product);
  const hit = ray.intersectObjects(fxMeshes, false)[0];
  if (hit) openFixture(hit.object.userData.fixture);
});
const qs = new URLSearchParams(location.search);
setMode(qs.get('mode') === 'real' ? 'real' : 'box'); resetView();
if (qs.get('q')) { $('q').value = qs.get('q'); search(qs.get('q')); }
else if (qs.get('f') && fixtures[qs.get('f')]) openFixture(fixtures[qs.get('f')]);
else search('');

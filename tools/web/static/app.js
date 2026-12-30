'use strict';

const el = (id) => document.getElementById(id);
const inspectedMeshes = new Map();
const state = {
  schema: [], bodySchema: [], bodyDefaults: {},
  devices: [], deviceMap: {}, benchmarks: [],
  parts: [], selected: 0, disks: [],
  build: null, rawResult: null, result: null, mesh: null, meshLoading: false, jobId: null,
  tab: 'geom', resultViewMode: 'cp', headInput: 'exact', cpFullRange: false, showFullModel: false, busy: false, dirty: true, poll: null,
  readOnly: false, sections: null, sectionIndex: 0, densityIndex: 0,
  polarHidden: new Set(),
};
const SECTION_FIELDS = ['leading_edge_xyz', 'chord', 'twist_radians', 'cst'];
const READONLY_LOCK_IDS = [
  'device', 'refreshDevices', 'kutta', 'ncpu', 'alpha', 'size', 'presetSizes',
  'wake', 'nearWakeMode', 'mach', 'iterations', 'anderson_m', 'core_radius', 'diffusion',
  'amr', 'objective', 'rounds', 'wall_growth', 'wake_insert_rows', 'sensitivity',
  'mesh', 'solve', 'build', 'addWing', 'addBody', 'delPart', 'addDisk',
];
function deepClone(value) { return JSON.parse(JSON.stringify(value)); }
function cloneSections(source) {
  const copy = {};
  SECTION_FIELDS.forEach((key) => { copy[key] = deepClone(source[key]); });
  return copy;
}

/* ---------------- API ---------------- */
async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || ('HTTP ' + response.status));
  return data;
}

function logLine(text) {
  const box = el('log');
  box.textContent += text + '\n';
  box.scrollTop = box.scrollHeight;
}
function clearLog() { el('log').textContent = ''; }

/* ---------------- parts ---------------- */
function wingDefaults() {
  return { grass_sections: cloneSections(state.sections) };
}
function selectPart(index) {
  state.selected = index;
  const part = state.parts[index];
  if (part && part.kind === 'wing') {
    state.sections = part.params.grass_sections;
    state.sectionIndex = Math.min(state.sectionIndex, state.sections.chord.length - 1);
  }
}
function addPart(kind) {
  const params = kind === 'wing' ? wingDefaults() : Object.assign({}, state.bodyDefaults);
  const count = state.parts.filter((p) => p.kind === kind).length + 1;
  let origin;
  if (kind === 'wing') {
    origin = [0, 0, 0];
    if (count > 1) {
      const main = state.parts.find((part) => part.kind === 'wing');
      params.grass_sections = cloneSections(main.params.grass_sections);
      const sections = params.grass_sections;
      sections.chord = sections.chord.map((chord) => chord * 0.55);
      sections.leading_edge_xyz = sections.leading_edge_xyz.map((point) => point.map((v) => v * 0.52));
      origin = [(main.origin || [0, 0, 0])[0] + 1.6, 0, (main.origin || [0, 0, 0])[2] + 0.65 * (count - 1)];
    }
  }
  state.parts.push({ kind, name: kind === 'body' ? '机身 ' + count : count === 1 ? '主翼' : '升力面 ' + count, params, origin });
  selectPart(state.parts.length - 1);
  renderParts();
  renderEditor();
  draw();
  markDirty();
}
function renderParts() {
  const list = el('partList');
  list.innerHTML = '';
  state.parts.forEach((part, index) => {
    const li = document.createElement('li');
    if (index === state.selected) li.className = 'sel';
    const label = document.createElement('span');
    label.textContent = part.name;
    const kind = document.createElement('span');
    kind.className = 'kind';
    kind.textContent = part.kind === 'wing' ? '升力面' : '机身';
    li.appendChild(label);
    li.appendChild(kind);
    li.addEventListener('click', () => {
      selectPart(index); renderParts(); renderEditor(); draw();
    });
    list.appendChild(li);
  });
  el('addWing').disabled = state.busy;
  el('delPart').disabled = !state.parts.length;
  if (!state.parts.length) {
    const li = document.createElement('li');
    li.textContent = '（还没有部件）';
    li.style.color = '#5f6b7c';
    list.appendChild(li);
  }
}

function renderEditor() {
  const part = state.parts[state.selected];
  const box = el('editor');
  box.innerHTML = '';
  if (!part) { el('editorTitle').textContent = '部件参数'; return; }
  el('editorTitle').textContent = part.name + ' · ' + (part.kind === 'wing' ? '升力面' : '机身');
  if (part.kind === 'wing') {
    [0, 2].forEach((axis) => box.appendChild(numberField(axis === 0 ? '纵向位置 x (m)' : '高度 z (m)',
      () => part.origin[axis], (value) => {
        part.origin[axis] = value;
        markDirty();
        draw();
      }, 0.01)));
    renderSectionEditor(box);
    return;
  }
  const schema = part.kind === 'wing' ? state.schema : state.bodySchema;
  schema.forEach((item) => {
    const label = document.createElement('label');
    label.textContent = item.label + (item.unit && item.unit !== '-' ? ' (' + item.unit + ')' : '');
    const input = document.createElement('input');
    input.type = 'number';
    input.value = part.params[item.key];
    input.min = item.min; input.max = item.max; input.step = item.step;
    input.addEventListener('input', () => {
      const value = Number(input.value);
      if (!Number.isFinite(value)) return;
      part.params[item.key] = value;
      markDirty();
    });
    label.appendChild(input);
    box.appendChild(label);
  });
}

/* ---------------- section editor ---------------- */
function numberField(labelText, get, set, step, options) {
  const label = document.createElement('label');
  label.textContent = labelText;
  const input = document.createElement('input');
  input.type = 'number';
  input.step = step;
  input.value = formatNumber(get());
  if (options && options.disabled) { input.disabled = true; label.title = options.title || ''; }
  // 输入过程中只在值合法时立刻生效；清空、半截数字或非法值都不动文本，
  // 等 change（回车/失焦）才回退。否则删一个字符就 Number('')===0 被判非法，
  // 光标被踢回末尾，前缘 y 这类带递增校验的框根本改不动。
  const commit = (final) => {
    const raw = String(input.value).trim();
    const next = Number(raw);
    const result = (raw !== '' && Number.isFinite(next)) ? set(next) : { ok: false };
    if (result === undefined || result.ok !== false) return;
    if (!final) return;
    input.value = formatNumber(get());
    if (result.message) logLine('[提示] ' + result.message);
  };
  input.addEventListener('input', () => commit(false));
  input.addEventListener('change', () => commit(true));
  label.appendChild(input);
  return label;
}

function formatNumber(value) {
  if (!Number.isFinite(value)) return '';
  return String(Number(value.toFixed(6)));
}

function cstGroup(title, weightStart, box) {
  const head = document.createElement('div');
  head.className = 'cst-head';
  head.textContent = title;
  box.appendChild(head);
  const grid = document.createElement('div');
  grid.className = 'cst-grid';
  for (let k = 0; k < 8; k += 1) {
    grid.appendChild(numberField('w' + k,
      () => state.sections.cst[state.sectionIndex][weightStart + k],
      (value) => {
        state.sections.cst[state.sectionIndex][weightStart + k] = value;
        markDirty();
        draw();
        return { ok: true };
      }, 0.005));
  }
  box.appendChild(grid);
}

function renderSectionEditor(box) {
  const sections = state.sections;
  const count = sections.chord.length;
  state.sectionIndex = Math.max(0, Math.min(state.sectionIndex, count - 1));
  const index = state.sectionIndex;

  const tabs = document.createElement('div');
  tabs.className = 'sectabs';
  for (let i = 0; i < count; i += 1) {
    const button = document.createElement('button');
    button.className = 'sectab' + (i === index ? ' active' : '');
    const name = document.createElement('b');
    name.textContent = '截面 ' + (i + 1);
    const meta = document.createElement('span');
    meta.textContent = 'y=' + formatNumber(sections.leading_edge_xyz[i][1]) + ' · c=' +
      formatNumber(sections.chord[i]);
    button.appendChild(name);
    button.appendChild(meta);
    button.addEventListener('click', () => {
      state.sectionIndex = i;
      renderEditor();
      draw();
    });
    tabs.appendChild(button);
  }
  box.appendChild(tabs);

  const fields = document.createElement('div');
  fields.className = 'editor-fields';
  box.appendChild(fields);

  const locked = index === 0;
  ['前缘 x (m)', '前缘 y (m)', '前缘 z (m)'].forEach((label, axis) => {
    fields.appendChild(numberField(label,
      () => sections.leading_edge_xyz[index][axis],
      (value) => setLeadingEdge(index, axis, value),
      0.01, locked ? { disabled: true, title: '根部前缘固定在原点' } : null));
  });
  fields.appendChild(numberField('弦长 (m)',
    () => sections.chord[index],
    (value) => {
      if (!(value > 0.01)) return { ok: false, message: '弦长必须大于 0.01 m' };
      sections.chord[index] = value;
      markDirty();
      draw();
      refreshSectionTabs();
      return { ok: true };
    }, 0.01));
  fields.appendChild(numberField('扭转 (°)',
    () => sections.twist_radians[index] * 180 / Math.PI,
    (value) => {
      sections.twist_radians[index] = value * Math.PI / 180;
      markDirty();
      draw();
      return { ok: true };
    }, 0.1));

  cstGroup('上表面 CST 权重', 0, box);
  cstGroup('下表面 CST 权重', 8, box);
  const leadingWeight = document.createElement('div');
  leadingWeight.className = 'cst-grid single';
  leadingWeight.appendChild(numberField('前缘权重',
    () => sections.cst[index][16],
    (value) => {
      sections.cst[index][16] = value;
      markDirty();
      draw();
      return { ok: true };
    }, 0.005));
  box.appendChild(leadingWeight);

  const note = document.createElement('p');
  note.className = 'note';
  note.textContent = locked
    ? '根部前缘固定在原点（改展长请切到截面 2 改前缘 y）；尾缘厚度固定为 0（尖尾缘）。'
    : '前缘 y 必须严格递增；尾缘厚度固定为 0（尖尾缘）。';
  box.appendChild(note);

  const row = document.createElement('div');
  row.className = 'row';
  const add = document.createElement('button');
  add.textContent = '+ 截面';
  add.disabled = count >= 5;
  add.addEventListener('click', () => mutateSectionCount(1));
  const remove = document.createElement('button');
  remove.className = 'danger';
  remove.textContent = '− 截面';
  remove.disabled = count <= 2;
  remove.addEventListener('click', () => mutateSectionCount(-1));
  row.appendChild(add);
  row.appendChild(remove);
  box.appendChild(row);
}

function setLeadingEdge(index, axis, value) {
  const sections = state.sections;
  if (index === 0) return { ok: false, message: '根部前缘固定在原点' };
  if (axis === 1) {
    const lower = sections.leading_edge_xyz[index - 1][1] + 1e-3;
    const upper = index + 1 < sections.chord.length
      ? sections.leading_edge_xyz[index + 1][1] - 1e-3 : Infinity;
    if (!(value > lower && value < upper)) {
      return { ok: false, message: '前缘 y 必须严格递增，可用区间 (' + lower.toFixed(3) + ', ' +
        (Number.isFinite(upper) ? upper.toFixed(3) : '∞') + ')' };
    }
  }
  sections.leading_edge_xyz[index][axis] = value;
  markDirty();
  draw();
  refreshSectionTabs();
  return { ok: true };
}

function refreshSectionTabs() {
  const nodes = document.querySelectorAll('#editor .sectab');
  nodes.forEach((node, i) => {
    const meta = node.querySelector('span');
    if (!meta) return;
    meta.textContent = 'y=' + formatNumber(state.sections.leading_edge_xyz[i][1]) + ' · c=' +
      formatNumber(state.sections.chord[i]);
  });
}

function mutateSectionCount(delta) {
  const sections = state.sections;
  const count = sections.chord.length;
  if (delta > 0) {
    if (count >= 5) return;
    const last = count - 1;
    sections.leading_edge_xyz.push([sections.leading_edge_xyz[last][0],
      sections.leading_edge_xyz[last][1] + 1, sections.leading_edge_xyz[last][2]]);
    sections.chord.push(sections.chord[last]);
    sections.twist_radians.push(sections.twist_radians[last]);
    sections.cst.push(deepClone(sections.cst[last]));
    state.sectionIndex = count;
  } else {
    if (count <= 2) return;
    sections.leading_edge_xyz.splice(state.sectionIndex, 1);
    sections.chord.splice(state.sectionIndex, 1);
    sections.twist_radians.splice(state.sectionIndex, 1);
    sections.cst.splice(state.sectionIndex, 1);
    state.sectionIndex = Math.max(0, state.sectionIndex - 1);
  }
  markDirty();
  renderEditor();
  draw();
}

/* ---------------- section side view ---------------- */
function cstValue(weights, leadingWeight, teThickness, x, sign) {
  let bernstein = 0;
  const y = 1 - x;
  let binomial = 1;
  for (let k = 0; k < 8; k += 1) {
    if (k > 0) binomial = binomial * (7 - (k - 1)) / k;
    bernstein += binomial * Math.pow(x, k) * Math.pow(y, 7 - k) * weights[k];
  }
  const shape = Math.sqrt(Math.max(x, 0)) * y * bernstein;
  const leading = leadingWeight * x * Math.pow(y, 7.5);
  return shape + leading + sign * x * teThickness / 2;
}

/* Section frames follow GRASS-plane/wing_geometry_encoder.py. */
function sectionFrames(sections) {
  const le = sections.leading_edge_xyz;
  const count = sections.chord.length;
  const dihedral = [];
  const cumY = [0];
  const cumZ = [0];
  let y = 0;
  let z = 0;
  for (let i = 1; i < count; i += 1) {
    const span = le[i][1] - le[i - 1][1];
    const angle = Math.atan2(le[i][2] - le[i - 1][2], span);
    dihedral.push(angle);
    y += span * Math.cos(angle);
    z += span * Math.sin(angle);
    cumY.push(y);
    cumZ.push(z);
  }
  const frame = [0];
  for (let i = 1; i < count - 1; i += 1) frame.push((dihedral[i - 1] + dihedral[i]) / 2);
  if (count > 1) frame.push(dihedral[dihedral.length - 1]);
  return { frame, cumY, cumZ, rootTwist: sections.twist_radians[0] };
}

function projectSection(sections, frames, index, xLocal, zLocal) {
  const relative = sections.twist_radians[index] - frames.rootTwist;
  const cosR = Math.cos(relative);
  const sinR = Math.sin(relative);
  const localX = cosR * xLocal + sinR * zLocal;
  const localZ = -sinR * xLocal + cosR * zLocal;
  const x1 = sections.leading_edge_xyz[index][0] + localX;
  const z1 = frames.cumZ[index] + Math.cos(frames.frame[index]) * localZ;
  const cosT = Math.cos(frames.rootTwist);
  const sinT = Math.sin(frames.rootTwist);
  return [cosT * x1 + sinT * z1, -sinT * x1 + cosT * z1];
}

function sectionOutline(sections, frames, index, count) {
  const code = sections.cst[index];
  const chord = sections.chord[index];
  const upper = [];
  const lower = [];
  for (let i = 0; i <= count; i += 1) {
    const x = 0.5 * (1 - Math.cos(Math.PI * i / count));
    const yu = cstValue(code.slice(0, 8), code[16], code[17], x, 1);
    const yl = cstValue(code.slice(8, 16), code[16], code[17], x, -1);
    upper.push(projectSection(sections, frames, index, chord * x, chord * yu));
    lower.push(projectSection(sections, frames, index, chord * x, chord * yl));
  }
  return { upper, lower, leading: projectSection(sections, frames, index, 0, 0) };
}

function projectSection3D(sections, frames, index, xLocal, zLocal) {
  const relative = sections.twist_radians[index] - frames.rootTwist;
  const localX = Math.cos(relative) * xLocal + Math.sin(relative) * zLocal;
  const localZ = -Math.sin(relative) * xLocal + Math.cos(relative) * zLocal;
  const x = sections.leading_edge_xyz[index][0] + localX;
  const y = frames.cumY[index] - Math.sin(frames.frame[index]) * localZ;
  const z = frames.cumZ[index] + Math.cos(frames.frame[index]) * localZ;
  const cosRoot = Math.cos(frames.rootTwist);
  const sinRoot = Math.sin(frames.rootTwist);
  return [cosRoot * x + sinRoot * z, y,
    -sinRoot * x + cosRoot * z];
}

function sectionOutline3D(sections, frames, index, count) {
  const code = sections.cst[index];
  const chord = sections.chord[index];
  const upper = [];
  const lower = [];
  for (let i = 0; i <= count; i += 1) {
    const x = 0.5 * (1 - Math.cos(Math.PI * i / count));
    const yu = cstValue(code.slice(0, 8), code[16], code[17], x, 1);
    const yl = cstValue(code.slice(8, 16), code[16], code[17], x, -1);
    upper.push(projectSection3D(sections, frames, index, chord * x, chord * yu));
    lower.push(projectSection3D(sections, frames, index, chord * x, chord * yl));
  }
  return { upper, lower };
}

function markDirty() { state.dirty = true; updateHint(); }

function parseSizeSpecs() {
  const raw = String(el('size').value || '').trim();
  const parts = raw.split(/[,，]/).map((s) => s.trim()).filter(Boolean);
  const specs = [];
  const keys = new Set();
  let bad = !parts.length || parts.length > 8;
  for (const part of parts) {
    const low = part.toLowerCase();
    if (['screen', 'design', 'check'].includes(low)) {
      if (keys.has('p:' + low)) bad = true;
      keys.add('p:' + low);
      specs.push(low);
    } else if (/^\d+x\d+$/.test(low)) {
      const [nc, ns] = low.split('x').map(Number);
      if (!(nc >= 2 && nc <= 32 && ns >= 4 && ns <= 96) || keys.has('g:' + low)) bad = true;
      keys.add('g:' + low);
      specs.push(low);
    } else {
      const v = Number(part);
      if (!Number.isFinite(v) || v < 0.05 || v > 10 || keys.has('s:' + v)) bad = true;
      keys.add('s:' + v);
      specs.push(v);
    }
  }
  el('size').setCustomValidity(bad ? '请输入 1–8 个不重复网格尺寸（0.05–10 m、screen/design/check 或 4x12）' : '');
  return { raw, specs, multi: specs.length > 1, valid: !bad };
}

function sizeMatchesMesh() {
  if (!state.mesh) return false;
  const parsed = parseSizeSpecs();
  if (!parsed.valid) return false;
  if (parsed.multi) {
    return JSON.stringify(state.mesh.sizes || []) === JSON.stringify(parsed.specs);
  }
  if (state.mesh.sizes && state.mesh.sizes.length === 1) {
    return String(state.mesh.sizes[0]) === String(parsed.specs[0]);
  }
  return String(state.mesh.size) === String(parsed.specs[0]);
}

function datasetGeomCases() {
  const cases = state.result?.dataset_case?.geom_cases;
  return Array.isArray(cases) ? cases : [];
}

function formatDatasetCaseOption(c, showMach, showRe) {
  let label = Number(c.alpha_deg).toFixed(2) + '°';
  const extras = [];
  if (showMach) extras.push('M=' + Number(c.mach).toFixed(2));
  if (showRe) extras.push('Re=' + Number(c.reynolds).toExponential(1));
  if (extras.length) label += ' (' + extras.join(', ') + ')';
  return label;
}

function updateHint() {
  const hasDsCases = datasetGeomCases().length > 0;
  el('anglePicker').hidden = (!state.batch && !hasDsCases) || state.tab !== 'result';
  el('densityPicker').hidden = !(state.rawResult?.density_rows?.length > 1) || state.tab !== 'result';
  const is2d = state.tab === 'result' && ['polar', 'convergence', 'compare', 'lift', 'drag'].includes(state.resultViewMode);
  const fullToggle = el('fullModelToggle');
  if (fullToggle) fullToggle.hidden = is2d;
  if (state.tab === 'result' && ['polar', 'convergence', 'compare'].includes(state.resultViewMode)) {
    el('viewHint').textContent = state.resultViewMode === 'convergence' ? '壁面面元数 N' : 'α / ° · CL-CD 对照';
    return;
  }
  const hint = el('viewHint');
  if (state.busy) hint.textContent = '计算中…';
  else if (state.tab === 'geom') hint.textContent = '左键旋转 · 右键平移 · 滚轮缩放';
  else if (state.tab === 'mesh') {
    if (!state.mesh) hint.textContent = '尚无计算网格';
    else if (state.build?.design && !sizeMatchesMesh())
      hint.textContent = '网格尺寸已变化，请重新生成网格';
    else if (state.build?.design && state.mesh.multi_meshes) {
      const tiers = state.mesh.multi_meshes.map((m) => (m.tag || m.spec) + ' (' + m.panels + '面)').join(' → ');
      hint.textContent = state.mesh.multi_meshes.length + ' 档网格 [' + tiers + '] · 当前预览最细 ' + state.mesh.faces.length + ' 面';
    } else if (state.build?.design) {
      const sz = state.mesh.size_label ? ' [' + state.mesh.size_label + ']' : '';
      const wp = state.mesh.wake_panels != null ? ' · 尾迹 ' + state.mesh.wake_panels + ' 面' : ' · 候选尾迹 ' + state.mesh.wake_groups + ' 组';
      hint.textContent = '壁面 ' + state.mesh.faces.length + ' 面' + sz + wp;
    }
    else if (state.dirty || !sizeMatchesMesh() ||
             state.mesh.alpha !== angles()[0]) hint.textContent = '网格参数已变化，请重新生成';
    else hint.textContent = '壁面 ' + state.mesh.faces.length + ' 面板 · 尾迹 ' + state.mesh.wake_panels + ' 面板';
  } else if (state.tab === 'result') {
    const quadHint = window.DPanelQuad?.viewHintText(state.result, state.resultViewMode, state.headInput, isMeshPreview());
    hint.textContent = state.result && state.result.field
      ? (state.resultViewMode.startsWith('dC')
          ? '沿外法向 · 对称位移' + (state.result.mode === 'free' ? ' · 冻结尾迹' : '')
          : (quadHint || '压力积分 · 半展向'))
      : '切换「收敛/对照」视图或点击求解生成 3D Cp';
  }
}

/* ---------------- viewer ---------------- */
const view = el('view');
const ctx = view.getContext('2d');
const cam = { yaw: -0.9, pitch: 0.35, zoom: 1, panX: 0, panY: 0 };
/* Fixed world->screen fit, computed once per scene. The old code refitted the
   projected bounds on every frame, so rotating also rescaled the model. */
const viewFit = { center: [0, 0, 0], radius: 1, key: '' };

function fitScene(scene) {
  const vertices = scene.vertices;
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  const used = scene.fitFacesOnly ? new Array(vertices.length).fill(false) : null;
  if (used) {
    for (let i = 0; i < scene.faces.length; i += 1) {
      for (let k = 0; k < scene.faces[i].length; k += 1) used[scene.faces[i][k]] = true;
    }
  }
  for (let i = 0; i < vertices.length; i += 1) {
    if (used && !used[i]) continue;
    for (let k = 0; k < 3; k += 1) {
      if (vertices[i][k] < lo[k]) lo[k] = vertices[i][k];
      if (vertices[i][k] > hi[k]) hi[k] = vertices[i][k];
      if (scene.mirror && k === 1) {
        if (-vertices[i][k] < lo[k]) lo[k] = -vertices[i][k];
        if (-vertices[i][k] > hi[k]) hi[k] = -vertices[i][k];
      }
    }
  }
  const center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
  let radius = 1e-6;
  for (let i = 0; i < vertices.length; i += 1) {
    if (used && !used[i]) continue;
    const d = Math.hypot(vertices[i][0] - center[0], vertices[i][1] - center[1],
                         vertices[i][2] - center[2]);
    if (d > radius) radius = d;
    if (scene.mirror) {
      const mirroredDistance = Math.hypot(vertices[i][0] - center[0], -vertices[i][1] - center[1],
                                          vertices[i][2] - center[2]);
      if (mirroredDistance > radius) radius = mirroredDistance;
    }
  }
  viewFit.center = center;
  viewFit.radius = radius;
}

function drawAxes(width, height) {
  const origin = [68, height - 68];
  const length = 36;
  const axes = [['X', [1, 0, 0], '#e06c75'], ['Y', [0, 1, 0], '#98c379'], ['Z', [0, 0, 1], '#61afef']];
  ctx.save();
  ctx.lineWidth = 1.6;
  ctx.font = '13px sans-serif';
  axes.forEach((item) => {
    const p = viewMatrix(item[1]);
    const ex = origin[0] + p.sx * length;
    const ey = origin[1] + p.sy * length;
    ctx.strokeStyle = item[2];
    ctx.beginPath();
    ctx.moveTo(origin[0], origin[1]);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.fillStyle = item[2];
    ctx.fillText(item[0], origin[0] + p.sx * (length + 9) - 3, origin[1] + p.sy * (length + 9) + 4);
  });
  ctx.fillStyle = '#3d4756';
  ctx.beginPath();
  ctx.arc(origin[0], origin[1], 2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function syncCanvasSize() {
  const ratio = window.devicePixelRatio || 1;
  const box = view.getBoundingClientRect();
  const w = Math.max(1, Math.round(box.width * ratio));
  const h = Math.max(1, Math.round(box.height * ratio));
  if (view.width !== w || view.height !== h) {
    view.width = w;
    view.height = h;
    return true;
  }
  return false;
}
function resize() {
  syncCanvasSize();
  draw();
}
window.addEventListener('resize', () => {
  resize();
});
if (typeof window !== 'undefined' && window.ResizeObserver && view.parentElement) {
  new window.ResizeObserver(() => {
    if (syncCanvasSize()) draw();
  }).observe(view.parentElement);
}

let dragging = null;
function is2dChartView() {
  return state.tab === 'result' && ['convergence', 'compare', 'polar', 'lift', 'drag'].includes(state.resultViewMode);
}
view.addEventListener('contextmenu', (event) => {
  if (!is2dChartView()) event.preventDefault();
});
view.addEventListener('mousedown', (event) => {
  if (is2dChartView()) return;
  if (event.button === 2 || event.button === 1) {
    event.preventDefault();
    dragging = { mode: 'pan', x: event.clientX, y: event.clientY };
  } else if (event.button === 0) {
    dragging = { mode: 'rotate', x: event.clientX, y: event.clientY };
  }
});
window.addEventListener('mouseup', () => { dragging = null; });
window.addEventListener('mousemove', (event) => {
  if (!dragging) return;
  const dx = event.clientX - dragging.x;
  const dy = event.clientY - dragging.y;
  dragging.x = event.clientX;
  dragging.y = event.clientY;
  if (dragging.mode === 'pan') {
    cam.panX += dx;
    cam.panY += dy;
  } else {
    cam.yaw += dx * 0.01;
    cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch - dy * 0.01));
  }
  draw();
});
view.addEventListener('dblclick', () => {
  if (is2dChartView()) return;
  cam.panX = 0;
  cam.panY = 0;
  cam.zoom = 1;
  draw();
});
view.addEventListener('wheel', (event) => {
  event.preventDefault();
  cam.zoom = Math.max(0.25, Math.min(8, cam.zoom * (event.deltaY > 0 ? 0.92 : 1.08)));
  draw();
}, { passive: false });

function viewMatrix(point, camera) {
  camera = camera || cam;
  const cy = Math.cos(camera.yaw), sy = Math.sin(camera.yaw);
  const x = point[0] * cy - point[1] * sy;
  const y = point[0] * sy + point[1] * cy;
  const z = point[2];
  const cp = Math.cos(camera.pitch), sp = Math.sin(camera.pitch);
  return { sx: x, sy: -(z * cp - y * sp), depth: y * cp + z * sp };
}

function shade(normal) {
  const light = [0.35, -0.75, 0.55];
  const dot = Math.abs(normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2]);
  return 0.42 + 0.58 * dot;
}

function normalOf(a, b, c) {
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const len = Math.hypot(n[0], n[1], n[2]) || 1;
  return [n[0] / len, n[1] / len, n[2] / len];
}

/* colour ramp: blue (suction, low Cp) -> red (high Cp) */
function cpColor(value, lo, hi, alpha) {
  const t = hi > lo ? Math.max(0, Math.min(1, (value - lo) / (hi - lo))) : 0.5;
  const stops = [[0.0, 43, 63, 191], [0.25, 35, 165, 216], [0.5, 57, 196, 107],
                 [0.75, 232, 210, 58], [1.0, 224, 69, 47]];
  let i = 0;
  while (i < stops.length - 2 && t > stops[i + 1][0]) i += 1;
  const a = stops[i], b = stops[i + 1];
  const f = (t - a[0]) / (b[0] - a[0] || 1);
  const c = [0, 1, 2].map((k) => Math.round(a[k + 1] + (b[k + 1] - a[k + 1]) * f));
  return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + (alpha === undefined ? 1 : alpha) + ')';
}
let cpBoundsCache = null;
function sortedQuantile(sorted, q) {
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return base + 1 < sorted.length ? sorted[base] + rest * (sorted[base + 1] - sorted[base]) : sorted[base];
}
function computeCpBounds(cp, count, sensitivity, fullRange) {
  if (cpBoundsCache && cpBoundsCache.cp === cp && cpBoundsCache.count === count &&
      cpBoundsCache.sensitivity === sensitivity && cpBoundsCache.fullRange === fullRange) {
    return cpBoundsCache.bounds;
  }
  let rawLo = Infinity, rawHi = -Infinity;
  const values = [];
  for (let i = 0; i < count; i += 1) {
    const value = cp[i];
    if (!Number.isFinite(value)) continue;
    rawLo = Math.min(rawLo, value);
    rawHi = Math.max(rawHi, value);
    if (!sensitivity && !fullRange) values.push(value);
  }
  let bounds;
  if (rawLo > rawHi) {
    bounds = { lo: 0, hi: 1, rawLo: 0, rawHi: 1, clipped: false };
  } else if (sensitivity) {
    const hi = Math.max(-rawLo, rawHi, 1e-14);
    bounds = { lo: -hi, hi, rawLo, rawHi, clipped: false };
  } else {
    let lo = rawLo, hi = rawHi;
    if (!fullRange && values.length >= 20) {
      values.sort((a, b) => a - b);
      const qLo = sortedQuantile(values, 0.02);
      const qHi = sortedQuantile(values, 0.995);
      if (qHi > qLo) { lo = qLo; hi = qHi; }
    }
    if (hi <= lo) { lo -= 1e-6; hi += 1e-6; }
    const clipped = lo > rawLo + 1e-9 || hi < rawHi - 1e-9;
    bounds = { lo, hi, rawLo, rawHi, clipped };
  }
  cpBoundsCache = { cp, count, sensitivity, fullRange, bounds };
  return bounds;
}

function toHalfModelScene(scene) {
  if (!scene || !Array.isArray(scene.vertices) || !Array.isArray(scene.faces)) return scene;
  const verts = scene.vertices;
  const faces = scene.faces;
  let hasNeg = false;
  let hasPos = false;
  for (let i = 0; i < faces.length; i += 1) {
    const f = faces[i];
    const yc = ((verts[f[0]]?.[1] || 0) + (verts[f[1]]?.[1] || 0) + (verts[f[2]]?.[1] || 0)) / 3;
    if (yc < -1e-5) hasNeg = true;
    if (yc > 1e-5) hasPos = true;
    if (hasNeg && hasPos) break;
  }
  if (!hasNeg || !hasPos) {
    return { ...scene, mirror: !!state.showFullModel, half_model: !state.showFullModel };
  }
  if (state.showFullModel) {
    return { ...scene, mirror: false, half_model: false };
  }
  const keepIdx = [];
  const halfFaces = [];
  for (let i = 0; i < faces.length; i += 1) {
    const f = faces[i];
    const yc = ((verts[f[0]]?.[1] || 0) + (verts[f[1]]?.[1] || 0) + (verts[f[2]]?.[1] || 0)) / 3;
    if (yc >= -1e-6) {
      keepIdx.push(i);
      halfFaces.push(f);
    }
  }
  const pick = (arr) => (Array.isArray(arr) && arr.length === faces.length ? keepIdx.map((k) => arr[k]) : arr);
  let halfWake = scene.wake;
  let halfRefinedWake = scene.refinedWake;
  let halfSoftWake = scene.softWake;
  if (Array.isArray(scene.wake) && scene.wake.length) {
    const wFaces = [];
    const wIdx = [];
    for (let i = 0; i < scene.wake.length; i += 1) {
      const wf = scene.wake[i];
      let ySum = 0;
      for (let j = 0; j < wf.length; j += 1) ySum += (verts[wf[j]]?.[1] || 0);
      if (ySum / Math.max(wf.length, 1) >= -1e-6) {
        wFaces.push(wf);
        wIdx.push(i);
      }
    }
    halfWake = wFaces;
    if (Array.isArray(scene.refinedWake) && scene.refinedWake.length === scene.wake.length) {
      halfRefinedWake = wIdx.map((k) => scene.refinedWake[k]);
    }
    if (Array.isArray(scene.softWake) && scene.softWake.length === scene.wake.length) {
      halfSoftWake = wIdx.map((k) => scene.softWake[k]);
    }
  }
  return {
    ...scene,
    faces: halfFaces,
    cp: pick(scene.cp),
    refined: pick(scene.refined),
    panelArr: pick(scene.panelArr),
    trueArr: pick(scene.trueArr),
    headArr: pick(scene.headArr),
    errArr: pick(scene.errArr),
    wake: halfWake,
    refinedWake: halfRefinedWake,
    softWake: halfSoftWake,
    wakeStrands: Array.isArray(scene.wakeStrands)
      ? scene.wakeStrands
          .map((st) => ({
            ...st,
            points: Array.isArray(st.points) ? st.points.filter((pt) => (pt?.[1] ?? 0) >= -1e-5) : [],
          }))
          .filter((st) => st.points.length >= 2)
      : scene.wakeStrands,
    trailingEdges: Array.isArray(scene.trailingEdges)
      ? scene.trailingEdges
          .map((te) => ({
            ...te,
            points: Array.isArray(te.points) ? te.points.filter((pt) => (pt?.[1] ?? 0) >= -1e-5) : [],
          }))
          .filter((te) => te.points.length >= 2)
      : scene.trailingEdges,
    mirror: false,
    half_model: true,
  };
}

function sceneGeometry() {
  if (!state.build?.mesh && state.build?.design && state.mesh) return { ...sceneMesh(), mode: 'plain' };
  if (!state.build || !state.build.mesh) return null;
  return toHalfModelScene({ vertices: state.build.mesh.vertices, faces: state.build.mesh.faces, mode: 'plain', mirror: false });
}
function sceneMesh() {
  if (!state.mesh) return null;
  return toHalfModelScene({ vertices: state.mesh.coordinates, faces: state.mesh.faces,
           wake: state.mesh.wake_faces || [],
           wakeStrands: state.mesh.wake_strands || [],
           softWake: state.mesh.soft_wake || [],
           trailingEdges: state.mesh.trailing_edges || [],
           mode: 'mesh', mirror: false, fitFacesOnly: true });
}
function angles() {
  const a = el('alpha').value.split(/[,，]/).map(s => s.trim() ? Number(s) : NaN);
  const bad = a.length > 101 || new Set(a).size !== a.length || a.some(v=>!Number.isFinite(v) || Math.abs(v)>90);
  el('alpha').setCustomValidity(bad ? '请输入 1–101 个不重复的迎角（±90°）' : '');
  return a.sort((x,y)=>x-y);
}
function solveControls() {
  const batch = angles().length > 1, wake = el('wake').value;
  const multiMesh = parseSizeSpecs().multi;
  const amr = el('amr').value;
  el('amrOptions').hidden = !amr;
  el('objective').parentElement.hidden = amr !== 'adjoint';
  el('wake_insert_rows').parentElement.hidden = wake === 'fixed';
  el('wall_growth').min = wake === 'fixed' ? 1 : 0;
  el('sensitivity').disabled = batch || multiMesh || !!amr;
  el('kutta').disabled = !!amr;
  if (amr) el('kutta').value = 'pressure';
  if (el('nearWakeModeSetting')) el('nearWakeModeSetting').hidden = wake !== 'free_filament' || !!amr;
  for (const id of ['iterations','anderson_m','core_radius','diffusion']) {
    el(id).parentElement.hidden = wake === 'fixed'
      || (id === 'anderson_m' && wake === 'free' && !state.build?.design);
  }
  const machBox = el('machSetting');
  if (machBox) machBox.hidden = wake !== 'fixed' || !!amr;
  const meshTag = multiMesh ? ' · 网格收敛批算(' + parseSizeSpecs().specs.length + '档)' : '';
  el('route').textContent = (state.readOnly ? '只读对照模式 · 可切换挡位/迎角/云图/收敛曲线；点「基于此几何新建计算」解锁重算' : (wake === 'fixed'
    ? (batch ? (amr ? '固定尾迹 · 逐角独立加密' : '固定尾迹 · 分解复用与热启动 · 诱导阻力看 Trefftz CDi')
      : '固定尾迹 · 诱导阻力看 Trefftz CDi，压力阻力需达到 design/check 档')
    : (wake === 'free_filament' ? '有限核涡带 · 弧长推进' : '正则化面片 · ' + (state.build?.design ? '弧长推进' : '节点推进'))
      + ' · 远尾迹开放延拓 24c' + (batch ? ' · 逐角独立迭代' : '')) + meshTag);
  if (typeof applyReadOnly === 'function') applyReadOnly();
}
el('amr').onchange = el('wake').onchange = el('alpha').oninput = el('size').oninput = solveControls;
solveControls();

function defaultDiskSpec(idx) {
  const ref = state.build?.reference || {};
  const c = Number(ref.chord) || 1.0;
  const diam = +(0.70 * c).toFixed(4);
  const vinf = 30.0;
  const rpm = Math.round((60.0 * vinf) / (0.85 * diam));
  return {
    name: 'prop_' + idx,
    center: [+( -0.30 * c).toFixed(4), +(0.85 * c).toFixed(4), 0.0],
    axis: [1.0, 0.0, 0.0],
    diameter: diam,
    hub_diameter: +(0.14 * c).toFixed(4),
    swirl: true,
    input_mode: 'rpm',
    rpm,
    vinf,
    J: +(60.0 * vinf / (rpm * diam)).toFixed(4),
    CT: 0.20,
    CP: 0.22,
    Tc: 0.70,
    spin: -1,
    mirror_spin: 'counter',
    loading: 'conway_elliptic',
    coupling: 'two_way',
    dCT_dJ: -0.22,
  };
}

function diskEffectiveJ(disk) {
  if (disk.input_mode === 'rpm' && Number(disk.rpm) > 0 && Number(disk.vinf) > 0 && Number(disk.diameter) > 0) {
    return (60.0 * Number(disk.vinf)) / (Math.abs(Number(disk.rpm)) * Number(disk.diameter));
  }
  return Number(disk.J) > 0 ? Number(disk.J) : 0.85;
}

function hydrateDiskForUi(raw, idx) {
  const d = deepClone(raw || {});
  d.name = d.name || ('prop_' + idx);
  d.center = Array.isArray(d.center) ? d.center.map(Number) : [-0.3, 0.85, 0.0];
  d.axis = Array.isArray(d.axis) ? d.axis.map(Number) : [1.0, 0.0, 0.0];
  d.diameter = Number(d.diameter) || 0.7;
  d.hub_diameter = Number(d.hub_diameter || 0);
  d.swirl = d.swirl !== false;
  d.spin = Number(d.spin ?? -1);
  d.mirror_spin = d.mirror_spin || 'counter';
  d.loading = d.loading || 'conway_elliptic';
  d.coupling = d.coupling || 'two_way';
  if (!d.input_mode) {
    if (d.CT == null && d.Tc != null) d.input_mode = 'Tc';
    else if (d.rpm != null && d.vinf != null) d.input_mode = 'rpm';
    else d.input_mode = 'J';
  }
  const jVal = diskEffectiveJ(d);
  if (!(Number(d.J) > 0)) d.J = +jVal.toFixed(4);
  if (!(Number(d.vinf) > 0)) d.vinf = 30.0;
  if (!(Number(d.rpm) > 0)) d.rpm = Math.round((60.0 * d.vinf) / (jVal * d.diameter));
  if (d.CT == null) d.CT = +(Number(d.Tc ?? 0.7) * Math.PI * jVal * jVal / 8.0).toFixed(4);
  if (d.CP == null) d.CP = 0.22;
  if (d.Tc == null) d.Tc = +((8.0 / Math.PI) * Number(d.CT) / (jVal * jVal)).toFixed(4);
  if (d.dCT_dJ == null) d.dCT_dJ = -0.22;
  return d;
}

function serializeDiskForApi(disk) {
  const swirl = disk.swirl !== false;
  const mode = disk.input_mode || (swirl ? 'rpm' : 'Tc');
  const out = {
    name: disk.name || 'prop_0',
    center: disk.center.map(Number),
    axis: (disk.axis || [1, 0, 0]).map(Number),
    diameter: Number(disk.diameter),
    hub_diameter: Number(disk.hub_diameter || 0),
    swirl,
    spin: Number(disk.spin ?? -1),
    mirror_spin: disk.mirror_spin || 'counter',
    loading: disk.loading || 'conway_elliptic',
    coupling: disk.coupling || 'two_way',
  };
  if (mode === 'Tc') {
    out.Tc = Number(disk.Tc ?? 0.7);
    out.Qc = 0.0;
  } else {
    out.CT = Number(disk.CT ?? 0.2);
    if (swirl) out.CP = Number(disk.CP ?? 0.22);
    if (mode === 'rpm') {
      out.rpm = Number(disk.rpm || 3000);
      out.vinf = Number(disk.vinf || 30);
    } else {
      out.J = Number(disk.J || 0.85);
    }
    if (out.coupling === 'two_way') {
      if (Array.isArray(disk.ct_curve) && disk.ct_curve.length >= 2) out.ct_curve = deepClone(disk.ct_curve);
      else if (disk.dCT_dJ != null && Number.isFinite(Number(disk.dCT_dJ))) out.dCT_dJ = Number(disk.dCT_dJ);
      if (swirl && Array.isArray(disk.cp_curve) && disk.cp_curve.length >= 2) out.cp_curve = deepClone(disk.cp_curve);
      else if (swirl && disk.dCP_dJ != null && Number.isFinite(Number(disk.dCP_dJ))) out.dCP_dJ = Number(disk.dCP_dJ);
    }
  }
  return out;
}

function renderDisks() {
  const box = el('diskList');
  if (!box) return;
  box.replaceChildren();
  if (!state.disks.length) {
    const empty = document.createElement('div');
    empty.className = 'muted device-hint';
    empty.textContent = '当前无作动盘（纯机体求解）';
    box.append(empty);
    return;
  }
  state.disks.forEach((disk, idx) => {
    const swirl = disk.swirl !== false;
    const mode = disk.input_mode || (swirl ? 'rpm' : 'Tc');
    const card = document.createElement('div');
    card.className = 'disk-card';
    const head = document.createElement('div');
    head.className = 'disk-card-head';
    const nameInput = document.createElement('input');
    nameInput.type = 'text';
    nameInput.value = disk.name || ('prop_' + idx);
    nameInput.disabled = state.readOnly;
    nameInput.oninput = () => { disk.name = nameInput.value; };
    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'mini danger';
    delBtn.textContent = '删除';
    delBtn.disabled = state.readOnly;
    delBtn.onclick = () => { state.disks.splice(idx, 1); renderDisks(); draw(); };
    head.append(nameInput, delBtn);
    card.append(head);

    const grid = document.createElement('div');
    grid.className = 'disk-grid';
    const numField = (label, getVal, setVal, step) => {
      const lbl = document.createElement('label');
      lbl.textContent = label;
      const inp = document.createElement('input');
      inp.type = 'number';
      inp.step = step || '0.01';
      inp.value = getVal();
      inp.disabled = state.readOnly;
      inp.onchange = () => {
        const v = Number(inp.value);
        if (Number.isFinite(v)) { setVal(v); renderDisks(); draw(); }
      };
      lbl.append(inp);
      grid.append(lbl);
    };
    const selField = (label, options, getVal, setVal) => {
      const lbl = document.createElement('label');
      lbl.textContent = label;
      const sel = document.createElement('select');
      options.forEach(([v, text]) => sel.add(new Option(text, String(v))));
      sel.value = String(getVal());
      sel.disabled = state.readOnly;
      sel.onchange = () => { setVal(sel.value); renderDisks(); draw(); };
      lbl.append(sel);
      grid.append(lbl);
    };
    selField('推进类型', [['prop', '螺旋桨（有旋流）'], ['jet', '涵道/喷气（无旋流）']],
      () => (swirl ? 'prop' : 'jet'),
      (v) => {
        const nextSwirl = (v === 'prop');
        const jVal = diskEffectiveJ(disk);
        if (!nextSwirl && disk.swirl !== false) {
          disk.Tc = +((8.0 / Math.PI) * Number(disk.CT ?? 0.2) / (jVal * jVal)).toFixed(4);
          disk.input_mode = 'Tc';
        } else if (nextSwirl && disk.swirl === false) {
          disk.input_mode = 'rpm';
          disk.CT = +(Number(disk.Tc ?? 0.7) * Math.PI * jVal * jVal / 8.0).toFixed(4);
        }
        disk.swirl = nextSwirl;
      });
    selField('载荷输入', swirl
      ? [['rpm', '转速 RPM + V∞'], ['J', '前进比 J']]
      : [['Tc', '直推加载 Tc'], ['rpm', '转速 RPM + V∞'], ['J', '前进比 J']],
      () => mode,
      (v) => {
        const jVal = diskEffectiveJ(disk);
        if (v === 'J') disk.J = +jVal.toFixed(4);
        else if (v === 'rpm') {
          disk.vinf = Number(disk.vinf) > 0 ? Number(disk.vinf) : 30.0;
          disk.rpm = Math.round((60.0 * disk.vinf) / (jVal * Number(disk.diameter || 0.7)));
        } else if (v === 'Tc') {
          disk.Tc = +((8.0 / Math.PI) * Number(disk.CT ?? 0.2) / (jVal * jVal)).toFixed(4);
        }
        disk.input_mode = v;
      });
    numField('X 中心', () => disk.center[0], (v) => { disk.center[0] = v; }, '0.05');
    numField('Y 展向', () => disk.center[1], (v) => { disk.center[1] = v; }, '0.05');
    numField('Z 垂向', () => disk.center[2], (v) => { disk.center[2] = v; }, '0.05');
    numField('直径 D', () => disk.diameter, (v) => { if (v > 0) disk.diameter = v; }, '0.05');
    numField('毂径 Dh', () => disk.hub_diameter ?? 0, (v) => { if (v >= 0) disk.hub_diameter = v; }, '0.02');
    if (mode === 'Tc') {
      numField('推力加载 Tc', () => disk.Tc ?? 0.7, (v) => { disk.Tc = v; }, '0.05');
    } else if (mode === 'rpm') {
      numField('转速 RPM', () => disk.rpm ?? 3000, (v) => { if (v > 0) disk.rpm = v; }, '100');
      numField('来流 V∞ (m/s)', () => disk.vinf ?? 30, (v) => { if (v > 0) disk.vinf = v; }, '1');
      numField('推力 CT', () => disk.CT ?? 0.2, (v) => { disk.CT = v; }, '0.02');
      if (swirl) numField('功率 CP', () => disk.CP ?? 0.22, (v) => { disk.CP = v; }, '0.02');
    } else {
      numField('前进比 J', () => disk.J ?? 0.85, (v) => { if (v > 0) disk.J = v; }, '0.05');
      numField('推力 CT', () => disk.CT ?? 0.2, (v) => { disk.CT = v; }, '0.02');
      if (swirl) numField('功率 CP', () => disk.CP ?? 0.22, (v) => { disk.CP = v; }, '0.02');
    }
    if (swirl) {
      selField('转向 spin', [[-1, '-1 内上'], [1, '+1 外上']], () => disk.spin ?? -1, (v) => { disk.spin = Number(v); });
    }
    selField('耦合模式', [['two_way', '双向 (Wing↔Prop)'], ['one_way', '单向 (VSPAERO)']],
      () => disk.coupling || 'two_way', (v) => { disk.coupling = v; });
    selField('对称镜像', [['counter', '异向对转 (默认)'], ['co', '同向对称'], ['none', '仅单侧']],
      () => disk.mirror_spin || 'counter', (v) => { disk.mirror_spin = v; });
    selField('径向载荷', [['conway_elliptic', 'Conway 椭圆'], ['uniform', '均匀']],
      () => disk.loading || 'conway_elliptic', (v) => { disk.loading = v; });
    if ((disk.coupling || 'two_way') === 'two_way' && mode !== 'Tc') {
      numField('dCT/dJ', () => disk.dCT_dJ ?? -0.22, (v) => { disk.dCT_dJ = v; }, '0.02');
    }
    card.append(grid);
    const hint = document.createElement('div');
    hint.className = 'muted device-hint';
    if (mode === 'Tc') {
      hint.textContent = '无旋流涵道/喷气 · Tc = ' + Number(disk.Tc ?? 0.7).toFixed(3);
    } else {
      const jEff = diskEffectiveJ(disk);
      const tcEq = (8.0 / Math.PI) * Number(disk.CT ?? 0.2) / (jEff * jEff);
      hint.textContent = (swirl ? '螺旋桨' : '无旋流涵道') + ' · 等效 J=' + jEff.toFixed(3) + ' · Tc=' + tcEq.toFixed(3);
    }
    card.append(hint);
    box.append(card);
  });
}

if (el('addDisk')) {
  el('addDisk').onclick = () => {
    if (state.readOnly) return;
    state.disks.push(defaultDiskSpec(state.disks.length));
    renderDisks();
    draw();
  };
}
renderDisks();

function expandVisualDisks(disks, mirror) {
  const out = [];
  for (const d of (disks || [])) {
    if (!d || !Array.isArray(d.center) || !(Number(d.diameter) > 0)) continue;
    if (d.is_mirror === true || Number(d.center[1]) < -1e-5) continue;
    out.push(d);
    if (mirror && Number(d.center[1]) > 1e-4) {
      const ax = Array.isArray(d.axis) ? d.axis : [1, 0, 0];
      const sp = Number(d.spin ?? -1);
      out.push({
        ...d,
        center: [Number(d.center[0]), -Number(d.center[1]), Number(d.center[2])],
        axis: [Number(ax[0]), -Number(ax[1]), Number(ax[2])],
        spin: d.mirror_spin === 'co' ? sp : -sp,
        is_mirror: true,
      });
    }
  }
  return out;
}

function drawActuatorDisksOverlay(target, project, toScreen, mirror) {
  const fieldDisks = state.tab === 'result' ? expandVisualDisks(state.result?.field?.disks, mirror) : [];
  const disks = fieldDisks.length ? fieldDisks : expandVisualDisks(state.disks, mirror);
  if (!disks.length) return;

  const norm3 = (v) => {
    const l = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];

  target.save();
  for (const disk of disks) {
    const c = disk.center;
    const ax = norm3(disk.axis || [1, 0, 0]);
    const ref = Math.abs(ax[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
    const e1 = norm3(cross3(ax, ref));
    const e2 = cross3(ax, e1);
    const R = 0.5 * Number(disk.diameter);
    const Rh = 0.5 * Number(disk.hub_diameter || 0);
    const spin = Number(disk.spin ?? -1);
    const ringPts = (rad, xOff, n) => {
      const pts = [];
      for (let i = 0; i <= n; i += 1) {
        const th = (2 * Math.PI * i) / n;
        const ct = Math.cos(th), st = Math.sin(th);
        pts.push(toScreen(project([
          c[0] + xOff * ax[0] + rad * (ct * e1[0] + st * e2[0]),
          c[1] + xOff * ax[1] + rad * (ct * e1[1] + st * e2[1]),
          c[2] + xOff * ax[2] + rad * (ct * e1[2] + st * e2[2]),
        ])));
      }
      return pts;
    };

    // Downstream slipstream envelope preview (2.2 D with mild contraction).
    const slipLen = 2.2 * Number(disk.diameter);
    const Rs = R * 0.92;
    const ring0 = ringPts(R, 0, 36);
    const ring1 = ringPts(Rs, slipLen, 36);
    target.strokeStyle = 'rgba(79, 220, 255, 0.28)';
    target.lineWidth = 1;
    target.setLineDash([4, 4]);
    target.beginPath();
    ring1.forEach((p, i) => (i ? target.lineTo(p[0], p[1]) : target.moveTo(p[0], p[1])));
    target.stroke();
    for (let k = 0; k < 36; k += 9) {
      target.beginPath();
      target.moveTo(ring0[k][0], ring0[k][1]);
      target.lineTo(ring1[k][0], ring1[k][1]);
      target.stroke();
    }
    target.setLineDash([]);

    // Translucent rotor disk face & rim.
    const hasSwirl = disk.swirl !== false;
    target.beginPath();
    ring0.forEach((p, i) => (i ? target.lineTo(p[0], p[1]) : target.moveTo(p[0], p[1])));
    target.closePath();
    target.fillStyle = !hasSwirl ? 'rgba(82, 229, 168, 0.22)'
      : (spin < 0 ? 'rgba(79, 220, 255, 0.22)' : 'rgba(255, 168, 76, 0.22)');
    target.fill();
    target.strokeStyle = !hasSwirl ? '#52e5a8' : (spin < 0 ? '#4fdcff' : '#ffa84c');
    target.lineWidth = 2;
    target.stroke();

    // Hub circle if present.
    if (Rh > 1e-4) {
      const hub = ringPts(Rh, 0, 20);
      target.beginPath();
      hub.forEach((p, i) => (i ? target.lineTo(p[0], p[1]) : target.moveTo(p[0], p[1])));
      target.closePath();
      target.fillStyle = 'rgba(20, 28, 38, 0.7)';
      target.fill();
      target.strokeStyle = '#d7e3f4';
      target.lineWidth = 1;
      target.stroke();
    }

    if (hasSwirl) {
      // Spin-direction arrow near rim.
      const thA = 0.35;
      const thB = thA + spin * 0.75;
      const arcPts = [];
      for (let i = 0; i <= 10; i += 1) {
        const th = thA + ((thB - thA) * i) / 10;
        const rA = 0.78 * R;
        arcPts.push(toScreen(project([
          c[0] + rA * (Math.cos(th) * e1[0] + Math.sin(th) * e2[0]),
          c[1] + rA * (Math.cos(th) * e1[1] + Math.sin(th) * e2[1]),
          c[2] + rA * (Math.cos(th) * e1[2] + Math.sin(th) * e2[2]),
        ])));
      }
      target.beginPath();
      arcPts.forEach((p, i) => (i ? target.lineTo(p[0], p[1]) : target.moveTo(p[0], p[1])));
      target.strokeStyle = '#ffffff';
      target.lineWidth = 2;
      target.stroke();
      const tip = arcPts[arcPts.length - 1], prev = arcPts[arcPts.length - 2];
      const ang = Math.atan2(tip[1] - prev[1], tip[0] - prev[0]);
      target.beginPath();
      target.moveTo(tip[0], tip[1]);
      target.lineTo(tip[0] - 7 * Math.cos(ang - 0.5), tip[1] - 7 * Math.sin(ang - 0.5));
      target.lineTo(tip[0] - 7 * Math.cos(ang + 0.5), tip[1] - 7 * Math.sin(ang + 0.5));
      target.closePath();
      target.fillStyle = '#ffffff';
      target.fill();
    } else {
      // Straight axial jet-exhaust arrow (zero swirl).
      const p0 = toScreen(project([c[0], c[1], c[2]]));
      const p1 = toScreen(project([
        c[0] + 0.95 * Number(disk.diameter) * ax[0],
        c[1] + 0.95 * Number(disk.diameter) * ax[1],
        c[2] + 0.95 * Number(disk.diameter) * ax[2],
      ]));
      target.beginPath();
      target.moveTo(p0[0], p0[1]);
      target.lineTo(p1[0], p1[1]);
      target.strokeStyle = '#d7ffec';
      target.lineWidth = 2;
      target.stroke();
      const ang = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
      target.beginPath();
      target.moveTo(p1[0], p1[1]);
      target.lineTo(p1[0] - 8 * Math.cos(ang - 0.45), p1[1] - 8 * Math.sin(ang - 0.45));
      target.lineTo(p1[0] - 8 * Math.cos(ang + 0.45), p1[1] - 8 * Math.sin(ang + 0.45));
      target.closePath();
      target.fillStyle = '#d7ffec';
      target.fill();
    }
  }
  target.restore();
}

// QUAD_VIEW_SPECS moved into tools/web/static/quad_compare.js (window.DPanelQuad).

function signedDivergingColor(scalar, hiAbs, alpha) {
  const safeHi = Math.max(hiAbs, 1e-12);
  const end = scalar < 0 ? [24, 91, 193] : [208, 38, 42];
  const t = Math.min(1, Math.sqrt(Math.abs(scalar / safeHi)));
  const rgb = end.map((v) => Math.round(245 + (v - 245) * t));
  return 'rgba(' + rgb.join(',') + ',' + (alpha === undefined ? 0.96 : alpha) + ')';
}

function computeArrayBounds(arrays, signed, fullRange, errQuantile) {
  let rawLo = Infinity, rawHi = -Infinity;
  const vals = [];
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i += 1) {
      const v = arr[i];
      if (!Number.isFinite(v)) continue;
      if (v < rawLo) rawLo = v;
      if (v > rawHi) rawHi = v;
      if (!fullRange) vals.push(signed ? Math.abs(v) : v);
    }
  }
  if (rawLo > rawHi) return { lo: -1, hi: 1, rawLo: 0, rawHi: 0, clipped: false };
  if (signed) {
    let hi = Math.max(-rawLo, rawHi, 1e-12);
    let clipped = false;
    if (!fullRange && vals.length >= 20) {
      vals.sort((a, b) => a - b);
      const qHi = sortedQuantile(vals, errQuantile || 0.99);
      if (qHi > 1e-12 && qHi < hi) { hi = qHi; clipped = true; }
    }
    return { lo: -hi, hi, rawLo, rawHi, clipped };
  }
  let lo = rawLo, hi = rawHi;
  if (!fullRange && vals.length >= 20) {
    vals.sort((a, b) => a - b);
    const qLo = sortedQuantile(vals, 0.02);
    const qHi = sortedQuantile(vals, 0.995);
    if (qHi > qLo) { lo = qLo; hi = qHi; }
  }
  if (hi <= lo) { lo -= 1e-6; hi += 1e-6; }
  return { lo, hi, rawLo, rawHi, clipped: lo > rawLo + 1e-9 || hi < rawHi - 1e-9 };
}

function isMeshPreview() {
  return Boolean(state.result?.dataset_case?.case_info?.preview_only);
}

function sceneField() {
  const field = state.result && state.result.field;
  if (!field || (!field.cp?.length && !state.result?.dataset_case?.case_info?.live_fixed)) return null;
  if (isMeshPreview()) {
    if (!field.cp_rans_true || state.resultViewMode === 'mesh_only') {
      return toHalfModelScene({
        vertices: field.vertices,
        faces: field.faces,
        wake: field.wake_faces || [],
        wakeStrands: field.wake_strands || [],
        softWake: field.soft_wake || [],
        trailingEdges: field.trailing_edges || [],
        mode: 'mesh',
        mirror: false,
        fitFacesOnly: true,
        crispMeshEdges: true,
      });
    }
    return toHalfModelScene({
      vertices: field.vertices,
      faces: field.faces,
      cp: field.cp_rans_true,
      sensitivity: false,
      isCf: false,
      fieldKey: 'cp_rans_true',
      wake: field.wake_faces || [],
      wakeStrands: field.wake_strands || [],
      softWake: field.soft_wake || [],
      trailingEdges: field.trailing_edges || [],
      mode: 'cp',
      mirror: false,
      fitFacesOnly: true,
      crispMeshEdges: true,
    });
  }
  const key = state.resultViewMode;
  if (window.DPanelQuad?.isQuadView(key)) {
    return window.DPanelQuad.buildQuadScene(state.result, key, state.headInput, toHalfModelScene);
  }
  const resolvedArr = window.DPanelQuad
    ? window.DPanelQuad.resolveSingleFieldArray(state.result, key, state.headInput)
    : field[key];
  if (!resolvedArr) return null;
  const isSigned = key === 'dCL_dn' || key === 'dCD_dn' || key === 'cp_delta' || key === 'cp_err_head';
  const isCf = key === 'cf_head' || key === 'cf_true';
  const showWakeOnSingle = !state.result?.dataset_case
    || state.result?.dataset_case?.case_info?.dataset === 'freeass_showcase'
    || ['cp', 'dCL_dn', 'dCD_dn', 'mesh_only'].includes(key);
  return toHalfModelScene({
    vertices: field.vertices,
    faces: field.faces,
    cp: resolvedArr,
    sensitivity: isSigned,
    isCf,
    fieldKey: key,
    refined: key === 'cp' && field.refined,
    refinedWake: key === 'cp' && field.refined_wake,
    wake: showWakeOnSingle ? (field.wake_faces || []) : [],
    wakeStrands: showWakeOnSingle ? (field.wake_strands || []) : [],
    softWake: showWakeOnSingle ? (field.soft_wake || []) : [],
    trailingEdges: showWakeOnSingle ? (field.trailing_edges || []) : [],
    mode: 'cp',
    mirror: false,
    fitFacesOnly: true,
  });
}

function triangleAreaBelow(y, ymin, ymid, ymax) {
  // The spanwise cross-section length varies linearly between the triangle vertices.
  if (y <= ymin) return 0;
  if (y >= ymax) return 1;
  if (y < ymid) return (y - ymin) ** 2 / ((ymid - ymin) * (ymax - ymin));
  return 1 - (ymax - y) ** 2 / ((ymax - ymid) * (ymax - ymin));
}

function spanwisePressure(field, alpha, referenceArea) {
  let edges = field.span_edges;
  if (!edges) {
    const levels = new Set([0]);
    for (const face of field.faces) {
      for (const id of face) levels.add(Math.abs(field.vertices[id][1]));
    }
    edges = Array.from(levels).sort((a, b) => a - b);
  }
  const count = edges.length - 1;
  if (count < 1) return null;
  const lift = new Array(count).fill(0);
  const drag = new Array(count).fill(0);
  const isHalf = Boolean(field.half_model) || Boolean(field.mirror) || field.faces.every((fc) => {
    const yc = ((field.vertices[fc[0]]?.[1] || 0) + (field.vertices[fc[1]]?.[1] || 0) + (field.vertices[fc[2]]?.[1] || 0)) / 3;
    return yc >= -1e-5;
  });
  const scale = (isHalf ? 2 : 1) / referenceArea;
  const sin = Math.sin(alpha), cos = Math.cos(alpha);
  for (let f = 0; f < field.faces.length; f += 1) {
    const [a, b, c] = field.faces[f].map(id => field.vertices[id]);
    const nx = ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])) / 2;
    const nz = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2;
    const cl = -field.cp[f] * (-sin * nx + cos * nz) * scale;
    const cd = -field.cp[f] * (cos * nx + sin * nz) * scale;
    if (field.face_strips) {
      const i = field.face_strips[f];
      lift[i] += cl;
      drag[i] += cd;
      continue;
    }
    const [ymin, ymid, ymax] = [a[1], b[1], c[1]].sort((u, v) => u - v);
    if (ymin === ymax) continue; // The face has zero lift and drag projection.
    const near = ymin <= 0 && ymax >= 0 ? 0 : Math.min(Math.abs(ymin), Math.abs(ymax));
    const far = Math.max(Math.abs(ymin), Math.abs(ymax));
    let first = 0, last = count;
    while (first + 1 < last) {
      const mid = Math.floor((first + last) / 2);
      if (edges[mid] <= near) first = mid;
      else last = mid;
    }
    for (let i = first; i < count && edges[i] < far; i += 1) {
      const lo = edges[i], hi = edges[i + 1];
      const weight = triangleAreaBelow(hi, ymin, ymid, ymax) - triangleAreaBelow(lo, ymin, ymid, ymax)
        + triangleAreaBelow(-lo, ymin, ymid, ymax) - triangleAreaBelow(-hi, ymin, ymid, ymax);
      lift[i] += weight * cl;
      drag[i] += weight * cd;
    }
  }
  for (let i = 0; i < count; i += 1) {
    const width = edges[i + 1] - edges[i];
    lift[i] /= width;
    drag[i] /= width;
  }
  return { edges, lift, drag };
}

function drawSpanwisePressure(kind, width, height, result, targetContext) {
  const context = targetContext || ctx;
  const field = result && result.field;
  if (!field || !field.cp || !field.faces || !field.vertices) return false;
  const alpha = Number(result.alpha ?? result.options?.alpha ?? 0) * Math.PI / 180;
  const referenceArea = Number(field.reference_area || result.reference_area || (result.mesh_info && result.mesh_info.reference_area) || 1);

  const bundle = window.DPanelQuad?.resolveDatasetBundle(result, state.headInput);
  const seriesSpecs = [{ label: 'DPanel', color: '#60a5fa', dashed: true, cpArr: field.cp }];
  if (bundle?.fast?.fields?.cp) seriesSpecs.push({ label: 'DPanel代理', color: '#38bdf8', dashed: true, cpArr: bundle.fast.fields.cp });
  if (bundle?.fields?.cp_rans_head || field.cp_rans_head) {
    seriesSpecs.push({ label: bundle?.headLabel || 'RANS头预测', color: '#58c98a', dashed: false, cpArr: bundle?.fields?.cp_rans_head || field.cp_rans_head });
  }
  if (field.cp_rans_true) seriesSpecs.push({ label: '实际RANS', color: '#f59e0b', dashed: false, cpArr: field.cp_rans_true });

  const distributions = seriesSpecs.map((s) => ({
    ...s,
    dist: spanwisePressure({ ...field, cp: s.cpArr }, alpha, referenceArea),
  })).filter((s) => s.dist);
  if (!distributions.length) return false;
  const edges = distributions[0].dist.edges;
  const yMax = edges[edges.length - 1];
  let maxAbs = 1e-9;
  distributions.forEach((s) => {
    s.dist[kind].forEach((v) => { maxAbs = Math.max(maxAbs, Math.abs(v)); });
  });
  const pad = { left: 74, right: 24, top: 44, bottom: 48 };
  const plotWidth = width - pad.left - pad.right, plotHeight = height - pad.top - pad.bottom;
  context.fillStyle = '#0d1116'; context.fillRect(0, 0, width, height);
  context.strokeStyle = '#34404e'; context.lineWidth = 1; context.beginPath();
  context.moveTo(pad.left, pad.top); context.lineTo(pad.left, height - pad.bottom); context.lineTo(width - pad.right, height - pad.bottom); context.stroke();
  const zeroY = pad.top + plotHeight / 2;
  context.strokeStyle = '#283340'; context.beginPath(); context.moveTo(pad.left, zeroY); context.lineTo(width - pad.right, zeroY); context.stroke();
  context.fillStyle = '#dce6f2'; context.font = 'bold 15px "Microsoft YaHei", sans-serif';
  context.fillText(kind === 'lift' ? '压力积分升力展向分布' : '压力积分阻力展向分布', pad.left, 24);
  if (distributions.length > 1) {
    let lx = pad.left + 190;
    context.font = '12px "Microsoft YaHei", sans-serif';
    distributions.forEach((s) => {
      context.save();
      context.strokeStyle = s.color;
      context.lineWidth = 2.2;
      if (s.dashed) context.setLineDash([5, 3]);
      context.beginPath(); context.moveTo(lx, 20); context.lineTo(lx + 18, 20); context.stroke();
      context.setLineDash([]);
      context.fillStyle = '#d7e3f1';
      context.fillText(s.label, lx + 23, 24);
      context.restore();
      lx += context.measureText(s.label).width + 44;
    });
  }
  context.fillStyle = '#9aa7b8'; context.font = '13px "Microsoft YaHei", sans-serif';
  context.fillText((kind === 'lift' ? 'dCL/d|y|' : 'dCD/d|y|') + ' [1/m]', 8, pad.top + 8);
  context.fillText('0', pad.left - 18, zeroY + 4);
  context.fillText(field.span_edges ? '尾缘站位 |y| [m]' : '半展向 |y| [m]', width / 2 - 52, height - 14);
  context.fillText('0', pad.left - 4, height - pad.bottom + 20);
  context.fillText(yMax.toFixed(2), width - pad.right - 36, height - pad.bottom + 20);
  distributions.forEach((s) => {
    const values = s.dist[kind];
    context.save();
    context.strokeStyle = s.color;
    context.lineWidth = 2.1;
    if (s.dashed) context.setLineDash([6, 4]);
    context.beginPath();
    values.forEach((value, i) => {
      const x1 = pad.left + plotWidth * edges[i] / yMax;
      const x2 = pad.left + plotWidth * edges[i + 1] / yMax;
      const y = zeroY - value / maxAbs * (plotHeight * 0.46);
      if (i === 0) context.moveTo(x1, y); else context.lineTo(x1, y);
      context.lineTo(x2, y);
    });
    context.stroke();
    context.restore();
  });
  return true;
}

function drawStar(context, cx, cy, r) {
  context.beginPath();
  for (let i = 0; i < 10; i += 1) {
    const rad = i % 2 === 0 ? r : r * 0.45;
    const ang = -Math.PI / 2 + (i * Math.PI) / 5;
    const x = cx + Math.cos(ang) * rad;
    const y = cy + Math.sin(ang) * rad;
    if (i === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  }
  context.closePath();
}

const POLAR_MARKER_SHAPES = ['circle', 'square', 'triangle', 'diamond'];

function seriesMarkerShape(series, index) {
  if (series && series.markerOnly) return 'star';
  if (series && series.shape) return series.shape;
  return POLAR_MARKER_SHAPES[index % POLAR_MARKER_SHAPES.length];
}

function drawMarkerShape(context, shape, cx, cy, r) {
  context.beginPath();
  if (shape === 'star') {
    drawStar(context, cx, cy, r * 1.45);
    return;
  }
  if (shape === 'square') {
    const s = r * 1.65;
    context.rect(cx - s * 0.5, cy - s * 0.5, s, s);
    return;
  }
  if (shape === 'triangle') {
    const h = r * 1.25;
    context.moveTo(cx, cy - h);
    context.lineTo(cx + h * 0.92, cy + h * 0.78);
    context.lineTo(cx - h * 0.92, cy + h * 0.78);
    context.closePath();
    return;
  }
  if (shape === 'diamond') {
    const d = r * 1.22;
    context.moveTo(cx, cy - d);
    context.lineTo(cx + d, cy);
    context.lineTo(cx, cy + d);
    context.lineTo(cx - d, cy);
    context.closePath();
    return;
  }
  context.arc(cx, cy, r, 0, 2 * Math.PI);
}

function drawLegendStrip(items, width, top) {
  ctx.save();
  ctx.font = '12.5px Consolas, "Microsoft YaHei", sans-serif';
  let x = 16;
  let y = top;
  items.forEach((item) => {
    const textWidth = ctx.measureText(item.label).width;
    if (x + textWidth + 36 > width - 16) {
      x = 16;
      y += 20;
    }
    const color = item.color || '#5cc8f2';
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.1;
    ctx.setLineDash(item.dashed ? [5, 3] : []);
    if (!item.markerOnly) {
      ctx.beginPath();
      ctx.moveTo(x, y - 4.5);
      ctx.lineTo(x + 20, y - 4.5);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    drawMarkerShape(ctx, item.shape || (item.markerOnly ? 'star' : 'circle'), x + 10, y - 4.5, 3.2);
    ctx.fill();
    ctx.fillStyle = '#dbe5f0';
    ctx.fillText(item.label, x + 25, y);
    x += textWidth + 42;
  });
  ctx.restore();
  return y + 12;
}

function stepDecimals(step) {
  if (!Number.isFinite(step) || step <= 0) return 2;
  for (let d = 0; d <= 6; d += 1) {
    const scaled = step * Math.pow(10, d);
    if (Math.abs(scaled - Math.round(scaled)) < 1e-6) return d;
  }
  return 4;
}

function formatAxisTick(value, step, decimals, suffix = '') {
  if (!Number.isFinite(value)) return '';
  if (Math.abs(value) < Math.max(1e-12, step * 1e-6)) return '0' + suffix;
  if (decimals <= 6 && Math.abs(value) < 1e4 && (Math.abs(value) >= 1e-4 || decimals <= 5)) {
    return value.toFixed(decimals) + suffix;
  }
  return value.toExponential(2) + suffix;
}

function computeAcademicAxis(dataMin, dataMax, targetCount = 5, options = {}) {
  const isAngle = Boolean(options.isAngle);
  const padFrac = options.padFrac ?? 0.06;
  if (!Number.isFinite(dataMin) || !Number.isFinite(dataMax)) {
    return { lo: 0, hi: 1, step: 0.25, decimals: 2, ticks: [0, 0.25, 0.5, 0.75, 1] };
  }
  let viewLo, viewHi;
  if (dataMax <= dataMin) {
    const pad = Math.max(isAngle ? 2.0 : 1e-3, Math.abs(dataMax) * 0.15);
    viewLo = dataMin - pad;
    viewHi = dataMax + pad;
  } else {
    const span = dataMax - dataMin;
    viewLo = dataMin - span * padFrac;
    viewHi = dataMax + span * padFrac;
  }
  const viewSpan = Math.max(1e-12, viewHi - viewLo);
  const rawStep = viewSpan / Math.max(2, targetCount - 1);
  const baseExp = Math.floor(Math.log10(rawStep));
  const mults = isAngle ? [1, 2, 4, 5] : [1, 2, 2.5, 5];
  let best = null;

  for (let exp = baseExp - 1; exp <= baseExp + 1; exp += 1) {
    const p10 = Math.pow(10, exp);
    for (const m of mults) {
      const step = m * p10;
      const tMin = Math.ceil((viewLo - step * 1e-9) / step) * step;
      const tMax = Math.floor((viewHi + step * 1e-9) / step) * step;
      if (tMax < tMin - step * 1e-9) continue;
      const count = Math.round((tMax - tMin) / step) + 1;
      if (count < 2 || count > 12) continue;
      const rangePenalty = (count < 4 ? (4 - count) * 6 : 0) + (count > 7 ? (count - 7) * 4 : 0);
      const multPenalty = (m === 2.5 || m === 4) ? 0.35 : 0;
      const score = Math.abs(count - targetCount) + rangePenalty + multPenalty;
      if (!best || score < best.score) {
        const ticks = [];
        for (let k = 0; k < count; k += 1) {
          const v = tMin + k * step;
          ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
        }
        best = { lo: viewLo, hi: viewHi, step, decimals: stepDecimals(step), ticks, score };
      }
    }
  }
  if (!best) {
    const step = viewSpan / Math.max(2, targetCount - 1);
    const ticks = [];
    for (let k = 0; k < targetCount; k += 1) ticks.push(viewLo + k * step);
    return { lo: viewLo, hi: viewHi, step, decimals: stepDecimals(step), ticks };
  }
  return { lo: best.lo, hi: best.hi, step: best.step, decimals: best.decimals, ticks: best.ticks };
}

function niceTicks(lo, hi, targetCount = 5) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { lo: 0, hi: 1, ticks: [0, 1] };
  if (hi <= lo) {
    const pad = Math.max(1e-4, Math.abs(hi) * 0.08);
    lo -= pad;
    hi += pad;
  } else {
    const span = hi - lo;
    lo -= span * 0.08;
    hi += span * 0.08;
  }
  const rawStep = (hi - lo) / Math.max(2, targetCount - 1);
  const pow10 = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const frac = rawStep / pow10;
  let niceFrac = 10;
  if (frac <= 1.2) niceFrac = 1;
  else if (frac <= 2.2) niceFrac = 2;
  else if (frac <= 3.0) niceFrac = 2.5;
  else if (frac <= 5.5) niceFrac = 5;
  const step = niceFrac * pow10;
  const tickLo = Math.floor(lo / step) * step;
  const tickHi = Math.ceil(hi / step) * step;
  const ticks = [];
  for (let v = tickLo; v <= tickHi + step * 0.5; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    if (ticks.length > 10) break;
  }
  return { lo: tickLo, hi: tickHi, ticks };
}

function formatMetricValue(metric, v, isTick = false) {
  if (!Number.isFinite(v)) return '-';
  if (Math.abs(v) < 1e-12) return '0';
  if (metric === 'CDi' || metric === 'CD_pressure' || metric === 'error_CL' || metric === 'error_CD_pressure') {
    return v.toFixed(isTick ? 4 : 5);
  }
  if (metric === 'CL' || metric === 'span_efficiency' || metric === 'CM_y') {
    return v.toFixed(isTick ? 3 : 4);
  }
  return v.toPrecision(4);
}

function formatDuration(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return '-';
  const s = Number(sec);
  if (s <= 0) return '-';
  if (s < 1.0) return `${Math.round(s * 1000)} ms`;
  return `${s.toFixed(2)} s`;
}

function resolveDeviceLabel(result) {
  if (!result) return '';
  if (result.device_label) return String(result.device_label);
  const opts = result.options || {};
  const gpu = opts.compute_gpu_name || result.compute_gpu_name || result.device_name || '';
  if (gpu) {
    return String(gpu)
      .replace(/^NVIDIA\s+/i, '')
      .replace(/^GeForce\s+/i, '')
      .replace(/\s*(Blackwell\s+)?Workstation Edition/gi, '')
      .replace(/\s+/g, ' ')
      .trim();
  }
  const used = String(opts.device_used || result.assembly_device || result.device || '').trim();
  if (!used) return '';
  if (used.toLowerCase() === 'cpu') return 'CPU';
  const m = used.match(/\(([^)]+)\)/);
  if (m) {
    const inner = m[1];
    return inner.includes('·') ? inner.split('·').pop().trim() : inner.trim();
  }
  return used.toUpperCase();
}

function formatDurationWithDevice(sec, devLabel) {
  const dur = formatDuration(sec);
  if (dur === '-') return '-';
  return devLabel ? `${dur} · ${devLabel}` : dur;
}

function drawConvergence(conv, spanload, width, height) {
  if (!conv || !conv.series || !conv.series.length) return;
  ctx.save();
  ctx.font = 'bold 15px "Microsoft YaHei", sans-serif';
  ctx.fillStyle = '#eaf1fb';
  ctx.fillText(conv.title || '网格收敛性曲线', 14, 22);
  ctx.restore();
  const topOffset = 10 + drawLegendStrip(
    conv.series.map((s) => ({ label: s.label, color: s.color, dashed: s.dashed, markerOnly: s.markerOnly })),
    width,
    44
  );

  const metrics = (conv.metrics && conv.metrics.length ? conv.metrics : ['CL', 'CDi', 'CD_pressure']).slice();
  const hasSpanload = Boolean(spanload && spanload.groups && Object.keys(spanload.groups).length);
  const panelCount = metrics.length + (hasSpanload ? 1 : 0);
  const availH = Math.max(180, height - topOffset - 12);
  const panelH = availH / panelCount;
  const left = 78, right = 36, plotW = Math.max(100, width - left - right);
  const xKey = conv.x_key || 'panels';

  const xPointMap = new Map();
  conv.series.forEach((s) => (s.points || []).forEach((p) => {
    const xv = p[xKey];
    if (!Number.isFinite(xv)) return;
    if (!xPointMap.has(xv) || (!xPointMap.get(xv).tag && p.tag)) {
      xPointMap.set(xv, { x: xv, tag: p.tag || '' });
    }
  }));
  const xStations = Array.from(xPointMap.values()).sort((a, b) => a.x - b.x);
  const xMinRaw = xStations.length ? xStations[0].x : 0;
  const xMaxRaw = xStations.length ? xStations[xStations.length - 1].x : 1;
  const xPad = xMaxRaw === xMinRaw ? Math.max(1, xMinRaw * 0.2) : (xMaxRaw - xMinRaw) * 0.10;
  const xLo = xMinRaw - xPad, xHi = xMaxRaw + xPad;
  const mapX = (xv) => left + plotW * ((xv - xLo) / (xHi - xLo || 1));

  const labelsMap = {
    CL: 'CL', CDi: 'Trefftz CDi', CD_pressure: 'CD_pressure', CM_y: 'CM_y',
    span_efficiency: '展向效率 e', error_CL: '|ΔCL| 误差', error_CD_pressure: '|ΔCDp| 误差',
  };

  ctx.save();
  metrics.forEach((metric, j) => {
    const yTop = topOffset + j * panelH + 20;
    const bottomPad = j === metrics.length - 1 ? 30 : 24;
    const boxH = Math.max(46, panelH - 20 - bottomPad);
    const yVals = [];
    conv.series.forEach((s) => (s.points || []).forEach((p) => {
      if (Number.isFinite(p[metric])) yVals.push(p[metric]);
    }));
    const refs = (conv.references && conv.references[metric]) || [];
    refs.forEach((r) => { if (Number.isFinite(r.value)) yVals.push(r.value); });
    if (!yVals.length) return;

    const { lo, hi, ticks } = niceTicks(Math.min(...yVals), Math.max(...yVals), 5);
    const mapY = (yv) => yTop + boxH * ((hi - yv) / (hi - lo || 1));

    ctx.font = 'bold 13px "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#d4e4f7';
    ctx.fillText(labelsMap[metric] || metric, left, yTop - 6);

    // Subtle vertical gridlines at actual mesh counts
    ctx.strokeStyle = '#1d2836';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    xStations.forEach((st) => {
      const px = mapX(st.x);
      ctx.beginPath();
      ctx.moveTo(px, yTop);
      ctx.lineTo(px, yTop + boxH);
      ctx.stroke();
    });

    // Horizontal gridlines & multi-tick y-axis labels
    ctx.font = '12px Consolas, "Microsoft YaHei", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ticks.forEach((tv) => {
      const py = mapY(tv);
      if (py < yTop - 1 || py > yTop + boxH + 1) return;
      ctx.strokeStyle = '#243242';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(left + plotW, py);
      ctx.stroke();
      ctx.fillStyle = '#97aac0';
      ctx.fillText(formatMetricValue(metric, tv, true), left - 8, py);
    });
    ctx.setLineDash([]);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';

    ctx.strokeStyle = '#2d3b4c';
    ctx.lineWidth = 1;
    ctx.strokeRect(left, yTop, plotW, boxH);

    const placedBoxes = [];
    const overlaps = (box) => placedBoxes.some((b) => !(
      box.x2 < b.x1 || box.x1 > b.x2 || box.y2 < b.y1 || box.y1 > b.y2
    ));
    const tryPlaceText = (text, cx, cy, color, font = '11.5px Consolas, "Microsoft YaHei", sans-serif', align = 'center') => {
      ctx.font = font;
      const w = ctx.measureText(text).width;
      const h = 13;
      const x1 = align === 'center' ? cx - w / 2 : (align === 'right' ? cx - w : cx);
      const xClamped = Math.max(left + 3, Math.min(left + plotW - w - 3, x1));
      const yClamped = Math.max(yTop + h, Math.min(yTop + boxH - 3, cy));
      const box = { x1: xClamped - 2, y1: yClamped - h + 1, x2: xClamped + w + 2, y2: yClamped + 2 };
      if (overlaps(box)) return false;
      placedBoxes.push(box);
      ctx.fillStyle = color;
      ctx.fillText(text, xClamped, yClamped);
      return true;
    };

    refs.forEach((r) => {
      const ry = mapY(r.value);
      ctx.save();
      ctx.strokeStyle = r.color || '#ff9d5c';
      ctx.setLineDash([6, 4]);
      ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(left, ry); ctx.lineTo(left + plotW, ry); ctx.stroke();
      ctx.setLineDash([]);
      const refText = `${r.label} (${formatMetricValue(metric, r.value)})`;
      if (!tryPlaceText(refText, left + 8, ry - 5, r.color || '#ff9d5c', '12px Consolas, "Microsoft YaHei", sans-serif', 'left')) {
        tryPlaceText(refText, left + 8, ry + 13, r.color || '#ff9d5c', '12px Consolas, "Microsoft YaHei", sans-serif', 'left');
      }
      ctx.restore();
    });

    // Plot polylines & points first
    conv.series.forEach((s, si) => {
      const pts = (s.points || []).filter((p) => Number.isFinite(p[metric]) && Number.isFinite(p[xKey]));
      if (!pts.length) return;
      ctx.save();
      ctx.strokeStyle = s.color || '#5cc8f2';
      ctx.fillStyle = s.color || '#5cc8f2';
      ctx.lineWidth = 2.2;
      if (s.dashed) ctx.setLineDash([5, 4]);
      if (!s.markerOnly && pts.length > 1) {
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const px = mapX(p[xKey]), py = mapY(p[metric]);
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      ctx.setLineDash([]);
      pts.forEach((p, idx) => {
        const px = mapX(p[xKey]), py = mapY(p[metric]);
        if (s.markerOnly) {
          drawStar(ctx, px, py, 5.5);
          ctx.fill();
        } else {
          ctx.beginPath(); ctx.arc(px, py, 4.2, 0, 2 * Math.PI); ctx.fill();
        }
        if (si === 0 && state.rawResult?.density_rows && idx === state.densityIndex) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.8;
          ctx.beginPath(); ctx.arc(px, py, 8, 0, 2 * Math.PI); ctx.stroke();
          ctx.strokeStyle = s.color || '#5cc8f2';
        }
      });
      ctx.restore();
    });

    // Annotate actual numeric values on data points (primary series first, then others without overlapping)
    const labelOrder = conv.series.map((s, si) => ({ s, si })).sort((a, b) => {
      const score = (item) => (item.si === 0 ? 0 : (item.s.dashed ? 2 : 1));
      return score(a) - score(b);
    });
    labelOrder.forEach(({ s, si }) => {
      const pts = (s.points || []).filter((p) => Number.isFinite(p[metric]) && Number.isFinite(p[xKey]));
      const textColor = si === 0 ? '#f1f6fc' : (s.color || '#b8c9dc');
      pts.forEach((p) => {
        const px = mapX(p[xKey]), py = mapY(p[metric]);
        const valText = formatMetricValue(metric, p[metric]);
        const candidates = [
          [px, py - 9, 'center'],
          [px, py + 17, 'center'],
          [px + 8, py + 4, 'left'],
          [px - 8, py + 4, 'right'],
        ];
        for (const [tx, ty, align] of candidates) {
          if (tryPlaceText(valText, tx, ty, textColor, '11.5px Consolas, "Microsoft YaHei", sans-serif', align)) {
            break;
          }
        }
      });
    });

    // Draw x-axis tick marks and panel counts under the last convergence metric panel
    if (j === metrics.length - 1) {
      ctx.font = '12px Consolas, "Microsoft YaHei", sans-serif';
      ctx.fillStyle = '#b9cbe0';
      ctx.textAlign = 'center';
      let lastTickRight = -Infinity;
      xStations.forEach((st) => {
        const px = mapX(st.x);
        ctx.strokeStyle = '#4e6278';
        ctx.beginPath();
        ctx.moveTo(px, yTop + boxH);
        ctx.lineTo(px, yTop + boxH + 4);
        ctx.stroke();
        const label = st.tag && !String(st.tag).includes(String(st.x))
          ? `${st.tag} (${st.x}面)`
          : `${st.x}面`;
        const w = ctx.measureText(label).width;
        if (px - w / 2 > lastTickRight + 6) {
          const cx = Math.max(left + w / 2, Math.min(left + plotW - w / 2, px));
          ctx.fillText(label, cx, yTop + boxH + 17);
          lastTickRight = cx + w / 2;
        }
      });
      ctx.textAlign = 'right';
      ctx.fillStyle = '#8fa0b5';
      ctx.fillText(conv.x_label || '壁面面元数', left + plotW, yTop + boxH + 29);
      ctx.textAlign = 'left';
    }
  });

  if (hasSpanload) {
    const j = metrics.length;
    const yTop = topOffset + j * panelH + 22;
    const boxH = Math.max(46, panelH - 52);
    const eta = spanload.eta;
    ctx.font = 'bold 13px "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#d4e4f7';
    ctx.fillText('双翼归一化展向环量 Γ*(η)', left, yTop - 6);
    const groupNames = Object.keys(spanload.groups);
    const allG = [];
    groupNames.forEach((g) => {
      allG.push(...spanload.groups[g].dpanel, ...spanload.groups[g].euler);
    });
    const { lo: gLo, hi: gHi, ticks: gTicks } = niceTicks(0, Math.max(0.8, ...allG), 4);
    const gx = (e) => left + plotW * (e / 0.85);
    const gy = (v) => yTop + boxH * ((gHi - v) / (gHi - gLo || 1));

    ctx.font = '12px Consolas, "Microsoft YaHei", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    gTicks.forEach((tv) => {
      const py = gy(tv);
      if (py < yTop - 1 || py > yTop + boxH + 1) return;
      ctx.strokeStyle = '#243242';
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(left, py); ctx.lineTo(left + plotW, py); ctx.stroke();
      ctx.fillStyle = '#97aac0';
      ctx.fillText(tv.toFixed(2), left - 8, py);
    });
    ctx.setLineDash([]);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    eta.forEach((e) => {
      const px = gx(e);
      ctx.strokeStyle = '#1d2836';
      ctx.beginPath(); ctx.moveTo(px, yTop); ctx.lineTo(px, yTop + boxH); ctx.stroke();
      ctx.fillStyle = '#b9cbe0';
      ctx.fillText(`η=${e.toFixed(1)}`, px, yTop + boxH + 16);
    });
    ctx.textAlign = 'left';
    ctx.strokeStyle = '#2d3b4c';
    ctx.strokeRect(left, yTop, plotW, boxH);
    const gColors = ['#5cc8f2', '#67d996'];
    groupNames.forEach((name, gi) => {
      const grp = spanload.groups[name];
      ctx.strokeStyle = gColors[gi % gColors.length];
      ctx.fillStyle = gColors[gi % gColors.length];
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      eta.forEach((e, idx) => {
        if (idx === 0) ctx.moveTo(gx(e), gy(grp.dpanel[idx]));
        else ctx.lineTo(gx(e), gy(grp.dpanel[idx]));
      });
      ctx.stroke();
      eta.forEach((e, idx) => {
        drawStar(ctx, gx(e), gy(grp.euler[idx]), 5);
        ctx.fill();
      });
    });
    ctx.font = '12.5px "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#aebcd0';
    ctx.fillText('实线=DPanel · 五角星=Euler文献 (η=0..0.8)', left + 8, yTop + boxH - 8);
  }
  ctx.restore();
}

function getPolarSeriesInfo() {
  const refPolars = state.rawResult?.reference_polars;
  const rows = state.batch?.polar;
  const rawSeries = refPolars?.series?.length
    ? refPolars.series
    : (rows?.length ? [{ label: '当前极曲线', color: '#5cc8f2', points: rows, _isSweep: true }] : []);
  const series = rawSeries.map((s, idx) => ({
    ...s,
    _index: idx,
    _shape: seriesMarkerShape(s, idx),
  }));
  const title = (refPolars && refPolars.title) || (rows?.length ? '气动极曲线与扫角特性' : 'CL / CD 极曲线与文献对比');
  return { title, series, isSweepOnly: !refPolars?.series?.length && Boolean(rows?.length) };
}

function buildSwatchSvg(color, dashed, shape, markerOnly) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('width', '20');
  svg.setAttribute('height', '10');
  svg.setAttribute('viewBox', '0 0 20 10');
  svg.setAttribute('aria-hidden', 'true');
  if (!markerOnly) {
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('x1', '1');
    line.setAttribute('y1', '5');
    line.setAttribute('x2', '19');
    line.setAttribute('y2', '5');
    line.setAttribute('stroke', color);
    line.setAttribute('stroke-width', '2');
    if (dashed) line.setAttribute('stroke-dasharray', '4 2.5');
    svg.appendChild(line);
  }
  let mark;
  if (shape === 'square') {
    mark = document.createElementNS(ns, 'rect');
    mark.setAttribute('x', '7.2');
    mark.setAttribute('y', '2.2');
    mark.setAttribute('width', '5.6');
    mark.setAttribute('height', '5.6');
  } else if (shape === 'triangle') {
    mark = document.createElementNS(ns, 'polygon');
    mark.setAttribute('points', '10,1.4 13.4,8.2 6.6,8.2');
  } else if (shape === 'diamond') {
    mark = document.createElementNS(ns, 'polygon');
    mark.setAttribute('points', '10,1.4 13.6,5 10,8.6 6.4,5');
  } else if (shape === 'star') {
    mark = document.createElementNS(ns, 'polygon');
    mark.setAttribute('points', '10,1 11.3,3.7 14.3,4.1 12.1,6.1 12.7,9 10,7.5 7.3,9 7.9,6.1 5.7,4.1 8.7,3.7');
  } else {
    mark = document.createElementNS(ns, 'circle');
    mark.setAttribute('cx', '10');
    mark.setAttribute('cy', '5');
    mark.setAttribute('r', '2.8');
  }
  mark.setAttribute('fill', color);
  svg.appendChild(mark);
  return svg;
}

function renderPolarSeriesBar() {
  const bar = el('polarSeriesBar');
  if (!bar) return;
  const activeView = state.tab === 'result' && ['compare', 'polar'].includes(state.resultViewMode);
  const { series } = activeView ? getPolarSeriesInfo() : { series: [] };
  if (!activeView || !series.length) {
    bar.hidden = true;
    bar.replaceChildren();
    return;
  }
  bar.hidden = false;
  bar.replaceChildren();

  const titleEl = document.createElement('span');
  titleEl.className = 'series-bar-title';
  titleEl.textContent = '显示曲线';
  bar.appendChild(titleEl);

  const visibleCount = series.filter((s) => !state.polarHidden.has(s._index)).length;
  if (series.length > 1) {
    const countEl = document.createElement('span');
    countEl.className = 'series-count';
    countEl.textContent = `${visibleCount}/${series.length}`;
    bar.appendChild(countEl);

    const makeAction = (label, handler, disabled) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'mini';
      btn.textContent = label;
      btn.disabled = Boolean(disabled);
      btn.addEventListener('click', handler);
      return btn;
    };
    bar.appendChild(makeAction('全选', () => {
      state.polarHidden.clear();
      renderPolarSeriesBar();
      draw();
    }, visibleCount === series.length));
    bar.appendChild(makeAction('清空', () => {
      series.forEach((s) => state.polarHidden.add(s._index));
      renderPolarSeriesBar();
      draw();
    }, visibleCount === 0));
    bar.appendChild(makeAction('反选', () => {
      series.forEach((s) => {
        if (state.polarHidden.has(s._index)) state.polarHidden.delete(s._index);
        else state.polarHidden.add(s._index);
      });
      renderPolarSeriesBar();
      draw();
    }, false));
  }

  series.forEach((s) => {
    const isVisible = !state.polarHidden.has(s._index);
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'series-chip' + (isVisible ? ' active' : '');
    chip.style.setProperty('--series-color', s.color || '#5cc8f2');
    chip.setAttribute('aria-pressed', String(isVisible));
    chip.title = isVisible ? '点击隐藏该曲线' : '点击显示该曲线';

    const swatch = document.createElement('span');
    swatch.className = 'series-swatch';
    swatch.appendChild(buildSwatchSvg(s.color || '#5cc8f2', s.dashed, s._shape, s.markerOnly));
    chip.appendChild(swatch);

    const lbl = document.createElement('span');
    lbl.className = 'series-label';
    lbl.textContent = s.label;
    chip.appendChild(lbl);

    chip.addEventListener('click', () => {
      if (state.polarHidden.has(s._index)) state.polarHidden.delete(s._index);
      else state.polarHidden.add(s._index);
      renderPolarSeriesBar();
      draw();
    });
    bar.appendChild(chip);
  });
}

function drawAcademicSubplotFrame(box, title, xAxis, yAxis, opts = {}) {
  const { cellX, x0, y0, pW, pH } = box;
  const mx = (v) => x0 + pW * ((v - xAxis.lo) / (xAxis.hi - xAxis.lo || 1));
  const my = (v) => y0 + pH * ((yAxis.hi - v) / (yAxis.hi - yAxis.lo || 1));

  // Plot surface background & gridlines
  ctx.save();
  ctx.fillStyle = '#10161e';
  ctx.fillRect(x0, y0, pW, pH);

  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = '#1e2936';
  xAxis.ticks.forEach((tv) => {
    const px = mx(tv);
    if (px < x0 + 1 || px > x0 + pW - 1) return;
    ctx.beginPath(); ctx.moveTo(px, y0); ctx.lineTo(px, y0 + pH); ctx.stroke();
  });
  yAxis.ticks.forEach((tv) => {
    const py = my(tv);
    if (py < y0 + 1 || py > y0 + pH - 1) return;
    ctx.beginPath(); ctx.moveTo(x0, py); ctx.lineTo(x0 + pW, py); ctx.stroke();
  });
  ctx.setLineDash([]);

  // Emphasized zero reference lines when inside domain
  ctx.strokeStyle = '#31445a';
  ctx.lineWidth = 1.15;
  if (xAxis.lo < 0 && xAxis.hi > 0) {
    const zx = mx(0);
    ctx.beginPath(); ctx.moveTo(zx, y0); ctx.lineTo(zx, y0 + pH); ctx.stroke();
  }
  if (yAxis.lo < 0 && yAxis.hi > 0) {
    const zy = my(0);
    ctx.beginPath(); ctx.moveTo(x0, zy); ctx.lineTo(x0 + pW, zy); ctx.stroke();
  }

  // Academic 4-sided box spine
  ctx.strokeStyle = '#405369';
  ctx.lineWidth = 1.1;
  ctx.strokeRect(x0, y0, pW, pH);

  // Subplot header
  ctx.font = 'bold 13px "Microsoft YaHei", sans-serif';
  ctx.fillStyle = '#dce7f5';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.fillText(title, x0, y0 - 8);

  // Outward tick marks & formatted labels on Y axis
  ctx.font = '11.5px Consolas, "Microsoft YaHei", sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  let lastTickY = -Infinity;
  yAxis.ticks.forEach((tv) => {
    const py = my(tv);
    if (py < y0 - 0.5 || py > y0 + pH + 0.5) return;
    ctx.strokeStyle = '#607994';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0 - 4.5, py); ctx.lineTo(x0, py); ctx.stroke();
    if (Math.abs(py - lastTickY) >= 13) {
      ctx.fillStyle = '#a7bbd1';
      ctx.fillText(formatAxisTick(tv, yAxis.step, yAxis.decimals, opts.ySuffix || ''), x0 - 7, py);
      lastTickY = py;
    }
  });

  // Outward tick marks & non-overlapping labels on X axis
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  let lastRight = -Infinity;
  xAxis.ticks.forEach((tv) => {
    const px = mx(tv);
    if (px < x0 - 0.5 || px > x0 + pW + 0.5) return;
    ctx.strokeStyle = '#607994';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(px, y0 + pH); ctx.lineTo(px, y0 + pH + 4.5); ctx.stroke();
    const label = formatAxisTick(tv, xAxis.step, xAxis.decimals, opts.xSuffix || '');
    const w = ctx.measureText(label).width;
    if (px - w / 2 > lastRight + 8) {
      const clampedX = Math.max(x0 + w / 2, Math.min(x0 + pW - w / 2, px));
      ctx.fillStyle = '#a7bbd1';
      ctx.fillText(label, clampedX, y0 + pH + 7);
      lastRight = clampedX + w / 2;
    }
  });

  // X-axis label
  if (opts.xLabel) {
    ctx.font = '12px "Microsoft YaHei", Consolas, sans-serif';
    ctx.fillStyle = '#97acc2';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(opts.xLabel, x0 + pW / 2, y0 + pH + 24);
  }

  // Rotated Y-axis label
  if (opts.yLabel) {
    ctx.save();
    ctx.translate(cellX + 15, y0 + pH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.font = '12px "Microsoft YaHei", Consolas, sans-serif';
    ctx.fillStyle = '#97acc2';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(opts.yLabel, 0, 0);
    ctx.restore();
  }
  ctx.restore();

  return { mx, my };
}

function drawCompare(result, width, height) {
  const { title, series, isSweepOnly } = getPolarSeriesInfo();
  if (!series.length) return;

  ctx.save();
  ctx.font = 'bold 15px "Microsoft YaHei", sans-serif';
  ctx.fillStyle = '#eaf1fb';
  ctx.fillText(title, 14, 22);
  ctx.restore();

  const visibleSeries = series.filter((s) => !state.polarHidden.has(s._index));
  if (!visibleSeries.length) {
    ctx.save();
    ctx.font = '14px "Microsoft YaHei", sans-serif';
    ctx.fillStyle = '#8ea2b8';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('未选择任何显示曲线，请点击上方筛选栏中的曲线恢复显示', width / 2, height / 2);
    ctx.restore();
    return;
  }

  const bar = el('polarSeriesBar');
  const legendH = (bar && !bar.hidden)
    ? 28
    : drawLegendStrip(
        visibleSeries.map((s) => ({
          label: s.label, color: s.color, dashed: s.dashed, markerOnly: s.markerOnly, shape: s._shape,
        })),
        width,
        44
      );

  const topOffset = 6 + legendH;
  const hasAft = visibleSeries.some((s) => (s.points || []).some((p) => Number.isFinite(p.aft_CL)));
  const hasCM = visibleSeries.some((s) => (s.points || []).some((p) => Number.isFinite(p.CM_y)));
  const hasCD = visibleSeries.some((s) => (s.points || []).some((p) => Number.isFinite(p.CDi) || Number.isFinite(p.CD_pressure)));

  const panels = [
    { kind: 'alpha_y', key: 'CL', title: '升力曲线  CL vs α', yLabel: 'CL', xLabel: '迎角 α (°)' },
    ...(hasCD ? [{ kind: 'cd_compare', title: '阻力曲线  CD vs α', xLabel: '迎角 α (°)' }] : []),
    ...(hasCD ? [{ kind: 'cl_cd', title: '升阻极曲线  CL - CD', yLabel: 'CL' }] : []),
    ...(hasAft
      ? [{ kind: 'alpha_y', key: 'aft_CL', title: '后翼升力  aft_CL vs α', yLabel: 'aft_CL', xLabel: '迎角 α (°)' }]
      : hasCM ? [{ kind: 'alpha_y', key: 'CM_y', title: '俯仰力矩  CM_y vs α', yLabel: 'CM_y', xLabel: '迎角 α (°)' }] : []),
  ];

  const cols = panels.length >= 2 && width >= 680 ? 2 : 1;
  const numRows = Math.ceil(panels.length / cols);
  const cellW = width / cols;
  const cellH = Math.max(155, (height - topOffset - 6) / numRows);
  const selectedAlpha = (isSweepOnly && state.batch?.polar?.[+el('point').value])
    ? Number(state.batch.polar[+el('point').value].alpha)
    : null;

  const dragMetricLabel = (items) => {
    let usesCDi = false, usesCDp = false;
    items.forEach((s) => {
      const hasCdi = (s.points || []).some((p) => Number.isFinite(p.CDi));
      const hasCdp = (s.points || []).some((p) => Number.isFinite(p.CD_pressure));
      if (hasCdi) usesCDi = true;
      else if (hasCdp) usesCDp = true;
    });
    if (usesCDi && usesCDp) return 'CD (CDi / CDp)';
    return usesCDi ? 'Trefftz CDi' : 'CD_pressure';
  };

  ctx.save();
  panels.forEach((panel, idx) => {
    const col = idx % cols, row = Math.floor(idx / cols);
    const cellX = col * cellW;
    const cellY = topOffset + row * cellH;
    const padTop = 26, padRight = 18, padBottom = 42;
    const pH = Math.max(58, cellH - padTop - padBottom);
    const roughW = Math.max(90, cellW - 84 - padRight);
    const targetX = Math.max(4, Math.min(7, Math.floor(roughW / 64)));
    const targetY = Math.max(4, Math.min(6, Math.floor(pH / 34)));

    if (panel.kind === 'cl_cd') {
      const xVals = [], yVals = [];
      visibleSeries.forEach((s) => (s.points || []).forEach((p) => {
        const cd = Number.isFinite(p.CDi) ? p.CDi : p.CD_pressure;
        if (Number.isFinite(cd) && Number.isFinite(p.CL)) { xVals.push(cd); yVals.push(p.CL); }
      }));
      if (!xVals.length) return;
      const xAxis = computeAcademicAxis(Math.min(...xVals), Math.max(...xVals), Math.min(targetX, 5));
      const yAxis = computeAcademicAxis(Math.min(...yVals), Math.max(...yVals), targetY);
      ctx.font = '11.5px Consolas, "Microsoft YaHei", sans-serif';
      const maxTickW = yAxis.ticks.reduce((m, tv) => Math.max(m, ctx.measureText(formatAxisTick(tv, yAxis.step, yAxis.decimals)).width), 28);
      const padLeft = Math.max(68, Math.min(98, Math.ceil(maxTickW) + 38));
      const pW = Math.max(90, cellW - padLeft - padRight);
      const box = { cellX, x0: cellX + padLeft, y0: cellY + padTop, pW, pH };
      const xTitle = dragMetricLabel(visibleSeries);
      const { mx, my } = drawAcademicSubplotFrame(box, panel.title, xAxis, yAxis, { xLabel: xTitle, yLabel: 'CL' });

      const placedBoxes = [];
      const tryPlaceTag = (text, px, py, color) => {
        ctx.font = '11px Consolas, "Microsoft YaHei", sans-serif';
        const w = ctx.measureText(text).width;
        const tx = Math.max(box.x0 + 3, Math.min(box.x0 + pW - w - 3, px + 6));
        const ty = Math.max(box.y0 + 12, Math.min(box.y0 + pH - 4, py - 5));
        const b = { x1: tx - 2, y1: ty - 11, x2: tx + w + 2, y2: ty + 2 };
        if (placedBoxes.some((q) => !(b.x2 < q.x1 || b.x1 > q.x2 || b.y2 < q.y1 || b.y1 > q.y2))) return;
        placedBoxes.push(b);
        ctx.fillStyle = color;
        ctx.fillText(text, tx, ty);
      };

      ctx.save();
      ctx.beginPath(); ctx.rect(box.x0, box.y0, box.pW, box.pH); ctx.clip();
      visibleSeries.forEach((s) => {
        const pts = (s.points || []).map((p) => ({
          alpha: p.alpha, cd: Number.isFinite(p.CDi) ? p.CDi : p.CD_pressure, cl: p.CL, tag: p.tag, resolved: p.resolved,
        })).filter((p) => Number.isFinite(p.cd) && Number.isFinite(p.cl));
        if (!pts.length) return;
        const color = s.color || '#5cc8f2';
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2.0;
        if (s.dashed) ctx.setLineDash([5, 4]);
        if (!s.markerOnly && pts.length > 1) {
          ctx.beginPath();
          pts.forEach((p, i) => {
            if (i === 0) ctx.moveTo(mx(p.cd), my(p.cl));
            else ctx.lineTo(mx(p.cd), my(p.cl));
          });
          ctx.stroke();
        }
        ctx.setLineDash([]);
        const r = pts.length > 14 ? 2.8 : 3.4;
        pts.forEach((p) => {
          const px = mx(p.cd), py = my(p.cl);
          ctx.fillStyle = (p.resolved === false) ? '#f0ac59' : color;
          drawMarkerShape(ctx, s._shape, px, py, r);
          ctx.fill();
          ctx.strokeStyle = '#0d1116';
          ctx.lineWidth = 0.9;
          ctx.stroke();
          if (selectedAlpha !== null && Number.isFinite(p.alpha) && Math.abs(Number(p.alpha) - selectedAlpha) < 1e-6) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI); ctx.stroke();
          }
          if (p.tag) tryPlaceTag(p.tag, px, py, '#dce6f2');
        });
      });
      ctx.restore();
      return;
    }

    // Build curve traces for alpha-based panels
    let traces = [];
    if (panel.kind === 'cd_compare') {
      const singleBoth = visibleSeries.length === 1
        && (visibleSeries[0].points || []).some((p) => Number.isFinite(p.CDi))
        && (visibleSeries[0].points || []).some((p) => Number.isFinite(p.CD_pressure));
      if (singleBoth) {
        const s0 = visibleSeries[0];
        traces = [
          { label: 'Trefftz CDi', color: '#5cc8f2', dashed: false, markerOnly: false, shape: 'circle', key: 'CDi', points: s0.points },
          { label: 'CD_pressure', color: '#67d996', dashed: true, markerOnly: false, shape: 'square', key: 'CD_pressure', points: s0.points },
        ];
      } else {
        traces = visibleSeries.map((s) => ({
          ...s,
          shape: s._shape,
          key: (s.points || []).some((p) => Number.isFinite(p.CDi)) ? 'CDi' : 'CD_pressure',
        }));
      }
    } else {
      traces = visibleSeries.map((s) => ({ ...s, shape: s._shape, key: panel.key }));
    }

    const xVals = [], yVals = [];
    traces.forEach((tr) => (tr.points || []).forEach((p) => {
      if (Number.isFinite(p.alpha) && Number.isFinite(p[tr.key])) {
        xVals.push(p.alpha);
        yVals.push(p[tr.key]);
      }
    }));
    if (!xVals.length || !yVals.length) return;

    const xAxis = computeAcademicAxis(Math.min(...xVals), Math.max(...xVals), targetX, { isAngle: true });
    const yAxis = computeAcademicAxis(Math.min(...yVals), Math.max(...yVals), targetY);
    ctx.font = '11.5px Consolas, "Microsoft YaHei", sans-serif';
    const maxTickW = yAxis.ticks.reduce((m, tv) => Math.max(m, ctx.measureText(formatAxisTick(tv, yAxis.step, yAxis.decimals)).width), 28);
    const padLeft = Math.max(66, Math.min(96, Math.ceil(maxTickW) + 34));
    const pW = Math.max(90, cellW - padLeft - padRight);
    const box = { cellX, x0: cellX + padLeft, y0: cellY + padTop, pW, pH };
    const yTitle = panel.kind === 'cd_compare'
      ? (traces.length === 2 && traces[0].key === 'CDi' && traces[1].key === 'CD_pressure' ? 'CDi / CD_pressure' : dragMetricLabel(visibleSeries))
      : panel.yLabel;
    const { mx, my } = drawAcademicSubplotFrame(box, panel.title, xAxis, yAxis, {
      xLabel: panel.xLabel, yLabel: yTitle, xSuffix: '°',
    });

    ctx.save();
    ctx.beginPath(); ctx.rect(box.x0, box.y0, box.pW, box.pH); ctx.clip();
    traces.forEach((tr) => {
      const pts = (tr.points || []).filter((p) => Number.isFinite(p.alpha) && Number.isFinite(p[tr.key]));
      if (!pts.length) return;
      const color = tr.color || '#5cc8f2';
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2.0;
      if (tr.dashed) ctx.setLineDash([5, 4]);
      if (!tr.markerOnly && pts.length > 1) {
        ctx.beginPath();
        pts.forEach((p, i) => {
          if (i === 0) ctx.moveTo(mx(p.alpha), my(p[tr.key]));
          else ctx.lineTo(mx(p.alpha), my(p[tr.key]));
        });
        ctx.stroke();
      }
      ctx.setLineDash([]);
      const r = pts.length > 14 ? 2.8 : 3.4;
      pts.forEach((p) => {
        const px = mx(p.alpha), py = my(p[tr.key]);
        ctx.fillStyle = (p.resolved === false) ? '#f0ac59' : color;
        drawMarkerShape(ctx, tr.shape, px, py, r);
        ctx.fill();
        ctx.strokeStyle = '#0d1116';
        ctx.lineWidth = 0.9;
        ctx.stroke();
        if (selectedAlpha !== null && Math.abs(Number(p.alpha) - selectedAlpha) < 1e-6) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.6;
          ctx.beginPath(); ctx.arc(px, py, 7, 0, 2 * Math.PI); ctx.stroke();
        }
      });
    });

    // Inline mini legend inside CD subplot when single sweep splits CDi + CD_pressure
    if (panel.kind === 'cd_compare' && traces.length === 2 && traces[0].key === 'CDi' && traces[1].key === 'CD_pressure' && visibleSeries.length === 1) {
      let lx = box.x0 + 10;
      const ly = box.y0 + 14;
      ctx.font = '11px Consolas, "Microsoft YaHei", sans-serif';
      traces.forEach((tr) => {
        ctx.strokeStyle = tr.color;
        ctx.fillStyle = tr.color;
        ctx.lineWidth = 2;
        ctx.setLineDash(tr.dashed ? [4, 3] : []);
        ctx.beginPath(); ctx.moveTo(lx, ly - 3); ctx.lineTo(lx + 16, ly - 3); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#cfdceb';
        ctx.fillText(tr.label, lx + 20, ly);
        lx += ctx.measureText(tr.label).width + 32;
      });
    }
    ctx.restore();
  });
  ctx.restore();
}

function drawPolar(rows, width, height) {
  if (!rows || !rows.length) return;
  drawCompare(state.rawResult, width, height);
}

function drawTapsOverlay(target, tapXyz, tapVals, width, height, bounds, signed, opts) {
  if (!tapXyz || !tapVals || !tapXyz.length) return;
  const o = opts || {};
  const center = viewFit.center;
  const radius = viewFit.radius;
  const scale = 0.46 * Math.min(width, height) / radius * cam.zoom;
  const dpr = window.devicePixelRatio || 1;
  const panScale = o.panScale !== undefined ? o.panScale : 1;
  const px = cam.panX * dpr * panScale;
  const py = cam.panY * dpr * panScale;
  const pts = [];
  for (let idx = 0; idx < tapXyz.length; idx += 1) {
    const p = tapXyz[idx];
    const v = tapVals[idx];
    const pr = viewMatrix([p[0] - center[0], p[1] - center[1], p[2] - center[2]], cam);
    pts.push({ sx: width / 2 + px + pr.sx * scale, sy: height / 2 + py + pr.sy * scale, depth: pr.depth, v });
    if (o.mirror && Math.abs(p[1]) > 1e-4) {
      const pm = viewMatrix([p[0] - center[0], -p[1] - center[1], p[2] - center[2]], cam);
      pts.push({ sx: width / 2 + px + pm.sx * scale, sy: height / 2 + py + pm.sy * scale, depth: pm.depth, v });
    }
  }
  pts.sort((a, b) => b.depth - a.depth);
  target.save();
  for (const pt of pts) {
    if (!Number.isFinite(pt.v)) continue;
    target.fillStyle = signed
      ? signedDivergingColor(pt.v, bounds.hi, 0.96)
      : cpColor(pt.v, bounds.lo, bounds.hi, 0.96);
    target.beginPath();
    target.arc(pt.sx, pt.sy, 3.6, 0, Math.PI * 2);
    target.fill();
    target.strokeStyle = 'rgba(0,0,0,0.65)';
    target.lineWidth = 0.8;
    target.stroke();
  }
  target.restore();
}

function drawIntegralCard(target, x, y, w, h, title, lines, accent) {
  target.save();
  target.fillStyle = 'rgba(13, 19, 28, 0.86)';
  target.strokeStyle = accent || '#38506b';
  target.lineWidth = 1.2;
  target.fillRect(x, y, w, h);
  target.strokeRect(x, y, w, h);
  target.font = '600 12px "Microsoft YaHei", sans-serif';
  target.fillStyle = '#dce8f7';
  target.fillText(title, x + 12, y + 22);
  target.font = '11.5px Consolas, "Microsoft YaHei", sans-serif';
  target.fillStyle = '#b4c6db';
  lines.forEach((ln, idx) => target.fillText(ln, x + 12, y + 42 + idx * 17));
  target.restore();
}

function drawQuadCompare(scene, width, height) {
  window.DPanelQuad.drawQuadCompare(ctx, {
    computeArrayBounds,
    renderScene,
    drawTapsOverlay,
    drawIntegralCard,
    drawAxes,
    isFullRange: () => Boolean(state.cpFullRange),
    el,
  }, scene, width, height);
}

function draw() {
  syncCanvasSize();
  const ratio = window.devicePixelRatio || 1;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  const width = view.width / ratio, height = view.height / ratio;
  ctx.fillStyle = '#0d1116';
  ctx.fillRect(0, 0, width, height);
  const errLeg = el('errorLegend');
  const mainLeg = el('legend');
  if (errLeg) errLeg.classList.add('hidden');
  if (mainLeg) mainLeg.classList.remove('quad-physical');
  if (state.tab === 'result' && state.resultViewMode === 'convergence' && state.rawResult?.convergence) {
    el('viewEmpty').style.display = 'none';
    el('legend').classList.add('hidden');
    drawConvergence(state.rawResult.convergence, state.rawResult.spanload_compare, width, height);
    return;
  }
  if (state.tab === 'result' && state.resultViewMode === 'compare' && (state.rawResult?.reference_polars || state.batch)) {
    el('viewEmpty').style.display = 'none';
    el('legend').classList.add('hidden');
    drawCompare(state.rawResult, width, height);
    return;
  }
  if (state.tab === 'result' && state.batch && state.resultViewMode === 'polar') {
    el('viewEmpty').style.display = 'none';
    el('legend').classList.add('hidden');
    drawPolar(state.batch.polar,width,height);
    return;
  }
  if (state.tab === 'result' && ['lift','drag'].includes(state.resultViewMode)) {
    const drawn = drawSpanwisePressure(state.resultViewMode, width, height, state.result, ctx);
    el('viewEmpty').style.display = drawn ? 'none' : 'flex';
    if (!drawn) el('viewEmpty').textContent = '该求解结果没有可用的壁面 Cp 分布';
    el('legend').classList.add('hidden');
    return;
  }
  let scene = sceneGeometry();
  if (state.tab === 'mesh') {
    const inspected = inspectedMeshes.get(el('inspectMeshChoice').value);
    scene = inspected ? {
      vertices: inspected.coordinates, faces: inspected.faces, mode: 'mesh',
      mirror: false, half_model: true, fitFacesOnly: true, inspectionGeometry: inspected.geometry,
    } : sceneMesh();
  }
  if (state.tab === 'result') scene = sceneField();
  el('viewEmpty').style.display = scene ? 'none' : 'flex';
  if (!scene) {
    el('viewEmpty').textContent = state.tab === 'mesh' ? '点击「生成网格」'
      : (state.tab === 'result' ? '该求解结果没有可用的壁面 Cp 分布' : '先点「生成几何」');
    drawAxes(width, height);
    return;
  }
  const key = scene.inspectionGeometry ? 'inspection|' + scene.inspectionGeometry :
    state.tab + '|' + (state.jobId || state.build?.job || '') + '|' + scene.mode + '|' + scene.vertices.length + '|' + (scene.mirror ? 'full' : 'half');
  if (viewFit.key !== key) { fitScene(scene); viewFit.key = key; }
  if (scene.mode === 'quad_compare') {
    drawQuadCompare(scene, width, height);
    return;
  }
  renderScene(scene, width, height);
  drawAxes(width, height);
  el('legend').classList.toggle('hidden', !(scene.mode === 'cp'));
}

function renderScene(scene, width, height, targetOptions) {
  const options = targetOptions || {};
  const target = options.context || ctx;
  const camera = options.camera || cam;
  const center = options.center || viewFit.center;
  const radius = options.radius || viewFit.radius;
  const project = (point) => viewMatrix([point[0] - center[0], point[1] - center[1], point[2] - center[2]], camera);
  const vertices = scene.vertices;
  const count = vertices.length;
  const projected = new Array(count);
  for (let i = 0; i < count; i += 1) projected[i] = project(vertices[i]);
  const scale = 0.46 * Math.min(width, height) / radius * camera.zoom;

  const faces = [];
  const push = (vertices2, faces2, offset, mirror) => {
    for (let f = 0; f < faces2.length; f += 1) {
      const face = faces2[f];
      const a = vertices2[face[0]], b = vertices2[face[1]], c = vertices2[face[2]];
      const n = normalOf(a, b, c);
      if (mirror) n[1] = -n[1];
      const depth = (projected[offset + face[0]].depth + projected[offset + face[1]].depth + projected[offset + face[2]].depth) / 3;
      faces.push({ face: face, offset: offset, depth: depth, normal: n, index: f, isWake: false });
    }
  };
  const pushWake = (vertices2, wake2, offset, mirror) => {
    if (!Array.isArray(wake2) || !wake2.length) return;
    const norms = wake2.map((wf) => {
      const n = normalOf(vertices2[wf[0]], vertices2[wf[1]], vertices2[wf[2]]);
      if (mirror) n[1] = -n[1];
      return n;
    });
    for (let f = 0; f < wake2.length; f += 1) {
      const wf = wake2[f];
      let depth = 0;
      for (let k = 0; k < wf.length; k += 1) depth += projected[offset + wf[k]].depth;
      depth /= Math.max(wf.length, 1);
      // Detect shared diagonal edge between consecutive coplanar quad-split triangle pairs.
      let skipEdge = -1;
      const mate = f ^ 1;
      if (wf.length === 3 && mate < wake2.length && wake2[mate].length === 3) {
        const nm = norms[f], nm2 = norms[mate];
        const dot = Math.abs(nm[0] * nm2[0] + nm[1] * nm2[1] + nm[2] * nm2[2]);
        if (dot > 0.992) {
          const other = wake2[mate];
          for (let e = 0; e < 3; e += 1) {
            const u = wf[e], v = wf[(e + 1) % 3];
            if (other.includes(u) && other.includes(v)) { skipEdge = e; break; }
          }
        }
      }
      faces.push({ face: wf, offset: offset, depth: depth, normal: norms[f], index: f, isWake: true, skipEdge: skipEdge });
    }
  };
  const pushStrands = (strands, mirror) => {
    if (!Array.isArray(strands) || !strands.length) return;
    for (let s = 0; s < strands.length; s += 1) {
      const pts = strands[s]?.points;
      if (!Array.isArray(pts) || pts.length < 2) continue;
      const denom = Math.max(pts.length - 1, 1);
      for (let k = 0; k < pts.length - 1; k += 1) {
        const aRaw = pts[k], bRaw = pts[k + 1];
        const pa = project(mirror ? [aRaw[0], -aRaw[1], aRaw[2]] : aRaw);
        const pb = project(mirror ? [bRaw[0], -bRaw[1], bRaw[2]] : bRaw);
        faces.push({
          isStrand: true,
          p0: pa,
          p1: pb,
          depth: 0.5 * (pa.depth + pb.depth),
          frac: k / denom,
        });
      }
    }
  };
  push(vertices, scene.faces, 0, false);
  pushWake(vertices, scene.wake, 0, false);
  pushStrands(scene.wakeStrands, false);
  let mirrored = null;
  if (scene.mirror) {
    mirrored = vertices.map((p) => [p[0], -p[1], p[2]]);
    const offset = count;
    for (let i = 0; i < count; i += 1) projected.push(project(mirrored[i]));
    push(mirrored, scene.faces, offset, true);
    pushWake(mirrored, scene.wake, offset, true);
    pushStrands(scene.wakeStrands, true);
  }
  faces.sort((a, b) => b.depth - a.depth);

  let cpLo = 0, cpHi = 1;
  if (scene.cp) {
    const bounds = options.boundsOverride || computeCpBounds(scene.cp, scene.faces.length, !!scene.sensitivity, !!state.cpFullRange);
    cpLo = bounds.lo;
    cpHi = bounds.hi;
    if (!options.skipLegend) {
      el('legend').classList.toggle('signed', !!scene.sensitivity);
      el('cpMax').textContent = cpLo.toPrecision(5);
      el('cpMin').textContent = cpHi.toPrecision(5);
      const headLabel = window.DPanelQuad?.resolveDatasetBundle(state.result, state.headInput)?.headLabel || 'RANS 头';
      const keyLabelMap = {
        cp_surrogate: 'DPanel 代理 (F̂p) Cp',
        cp_delta: 'ΔCp (' + headLabel + ')',
        cp_err_head: 'Cp 误差 (' + headLabel + ' − 真值)',
        cp_rans_head: headLabel + ' 预测 Cp',
        cp_rans_true: 'RANS 真值 Cp',
        cf_head: headLabel + ' |Cf|',
        cf_true: 'RANS 真值 |Cf|',
      };
      el('legend').querySelector('.legend-note').textContent = scene.sensitivity
        ? (state.resultViewMode === 'dCL_dn' ? '∂CL/∂n · m⁻¹'
          : state.resultViewMode === 'dCD_dn' ? '∂CD/∂n · m⁻¹'
          : (keyLabelMap[scene.fieldKey] || '差分'))
        : (keyLabelMap[scene.fieldKey] || ('壁面 Cp · α ' + state.result.alpha + '°')) +
          (bounds.clipped
            ? ' · 2%–99.5%（极值 ' + bounds.rawLo.toFixed(2) + '..' + bounds.rawHi.toFixed(2) + '）'
            : (state.cpFullRange ? ' · 全范围' : '')) +
          (scene.refined?.some?.(Boolean) || scene.refinedWake?.some?.(Boolean) ? ' · 洋红线：加密区' : '');
    }
  }

  const dpr = window.devicePixelRatio || 1;
  const panScale = options.panScale !== undefined ? options.panScale : 1;
  const panOffX = cam.panX * dpr * panScale;
  const panOffY = cam.panY * dpr * panScale;
  const toScreen = (p) => [width / 2 + panOffX + p.sx * scale, height / 2 + panOffY + p.sy * scale];

  for (let i = 0; i < faces.length; i += 1) {
    const item = faces[i];
    if (item.isStrand) {
      const s0 = toScreen(item.p0), s1 = toScreen(item.p1);
      const alpha = (0.88 - 0.30 * item.frac).toFixed(3);
      target.save();
      target.lineCap = 'round';
      target.beginPath();
      target.moveTo(s0[0], s0[1]);
      target.lineTo(s1[0], s1[1]);
      target.strokeStyle = 'rgba(8, 15, 26, 0.65)';
      target.lineWidth = 2.6;
      target.stroke();
      target.strokeStyle = 'rgba(72, 220, 255, ' + alpha + ')';
      target.lineWidth = 1.45;
      target.stroke();
      target.restore();
      continue;
    }
    const pts = item.face.map((index) => toScreen(projected[item.offset + index]));
    if (item.isWake) {
      const isRef = Boolean(scene.refinedWake?.[item.index]);
      const isSoft = Boolean(scene.softWake?.[item.index]);
      target.beginPath();
      target.moveTo(pts[0][0], pts[0][1]);
      for (let k = 1; k < pts.length; k += 1) target.lineTo(pts[k][0], pts[k][1]);
      target.closePath();
      target.fillStyle = isSoft ? 'rgba(148, 163, 255, 0.06)' : 'rgba(72, 187, 255, 0.17)';
      target.fill();
      target.strokeStyle = isRef ? '#ed16a8' : (isSoft ? 'rgba(148, 163, 255, 0.22)' : 'rgba(96, 205, 255, 0.50)');
      target.lineWidth = isRef ? 1 : (isSoft ? 0.5 : 0.65);
      if (isRef || item.skipEdge < 0) {
        target.stroke();
      } else {
        target.beginPath();
        for (let e = 0; e < pts.length; e += 1) {
          if (e === item.skipEdge) continue;
          const pA = pts[e], pB = pts[(e + 1) % pts.length];
          target.moveTo(pA[0], pA[1]);
          target.lineTo(pB[0], pB[1]);
        }
        target.stroke();
      }
      continue;
    }
    target.beginPath();
    target.moveTo(pts[0][0], pts[0][1]);
    for (let k = 1; k < pts.length; k += 1) target.lineTo(pts[k][0], pts[k][1]);
    target.closePath();
    if (scene.mode === 'cp') {
      const scalar = scene.cp[item.index];
      if (scene.sensitivity) {
        const end = scalar < 0 ? [24,91,193] : [208,38,42];
        const t = Math.min(1, Math.sqrt(Math.abs(scalar / Math.max(cpHi, 1e-12))));
        target.fillStyle = 'rgb(' + end.map(v => Math.round(245+(v-245)*t)).join(',') + ')';
      } else target.fillStyle = cpColor(scalar, cpLo, cpHi, 0.95);
      target.fill();
      const refined = scene.refined?.[item.index];
      target.strokeStyle = refined ? '#ed16a8' : (scene.crispMeshEdges ? 'rgba(10,15,24,0.55)' : 'rgba(0,0,0,0.18)');
      target.lineWidth = refined ? 1 : (scene.crispMeshEdges ? 0.7 : 0.4);
      target.stroke();
    } else {
      const s = shade(item.normal);
      target.fillStyle = 'rgb(' + Math.round(238 * s) + ',' + Math.round(242 * s) + ',' + Math.round(248 * s) + ')';
      target.fill();
      target.strokeStyle = scene.crispMeshEdges ? 'rgba(35,48,68,0.55)' : 'rgba(120,135,155,0.35)';
      target.lineWidth = scene.crispMeshEdges ? 0.65 : 0.5;
      target.stroke();
    }
  }

  const selectedPart = state.parts[state.selected];
  if (!state.build?.design && state.tab === 'geom' && selectedPart && selectedPart.kind === 'wing' && state.sections) {
    const index = Math.min(state.sectionIndex, state.sections.chord.length - 1);
    const frames = sectionFrames(state.sections);
    const outline = sectionOutline3D(state.sections, frames, index, 64);
    const placed = (point) => toScreen(project(point.map((v, axis) => v + selectedPart.origin[axis])));
    const upper = outline.upper.map(placed);
    const lower = outline.lower.map(placed);
    target.save();
    target.beginPath();
    target.moveTo(upper[0][0], upper[0][1]);
    for (let i = 1; i < upper.length; i += 1) target.lineTo(upper[i][0], upper[i][1]);
    for (let i = lower.length - 1; i >= 0; i -= 1) target.lineTo(lower[i][0], lower[i][1]);
    target.closePath();
    target.fillStyle = 'rgba(38, 198, 235, 0.16)';
    target.fill();
    target.strokeStyle = '#4fdcff';
    target.lineWidth = 2.5;
    target.stroke();
    target.font = '11px sans-serif';
    target.lineWidth = 3;
    target.strokeStyle = 'rgba(7, 15, 22, 0.9)';
    target.strokeText('截面 ' + (index + 1), upper[0][0] + 6, upper[0][1] - 7);
    target.fillStyle = '#9aeaff';
    target.fillText('截面 ' + (index + 1), upper[0][0] + 6, upper[0][1] - 7);
    target.restore();
  }

  if (scene.trailingEdges && scene.trailingEdges.length && options.showTrailingEdges !== false) {
    for (const te of scene.trailingEdges) {
      if (!Array.isArray(te.points) || te.points.length < 2) continue;
      const isBridge = te.kind === 'root_bridge';
      const drawTePoly = (flipY) => {
        const pts = te.points.map((pt) => toScreen(project(flipY ? [pt[0], -pt[1], pt[2]] : pt)));
        target.save();
        target.lineJoin = 'round';
        target.lineCap = 'round';
        target.strokeStyle = 'rgba(8, 12, 18, 0.85)';
        target.lineWidth = 3.8;
        target.setLineDash([]);
        target.beginPath();
        target.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i += 1) target.lineTo(pts[i][0], pts[i][1]);
        target.stroke();

        target.strokeStyle = isBridge ? '#38bdf8' : '#ffb454';
        target.lineWidth = isBridge ? 1.9 : 2.2;
        if (isBridge) target.setLineDash([5, 3]);
        target.beginPath();
        target.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i += 1) target.lineTo(pts[i][0], pts[i][1]);
        target.stroke();
        target.restore();
      };
      drawTePoly(false);
      if (scene.mirror) drawTePoly(true);
    }
  }
  if (options.overlays !== false && state.tab !== 'result' && state.build && state.build.mesh_features) {
    const features = state.build.mesh_features.features || [];
    for (const feature of features) {
      const drawPolyline = (flipY) => {
        const points = feature.points.map((point) => toScreen(project(flipY ? [point[0], -point[1], point[2]] : point)));
        if (points.length < 2) return;
        target.save();
        target.strokeStyle = '#ffb454';
        target.lineWidth = 2;
        target.beginPath();
        target.moveTo(points[0][0], points[0][1]);
        for (let i = 1; i < points.length; i += 1) target.lineTo(points[i][0], points[i][1]);
        target.stroke();
        target.restore();
      };
      drawPolyline(false);
      if (scene.mirror) drawPolyline(true);
    }
  }
  if (options.overlays !== false) {
    if (!scene.inspectionGeometry) drawActuatorDisksOverlay(target, project, toScreen, !!scene.mirror);
  }
}

/* ---------------- results ---------------- */
function setResultRow(label, value, warn) {
  const table = el('resultTable');
  const tr = document.createElement('tr');
  if (warn) tr.className = 'warn';
  if (warn) {
    const cell = document.createElement('td');
    cell.colSpan = 2;
    cell.textContent = label ? label + ' ' + value : value;
    tr.appendChild(cell);
  } else {
    const a = document.createElement('td');
    a.textContent = label;
    const b = document.createElement('td');
    b.textContent = value;
    tr.appendChild(a);
    tr.appendChild(b);
  }
  table.appendChild(tr);
}

function openResult(result, opts) {
  const preserveView = Boolean(opts?.preserveDatasetView);
  const prevMode = state.resultViewMode;
  state.rawResult = result || null;
  state.polarHidden.clear();
  state.densityIndex = result?.density_rows?.length ? result.density_rows.length - 1 : 0;
  const densitySelect = el('densityPoint');
  densitySelect.replaceChildren();
  if (result?.density_rows?.length > 1) {
    result.density_rows.forEach((r, idx) => {
      const sz = r.size_label ? ' [' + r.size_label + ']' : '';
      const cnt = r.panels + '壁面' + (r.wake_panels ? '/' + r.wake_panels + '尾迹' : '面');
      densitySelect.add(new Option((r.tag || ('网格 ' + (idx + 1))) + sz + ' · ' + cnt, idx));
    });
    densitySelect.value = String(state.densityIndex);
  }

  const activeSource = (result?.density_rows?.length ? result.density_rows[state.densityIndex] : null) || result;
  const polarSource = activeSource?.polar ? { ...result, ...activeSource } : (result?.polar ? result : null);
  state.batch = polarSource;
  state.result = result ? { ...result, ...activeSource, field: activeSource?.field || result.field } : null;

  const select = el('point');
  select.replaceChildren();
  const dsCases = datasetGeomCases();
  if (state.batch) {
    state.batch.polar.forEach((r, i) => {
      const option = new Option(r.alpha + '°' + (r.error ? ' 失败' : r.resolved ? '' : ' ⚠'), i);
      option.disabled = !r.field;
      select.add(option);
    });
    const preferredIdx = state.batch.polar.findIndex((r) => r.field && Math.abs(Number(r.alpha) - Number(state.rawResult?.alpha ?? row.alpha)) < 1e-6);
    const firstIdx = preferredIdx >= 0 ? preferredIdx : state.batch.polar.findIndex((r) => r.field);
    if (firstIdx >= 0) selectPoint(firstIdx);
  } else if (dsCases.length) {
    const machSet = new Set(dsCases.map((c) => Number(c.mach).toFixed(3)));
    const reSet = new Set(dsCases.map((c) => Number(c.reynolds).toExponential(1)));
    const showMach = machSet.size > 1;
    const showRe = reSet.size > 1;
    const curName = state.result?.dataset_case?.case_info?.case_name;
    let curIdx = 0;
    dsCases.forEach((c, i) => {
      const opt = new Option(formatDatasetCaseOption(c, showMach, showRe), i);
      opt.title = c.case_name + ' | α=' + Number(c.alpha_deg).toFixed(2) + '° | M=' + Number(c.mach).toFixed(3) + ' | Re=' + Number(c.reynolds).toExponential(2);
      select.add(opt);
      if (c.case_name === curName) curIdx = i;
    });
    select.value = String(curIdx);
  }

  if (result?.convergence) {
    state.resultViewMode = el('resultViewMode').value = 'convergence';
  } else if (result?.dataset_case?.case_info?.preview_only) {
    state.resultViewMode = el('resultViewMode').value = result?.field?.cp_rans_true ? 'cp_rans_true' : 'cp';
  } else if (result?.active_track === 'track2') {
    state.resultViewMode = el('resultViewMode').value = 'cp';
  } else if (preserveView && result?.dataset_case && prevMode && el('resultViewMode').querySelector('[value="' + prevMode + '"]')) {
    state.resultViewMode = el('resultViewMode').value = prevMode;
  } else if (result?.dataset_case?.case_info?.live_fixed || (result?.field?.cp_rans_head && result?.dataset_case)) {
    state.resultViewMode = el('resultViewMode').value = 'quad_cp';
  } else if (result?.reference_polars) {
    state.resultViewMode = el('resultViewMode').value = 'compare';
  } else if (state.batch) {
    state.resultViewMode = el('resultViewMode').value = 'polar';
  } else {
    state.resultViewMode = el('resultViewMode').value = 'cp';
  }
  syncTrackSwitch();
  syncHeadInputSwitch();
}

function selectDensity(idx) {
  const rows = state.rawResult?.density_rows;
  if (!rows || !rows[idx]) return;
  state.densityIndex = idx;
  el('densityPoint').value = String(idx);
  const row = rows[idx];
  if (row.polar) {
    state.batch = { ...state.rawResult, ...row };
    const select = el('point');
    select.replaceChildren();
    state.batch.polar.forEach((r, i) => {
      const option = new Option(r.alpha + '°' + (r.error ? ' 失败' : r.resolved ? '' : ' ⚠'), i);
      option.disabled = !r.field;
      select.add(option);
    });
    const preferredIdx = state.batch.polar.findIndex((r) => r.field && Math.abs(Number(r.alpha) - Number(state.rawResult?.alpha ?? row.alpha)) < 1e-6);
    const firstIdx = preferredIdx >= 0 ? preferredIdx : state.batch.polar.findIndex((r) => r.field);
    if (firstIdx >= 0) selectPoint(firstIdx);
  } else {
    state.result = {
      ...state.rawResult,
      ...row,
      CD: row.CD_pressure ?? state.rawResult.CD,
      CM: row.CM_y ?? state.rawResult.CM,
      converged: row.converged ?? row.resolved ?? state.rawResult.converged,
      engineering_converged: row.engineering_converged ?? row.resolved ?? state.rawResult.engineering_converged,
      field: row.field || state.rawResult.field,
    };
  }
}
el('densityPoint').onchange = () => {
  selectDensity(+el('densityPoint').value);
  renderResult();
  updateHint();
  draw();
};

function selectPoint(i) {
  const batch = state.batch, row = batch.polar[i];
  el('point').value = i;
  const field = row.field.faces ? row.field : {...row.field, faces:batch.wall.faces,
    vertices:batch.wall.vertices.concat(row.field.wake_vertices)};
  state.result = {...batch, ...row, field, CD:row.CD_pressure, CDi:row.CDi, CM:row.CM_y,
    seconds: row.seconds ?? batch.seconds,
    converged: row.converged ?? row.resolved ?? batch.converged,
    engineering_converged: row.engineering_converged ?? row.resolved ?? batch.engineering_converged,
    mode:batch.mode === 'fixed_polar' ? 'fixed' : 'free'};
}
async function selectDatasetCase(item) {
  if (!item || state.busy) return;
  const curName = state.result?.dataset_case?.case_info?.case_name;
  const prevGeom = state.result?.dataset_case?.case_info?.geom_name;
  if (item.case_name === curName) return;
  const benchId = state.build?.design?.name || el('benchmarkName').value;
  if (!benchId || !benchId.startsWith('dataset:')) return;
  const prevCam = { ...cam };
  const prevFit = { ...viewFit };
  setBusy(true);
  try {
    const payload = { id: benchId, case_name: item.case_name, mode: isMeshPreview() ? 'preview_v4' : 'full' };
    if (state.activeTrack) payload.track = state.activeTrack;
    if (item.fold !== null && item.fold !== undefined) payload.fold = item.fold;
    if (item.geom_name) payload.geom_name = item.geom_name;
    const data = await api('/api/benchmark', payload);
    applyRunRecord(data, { preserveDatasetView: true });
    const nextGeom = data.result?.dataset_case?.case_info?.geom_name;
    if (prevGeom && nextGeom === prevGeom && prevFit.radius) {
      Object.assign(cam, prevCam);
      viewFit.center = prevFit.center;
      viewFit.radius = prevFit.radius;
    }
    el('runHistory').value = '';
    draw();
    logLine('已切换迎角：' + item.case_name + ' (α=' + Number(item.alpha_deg).toFixed(2) + '°, M=' + Number(item.mach).toFixed(3) + ')');
  } catch (error) {
    logLine('[错误] ' + error.message);
    const dsCases = datasetGeomCases();
    const restoreIdx = dsCases.findIndex((c) => c.case_name === curName);
    if (restoreIdx >= 0) el('point').value = String(restoreIdx);
  } finally {
    setBusy(false);
  }
}

el('point').onchange = () => {
  if (state.batch) {
    selectPoint(+el('point').value);
    renderResult();
    updateHint();
    draw();
  } else {
    const dsCases = datasetGeomCases();
    const item = dsCases[+el('point').value];
    if (item) selectDatasetCase(item);
  }
};

const columns = ['alpha','CL','CDi','CD_pressure','CM_y','resolved'];
el('csv').onclick = () => {
  const keys = [...columns, 'status', 'error'];
  const lines = state.batch.polar.map(r => keys.map(k => {
    const value = String(r[k] ?? '');
    return /[",\r\n]/.test(value) ? '"' + value.replaceAll('"', '""') + '"' : value;
  }).join(','));
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([[keys.join(','), ...lines].join('\r\n')], {type:'text/csv'}));
  link.download = 'polar.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

function showAngle(i) {
  el('point').value = i;
  if (state.resultViewMode === 'polar') state.resultViewMode = el('resultViewMode').value = 'cp';
  if (state.tab !== 'result') document.querySelector('[data-tab="result"]').click();
  el('point').onchange();
}

function renderResult() {
  solveControls();
  if (!state.result) { state.batch = null; state.rawResult = null; }
  const rawRes = state.rawResult || state.result;
  const convOpt = el('resultViewMode').querySelector('[value="convergence"]');
  const cmpOpt = el('resultViewMode').querySelector('[value="compare"]');
  const hasConv = Boolean(rawRes?.convergence);
  const hasCmp = Boolean(rawRes?.reference_polars || state.batch);
  convOpt.disabled = convOpt.hidden = !hasConv;
  cmpOpt.disabled = cmpOpt.hidden = !hasCmp;
  renderPolarSeriesBar();

  const convTable = el('convergenceTable');
  const convPts = rawRes?.density_rows || rawRes?.convergence?.series?.[0]?.points || null;
  convTable.hidden = !(convPts && convPts.length > 0 && rawRes?.convergence);
  convTable.replaceChildren();
  if (!convTable.hidden) {
    const useEff = convPts.some((p) => Number.isFinite(p.span_efficiency));
    const head = convTable.createTHead().insertRow();
    const cols = ['网格挡位', '网格大小', '面数 (壁面/尾迹)', 'CL', 'CDi', useEff ? '展向效率 e' : 'CDp', '偏差/耗时'];
    cols.forEach((c) => { head.insertCell().textContent = c; });
    const body = convTable.createTBody();
    convPts.forEach((p, idx) => {
      const tr = body.insertRow();
      const clickable = Boolean(rawRes?.density_rows?.[idx]);
      if (clickable) {
        tr.classList.toggle('active', idx === state.densityIndex);
        tr.onclick = () => {
          selectDensity(idx);
          if (state.rawResult?.density_rows?.[idx]?.field && state.resultViewMode === 'convergence') {
            state.resultViewMode = el('resultViewMode').value = 'cp';
          }
          renderResult();
          updateHint();
          draw();
        };
      }
      tr.insertCell().textContent = p.tag || '-';
      tr.insertCell().textContent = p.size_label || p.grid_label || '-';
      tr.insertCell().textContent = (p.panels ?? '-') + (p.wake_panels ? ' / ' + p.wake_panels : ' 面');
      tr.insertCell().textContent = Number.isFinite(p.CL) ? p.CL.toFixed(4) : '·';
      tr.insertCell().textContent = Number.isFinite(p.CDi) ? p.CDi.toFixed(5) : '·';
      tr.insertCell().textContent = useEff
        ? (Number.isFinite(p.span_efficiency) ? p.span_efficiency.toFixed(4) : '·')
        : (Number.isFinite(p.CD_pressure) ? p.CD_pressure.toFixed(5) : '·');
      let errNote = '';
      if (Number.isFinite(p.CL_err_pct)) errNote = `CL ${p.CL_err_pct >= 0 ? '+' : ''}${p.CL_err_pct.toFixed(2)}%`;
      else if (Number.isFinite(p.e_err_pct)) errNote = `e ${p.e_err_pct >= 0 ? '+' : ''}${p.e_err_pct.toFixed(2)}%`;
      else if (Number.isFinite(p.CDp_vs_check_pct)) errNote = `CDp ${p.CDp_vs_check_pct >= 0 ? '+' : ''}${p.CDp_vs_check_pct.toFixed(1)}%`;
      else if (Number.isFinite(p.CDi_vs_check_pct)) errNote = `CDi ${p.CDi_vs_check_pct >= 0 ? '+' : ''}${p.CDi_vs_check_pct.toFixed(2)}%`;
      else if (Number.isFinite(p.CDi_vs_finest_pct)) errNote = `ΔCDi ${p.CDi_vs_finest_pct >= 0 ? '+' : ''}${p.CDi_vs_finest_pct.toFixed(2)}%`;
      else if (Number.isFinite(p.error_CL)) errNote = `ΔCL ${p.error_CL.toFixed(4)}`;
      const rowDev = p.device_label || resolveDeviceLabel(state.result);
      const secNote = Number.isFinite(p.seconds) && p.seconds > 0 ? formatDurationWithDevice(p.seconds, rowDev) : '';
      const note = errNote && secNote ? `${errNote} · ${secNote}` : (errNote || secNote || '-');
      tr.insertCell().textContent = note;
    });
  }

  const grid = el('polarTable'), polar = el('resultViewMode').querySelector('[value="polar"]');
  grid.hidden = el('csv').hidden = polar.disabled = polar.hidden = !state.batch;
  grid.replaceChildren();
  const strip = el('angleStrip');
  const dsCases = datasetGeomCases();
  strip.hidden = !state.batch && !dsCases.length;
  strip.replaceChildren();
  if (state.batch) {
    strip.append('切换迎角');
    const header = grid.createTHead().insertRow();
    for (const label of ['α °','CL','CDi','CDp','CM_y','状态']) header.insertCell().textContent = label;
    const body = grid.createTBody();
    state.batch.polar.forEach((r,i) => {
      const tr = body.insertRow();
      tr.classList.toggle('active', i === +el('point').value);
      const button = document.createElement('button');
      button.textContent = r.alpha + '°';
      button.setAttribute('aria-pressed', i === +el('point').value);
      button.disabled = !r.field;
      if (r.field) button.onclick = tr.onclick = () => showAngle(i);
      if (r.error) {
        button.textContent += ' 失败';
        button.title = tr.title = r.error;
      }
      strip.append(button);
      for (const k of columns) tr.insertCell().textContent = k === 'resolved'
        ? (r.error ? '失败' : r.status === 'blocked_geometry' ? '几何受阻' : r.resolved ? '通过' : '待核查')
        : k === 'alpha' ? r.alpha : r[k]?.toFixed(5) ?? '·';
    });
  } else if (dsCases.length) {
    strip.append('同几何迎角 (' + dsCases.length + ')');
    const curName = state.result?.dataset_case?.case_info?.case_name;
    dsCases.forEach((c) => {
      const active = c.case_name === curName;
      const button = document.createElement('button');
      button.textContent = Number(c.alpha_deg).toFixed(2) + '°';
      button.title = c.case_name + ' | α=' + Number(c.alpha_deg).toFixed(2) + '° | M=' + Number(c.mach).toFixed(3) + ' | Re=' + Number(c.reynolds).toExponential(2);
      button.setAttribute('aria-pressed', active);
      if (active) button.classList.add('active');
      button.disabled = state.busy;
      button.onclick = () => selectDatasetCase(c);
      strip.append(button);
    });
  }
  const modes = el('resultViewMode');
  const f = state.result?.field || {};
  const preview = isMeshPreview();
  const cpTrueOpt = modes.querySelector('[value="cp_rans_true"]');
  if (cpTrueOpt) cpTrueOpt.textContent = preview ? 'RANS 投影 Cp + 网格' : 'RANS 真值 Cp';
  const cpOpt = modes.querySelector('[value="cp"]');
  if (cpOpt) cpOpt.textContent = preview ? (f.cp_rans_true ? 'RANS 投影 Cp + 网格' : '仅网格') : '壁面 Cp';
  if (preview) {
    Array.from(modes.options).forEach((opt) => {
      const keep = opt.value === 'cp_rans_true' ? Boolean(f.cp_rans_true)
        : (opt.value === 'cp' ? !Boolean(f.cp_rans_true) : false);
      opt.hidden = opt.disabled = !keep;
    });
    state.resultViewMode = modes.value = f.cp_rans_true ? 'cp_rans_true' : 'cp';
  } else {
    for (const key of ['dCL_dn','dCD_dn']) {
      const opt = modes.querySelector('[value="'+key+'"]');
      if (opt) {
        const avail = Boolean(state.result?.field?.[key]);
        opt.hidden = false;
        opt.disabled = !avail;
      }
    }
    for (const key of ['cp','lift','drag']) {
      const opt = modes.querySelector('[value="'+key+'"]');
      if (opt) opt.hidden = opt.disabled = false;
    }
    const dsBundle = window.DPanelQuad?.resolveDatasetBundle(state.result, state.headInput);
    const live = dsBundle?.caseInfo?.live_fixed;
    if (live && !f.cp) {
      for (const key of ['cp', 'lift', 'drag']) {
        const opt = modes.querySelector('[value="'+key+'"]');
        if (opt) opt.hidden = opt.disabled = true;
      }
    }
    const dsModeChecks = {
      quad_cp: Boolean(live || (f.cp && f.cp_rans_head)),
      quad_cf: Boolean(f.cf_head),
      quad_cf_stream: Boolean(f.cf_stream_head),
      quad_mach: Boolean(f.mach_head),
      quad_cd_density: Boolean(f.cd_dens_head),
      quad_delta_cp: Boolean(f.cp_delta && f.cp_rans_head),
      cp_surrogate: Boolean(dsBundle?.hasSurrogate),
      cp_rans_head: Boolean(f.cp_rans_head),
      cp_delta: Boolean(f.cp_delta),
      cp_rans_true: Boolean(f.cp_rans_true),
      cp_err_head: Boolean(f.cp_err_head),
      cf_head: Boolean(f.cf_head),
      cf_true: Boolean(f.cf_true),
    };
    Object.entries(dsModeChecks).forEach(([k, avail]) => {
      const opt = modes.querySelector('[value="' + k + '"]');
      if (opt) opt.hidden = opt.disabled = !avail;
    });
    if (modes.selectedOptions[0]?.disabled) {
      state.resultViewMode = modes.value = hasConv ? 'convergence' : (dsModeChecks.quad_cp ? 'quad_cp' : (hasCmp ? 'compare' : 'cp'));
      renderPolarSeriesBar();
    }
  }
  const table = el('resultTable');
  table.innerHTML = '';
  const result = state.result;
  if (el('readonlyBadge')) el('readonlyBadge').hidden = !state.readOnly || !result;
  if (!result) { el('resultMode').textContent = ''; el('resultMode').className = 'badge'; return; }
  el('resultMode').textContent = (result.benchmark_title ? result.benchmark_title
    : (result.mode === 'free'
      ? (result.wake_method === 'filament' ? '涡线自由尾迹' : '面元自由尾迹') : '固定尾迹'))
    + ((result.partial || result.cancelled) ? ' · 已取消（部分完成）' : '');
  el('resultMode').className = 'badge' + (result.mode === 'free' ? ' free' : '');
  const solveSeconds = result.runner_seconds === undefined ? result.seconds : result.runner_seconds;
  const devLabel = resolveDeviceLabel(result);
  el('resultTime').textContent = solveSeconds ? formatDurationWithDevice(solveSeconds, devLabel) : '';
  const fmt = (v, digits) => (v === null || v === undefined ? '-' : Number(v).toFixed(digits === undefined ? 5 : digits));
  setResultRow('CL', fmt(result.CL));
  if (result.levels) {
    const count = result.levels.length - 1, limit = result.options?.amr?.rounds ?? count;
    setResultRow('加密轮数', count + ' / ' + limit + (count < limit ? ' · 未收敛，停止加密' : ''), count < limit);
    for (const [i,l] of result.levels.entries())
      setResultRow('第 ' + i + ' 级 · 壁面 / 尾迹', l.faces + ' / ' + l.wake_faces + ' · CL ' + fmt(l.CL));
    if (result.CDi != null) setResultRow('Trefftz CDi（各片求和）', fmt(result.CDi));
  }
  if (state.batch) {
    el('resultMode').textContent += ' · ' + result.polar.filter(r=>r.resolved).length + '/' + result.polar.length;
    if (result.topologies != null) {
      setResultRow('复用拓扑 / 预分解', result.topologies + ' / ' + fmt(result.setup_seconds*1000,1) + ' ms');
      setResultRow('每角均耗时（不含预分解）', fmt(result.mean_solve_seconds*1000,2) + ' ms');
      setResultRow('Trefftz CDi（诱导阻力主口径）', fmt(result.CDi));
    }
  }
  if (!result.levels && result.CDi != null && result.topologies == null) {
    setResultRow('Trefftz CDi（诱导阻力主口径）', fmt(result.CDi));
  }
  if (!preview && result.mach && Number(result.mach) > 0 && result.beta != null) {
    setResultRow('亚声速压缩性', 'Gothert/PG · M=' + Number(result.mach).toFixed(2) + ' (β=' + Number(result.beta).toFixed(4) + ')');
  }
  if (result.drag_guidance?.detail) {
    setResultRow('阻力口径提示', result.drag_guidance.detail, Boolean(result.drag_guidance.mesh_coarse_warning));
  }
  if ((result.group_rows || []).length > 1) {
    result.group_rows.forEach((group, index) => {
      const label = index === 0 ? '主翼' : '升力面 ' + (index + 1);
      setResultRow(label + ' CL（压力 / 环量）', fmt(group.CL_pressure) + ' / ' + fmt(group.CL_gamma));
    });
  }
  if (result.mode === 'free') {
    const engOk = result.engineering_converged !== undefined ? result.engineering_converged : result.converged;
    const status = engOk ? '工程收敛'
      : result.status === 'cancelled' ? '用户取消（部分结果）'
      : String(result.status).startsWith('blocked') ? '几何检查中止' : '未收敛';
    setResultRow('稳态尾迹', result.iterations + ' 次更新 · ' + status, !engOk);
    const last = result.history?.at(-1);
    if (last) {
      setResultRow('推进 / Anderson 加速步', (result.transport === 'arclength' ? '弧长' : '节点') +
        ' / ' + result.history.filter(r=>r.accelerated).length);
      const step = result.history.at(-2);
      if (result.extension_chords) setResultRow('远场延拓', result.extension_chords + 'c · 半无限拖曳涡');
      if (result.geometry_tol) setResultRow('有效面积加权 RMS 容差', result.geometry_tol + ' c');
      setResultRow('映射 / 步长 RMS', fmt(last.map_rms) + ' / ' + fmt(step?.step_rms));
      setResultRow('映射峰值 / 全局回溯', fmt(Math.max(...Object.values([last.raw_map_residual].flatMap(v =>
        typeof v === 'number' ? [v] : Object.values(v || {}))))) + ' / ' + fmt(step?.backtracking_factor,3));
      if (last.geometry_reason || !engOk) setResultRow('终止原因', last.geometry_reason || result.status, true);
      if (last.contacts?.intersection_pair) setResultRow('相交面元', JSON.stringify(last.contacts.intersection_pair), true);
    }
    if (result.balance_diagnostics) {
      const b = result.balance_diagnostics;
      let balText;
      if (result.physical_equilibrium) {
        balText = '已平衡';
      } else if (b.area_normal_slip_rms != null && b.area_cp_jump_rms != null) {
        balText = '滑移 ' + Number(b.area_normal_slip_rms).toFixed(4) + ' / 压差 ' + Number(b.area_cp_jump_rms).toFixed(4) + '（诊断）';
      } else if (b.filament_normal_slip_rms != null || b.filament_direction_residual != null) {
        const parts = [];
        if (b.filament_normal_slip_rms != null) parts.push('涡线法向滑移 ' + Number(b.filament_normal_slip_rms).toFixed(4));
        if (b.filament_direction_residual != null) parts.push('方向残差 ' + Number(b.filament_direction_residual).toFixed(4));
        balText = parts.join(' / ') + (b.l2_skipped ? '（已跳过 L2 压差）' : '（诊断）');
      } else {
        balText = b.l2_skipped ? '已跳过 L2 诊断' : '-';
      }
      setResultRow('物理平衡（诊断）', balText, false);
    }
  }
  if (result.wall_formulation) setResultRow('壁面离散', 'P1 弱形式（Galerkin）');
  setResultRow(preview ? 'CD（原始总阻力）' : 'CD_pressure', fmt(result.CD));
  if (Array.isArray(result.CM)) setResultRow('CM_y', fmt(result.CM[1]));
  else setResultRow('CM_y', fmt(result.CM));
  if (result.propulsion) {
    const p = result.propulsion;
    const primaries = (p.disks || []).filter((d) => !d.is_mirror);
    const nGroups = p.n_disks ?? primaries.length;
    const nPhysical = p.n_physical_disks ?? (p.disks || []).length;
    const modeTxt = p.coupling === 'two_way'
      ? ('双向耦合 (' + p.coupling_iterations + ' 步, res=' + Number(p.coupling_residual || 0).toExponential(1) + ')')
      : '单向耦合';
    setResultRow('推进器作动盘', nGroups + ' 组 (' + nPhysical + ' 物理盘) · ' + modeTxt);
    setResultRow('推进分项 CL_prop / CD_prop', fmt(p.CL_prop) + ' / ' + fmt(p.CD_prop));
    setResultRow('含推力总计 CL_total / CD_total', fmt(p.CL_total) + ' / ' + fmt(p.CD_total));
    primaries.forEach((d) => {
      const kindTag = d.swirl === false ? '无旋流' : '螺旋桨';
      if (d.CT != null) {
        const rpmPart = d.rpm != null ? (' · ' + Math.round(d.rpm) + ' RPM') : '';
        const label = '盘 ' + d.name + ' (' + kindTag + rpmPart + ')';
        const val = 'CT=' + fmt(d.CT, 4) + ' / J_eff=' + fmt(d.J_eff, 4) + ' / u_a=' + fmt(d.u_axial_in, 4);
        setResultRow(label, val);
      } else {
        const label = '盘 ' + d.name + ' (' + kindTag + ')';
        const val = 'Tc=' + fmt(d.Tc, 4) + ' / u_a=' + fmt(d.u_axial_in, 4) + ' / w_a=' + fmt(d.w_axial_mean, 4);
        setResultRow(label, val);
      }
    });
  }
  if (result.size_label || result.tag) {
    setResultRow('网格挡位 / 大小', (result.tag ? result.tag + ' · ' : '') + (result.size_label || ''));
  }
  const nStrands = (result.field?.wake_strands || []).length;
  const wakePanelTxt = result.wake_panels != null
    ? (nStrands > 0
      ? (' / ' + result.wake_panels + ' 领口面 + ' + nStrands + ' 条流线涡丝')
      : (' / ' + result.wake_panels))
    : '';
  setResultRow('壁面 / 尾迹面板', result.panels === undefined ? '-' : (String(result.panels) + wakePanelTxt));
  setResultRow('未知量', result.unknowns === undefined ? '-' : String(result.unknowns));
  setResultRow('残差', result.residual === undefined || result.residual === null ? '-' : Number(result.residual).toExponential(2));
  setResultRow('求解耗时', formatDurationWithDevice(solveSeconds, devLabel));
  const options = result.options || {};
  const used = options.device_used;
  const requested = options.device_requested;
  const deviceText = !used ? '-' : (requested && !String(used).startsWith(String(requested))
    ? used + '（请求 ' + requested + '）' : used);
  setResultRow('计算设备', deviceText, false);
  if (options.solve_device) setResultRow('线性求解设备', options.solve_device.toUpperCase());
  if (result.kutta) setResultRow('Kutta 闭包', result.kutta);
  if (result.ncpu !== undefined) setResultRow('CPU 线程', String(result.ncpu));
  if (result.dataset_case) {
    const dc = result.dataset_case;
    const ci = dc.case_info || {};
    const mi = dc.model_info || {};
    const lds = dc.loads || {};
    const mts = dc.metrics || {};
    const gds = dc.guards || {};
    const fmtTri = (obj) => obj ? ('CL ' + fmt(obj.CL, 4) + ' / CD ' + (obj.CD == null ? '-' : (Number(obj.CD) * 1e4).toFixed(1) + 'cts') + ' / CMy ' + fmt(obj.CM_y, 4)) : '-';
    if (ci.dataset === 'freeass_showcase') {
      const mq = ci.mesh_quality || {};
      const cnt = ci.counts || {};
      const compTxt = (cnt.fuselages != null || cnt.wings != null)
        ? ('机身 ' + (cnt.fuselages ?? '-') + ' / 翼面 ' + (cnt.wings ?? '-') + ' / 推进 ' + (cnt.propulsors ?? '-')
          + (ci.scale_m != null ? (' · 尺度 ' + ci.scale_m + ' m') : ''))
        : '-';
      setResultRow('构型 / 几何', (ci.geom_name || '-') + ' · ' + compTxt);
      setResultRow('网格配置', (ci.mesh_version || '-') + ' · ' + (ci.n_faces ?? '-') + ' 壁面' + (ci.export_mode ? (' · ' + ci.export_mode) : ''));
      setResultRow('网格长细比 AR', '中位 ' + fmt(mq.median_ar, 2) + ' · P95 ' + fmt(mq.p95_ar, 2) + ' · 最大 ' + fmt(mq.max_ar, 2) + ' · AR>15 占 ' + fmt(mq.pct_ar_gt_15, 2) + '%');
      setResultRow('相邻面积跳变', 'P95 ' + fmt(mq.p95_area_jump, 2) + '× · P99 ' + fmt(mq.p99_area_jump, 2) + '× · 最大 ' + fmt(mq.max_area_jump, 2) + '×');
    } else if (ci.preview_only) {
      const mq = ci.mesh_quality || {};
      setResultRow('数据集 / 几何 / 算例', (ci.dataset || '-') + ' / ' + (ci.geom_name || '-') + ' / ' + (ci.case_name || '-'));
      setResultRow('工况 (α / M / Re)', Number(ci.alpha_deg).toFixed(2) + '° / ' + Number(ci.mach).toFixed(3) + ' / ' + Number(ci.reynolds).toExponential(2));
      setResultRow('网格配置', (ci.mesh_version || '-') + ' · ' + (ci.n_faces ?? '-') + ' 三角面元' + (ci.export_mode ? (' · ' + ci.export_mode) : ''));
      setResultRow('网格长细比 AR', '中位 ' + fmt(mq.median_ar, 2) + ' · P95 ' + fmt(mq.p95_ar, 2) + ' · 最大 ' + fmt(mq.max_ar, 2) + ' · AR>15 占 ' + fmt(mq.pct_ar_gt_15, 2) + '%');
      setResultRow('相邻面积跳变', 'P95 ' + fmt(mq.p95_area_jump, 2) + '× · P99 ' + fmt(mq.p99_area_jump, 2) + '× · 最大 ' + fmt(mq.max_area_jump, 2) + '×');
      setResultRow('RANS / 风洞真值载荷', fmtTri(lds.rans_true) + (ci.has_surface_cp ? '' : '（无壁面 Cp，仅展示网格）'));
      return;
    } else if (result.active_track === 'track2') {
      setResultRow('数据集 / 几何 / 算例', (ci.dataset || '-') + ' / ' + (ci.geom_name || '-') + ' / ' + (ci.case_name || '-'));
      setResultRow('工况 (α / M / Re)', Number(ci.alpha_deg).toFixed(2) + '° / ' + Number(ci.mach).toFixed(3) + ' / ' + Number(ci.reynolds).toExponential(2));
      setResultRow('无粘 DPanel (Track 2)', fmtTri(lds.panel_inviscid));
      setResultRow('RANS / 风洞真值载荷', fmtTri(lds.rans_true));
      const rmse = mts.cp_inviscid_rmse ?? mts.cp_rmse;
      if (rmse != null && Number.isFinite(Number(rmse))) {
        setResultRow('壁面 Cp RMSE vs 真值', fmt(rmse, 4));
      }
    } else {
      const dsRows = window.DPanelQuad
        ? window.DPanelQuad.buildDatasetResultRows(result, state.headInput, fmt)
        : [];
      dsRows.forEach(([k, v, warn]) => setResultRow(k, v, warn));
    }
  }
  if (result.note) setResultRow('对照说明', result.note, false);
  if (result.span_efficiency != null) setResultRow('展向效率 e', fmt(result.span_efficiency, 4));
  const refs = rawRes?.references || rawRes?.convergence?.references;
  if (refs?.CL?.[0]) {
    const refCl = refs.CL[0].value;
    const err = Number.isFinite(result.CL) ? ((result.CL / refCl - 1) * 100).toFixed(2) + '%' : '-';
    setResultRow('Euler 参考 CL', fmt(refCl, 4) + '（当前偏差 ' + err + '）');
  }
  if (refs?.CDi?.[0]) {
    const refCd = refs.CDi[0].value;
    const err = Number.isFinite(result.CDi) ? ((result.CDi / refCd - 1) * 100).toFixed(2) + '%' : '-';
    setResultRow('Euler 参考 CDi', fmt(refCd, 5) + '（当前偏差 ' + err + '）');
  }
  if (refs?.span_efficiency?.[0]) {
    const refE = refs.span_efficiency[0].value;
    const err = Number.isFinite(result.span_efficiency) ? ((result.span_efficiency / refE - 1) * 100).toFixed(2) + '%' : '-';
    setResultRow('Euler 参考 e', fmt(refE, 4) + '（当前偏差 ' + err + '）');
  }
  if (result.warning) setResultRow('', result.warning, true);
  if (result.device_note) setResultRow('', result.device_note, true);
}

function applyReadOnly() {
  const locked = Boolean(state.readOnly);
  if (el('readonlyBadge')) el('readonlyBadge').hidden = !locked || !state.result;
  const isDataset = state.build?.design?.kind === 'dataset';
  const isRawDs = isDataset && String(state.build?.design?.name || '').startsWith('dataset:');
  if (el('unlockCase')) el('unlockCase').hidden = !locked || isDataset;
  if (el('resampleDataset')) el('resampleDataset').hidden = !isDataset;
  if (el('toggleDatasetPreview')) {
    el('toggleDatasetPreview').hidden = !isRawDs;
    el('toggleDatasetPreview').textContent = isMeshPreview() ? '切至四图推理' : '切至网格预览';
    el('toggleDatasetPreview').disabled = state.busy;
  }
  if (el('caseActions')) el('caseActions').hidden = !(state.build?.design);
  if (locked || state.busy) {
    READONLY_LOCK_IDS.forEach((id) => { if (el(id)) el(id).disabled = true; });
  } else {
    READONLY_LOCK_IDS.forEach((id) => {
      if (!el(id)) return;
      if (id === 'sensitivity' || id === 'kutta') return;
      el(id).disabled = false;
    });
  }
  if (el('unlockCase')) el('unlockCase').disabled = state.busy;
  if (el('resampleDataset')) el('resampleDataset').disabled = state.busy;
  if (el('editParts')) el('editParts').disabled = state.busy;
}

/* ---------------- build / solve ---------------- */
function setBusy(value) {
  ['loadBenchmark', 'benchmarkName', 'presetSizes'].forEach((id) => {
    if (el(id)) el(id).disabled = value;
  });
  state.busy = value;
  ['runHistory', 'newWorkbench', 'mesh', 'solve', 'unlockCase', 'editParts', 'build', 'addWing', 'addBody', 'delPart', 'point', 'btnTrack1', 'btnTrack2'].forEach((id) => {
    if (el(id)) el(id).disabled = value;
  });
  if (!value) {
    renderParts();
    solveControls();
  }
  applyReadOnly();
  updateHint();
}

async function buildGeometry() {
  try {
    const payload = { parts: state.parts.map((p) => ({
      kind: p.kind, params: p.params, origin: p.origin,
    })) };
    const data = await api('/api/build', payload);
    state.build = data;
    state.jobId = data.job;
    state.result = null;
    state.mesh = null;
    state.dirty = true;
    state.readOnly = false;
    applyReadOnly();
    renderResult();
    logLine('几何已生成：体积 ' + Number(data.step.volume).toFixed(4) + ' m³，' +
            data.step.sections + ' 个截面' + (data.bodies && data.bodies.length ? '，' + data.bodies.length + ' 个机身' : ''));
    if (data.clamped && data.clamped.length) logLine('参数越界已截断：' + data.clamped.join(', '));
    draw();
    return true;
  } catch (error) {
    logLine('[错误] ' + error.message);
    return false;
  }
}

async function doBuild() {
  clearLog();
  setBusy(true);
  try {
    await buildGeometry();
  } finally {
    setBusy(false);
  }
}

async function doMesh() {
  solveControls();
  if (!el('alpha').reportValidity() || !el('size').reportValidity()) return;
  if (!state.build?.design && !state.parts.some((p) => p.kind === 'wing')) { logLine('[错误] 需要至少一个升力面'); return; }
  const parsedSize = parseSizeSpecs();
  setBusy(true);
  try {
    if (!state.build?.design && (!state.jobId || state.dirty)) {
      clearLog();
      const ok = await buildGeometry();
      if (!ok) return;
    }
    const body = {
      job: state.jobId,
      alpha: angles()[0],
      size: parsedSize.raw,
      sizes: parsedSize.specs,
    };
    state.result = null;
    state.rawResult = null;
    state.mesh = null;
    state.dirty = false;
    renderResult();
    clearLog();
    logLine(
      '网格生成中：密度=' + parsedSize.raw + '，迎角=' + body.alpha + '°');
    await api('/api/mesh', body);
    await pollMesh();
  } catch (error) {
    logLine('[错误] ' + error.message);
  } finally {
    setBusy(false);
  }
}

async function doSolve() {
  solveControls();
  if (!el('alpha').reportValidity() || !el('size').reportValidity()) return;
  if (!state.build?.design && !state.parts.some((p) => p.kind === 'wing')) { logLine('[错误] 需要至少一个升力面'); return; }
  const parsedSize = parseSizeSpecs();
  if (!state.mesh || state.dirty || !sizeMatchesMesh() ||
      (!state.build?.design && state.mesh.alpha !== angles()[0])) {
    logLine('[错误] 请先按当前网格设置生成网格');
    return;
  }
  setBusy(true);
  try {
    const body = {
      job: state.jobId,
      alpha: angles()[0],
      size: parsedSize.raw,
      sizes: parsedSize.specs,
      wake: el('wake').value, sensitivity: !el('sensitivity').disabled && el('sensitivity').checked,
      iterations: Number(el('iterations').value),
      device: el('device').value,
      kutta: el('kutta').value,
      ncpu: Number(el('ncpu').value),
    };
    if (el('amr').value) {
      for (const input of el('amrOptions').querySelectorAll('input')) {
        if (!input.parentElement.hidden && (!input.value || !input.reportValidity())) throw Error('请检查加密预算');
      }
      body.amr = {strategy: el('amr').value, objective: el('objective').value,
        rounds: Number(el('rounds').value), wall_growth: Number(el('wall_growth').value)/100,
        wake_insert_rows: body.wake === 'fixed' ? 0 : Number(el('wake_insert_rows').value)};
      if (!body.amr.wall_growth && !body.amr.wake_insert_rows) throw Error('壁面增长和尾迹插排不能同时为零');
    }
    if (body.wake === 'fixed' && !body.amr && el('mach')) {
      const mVal = Number(el('mach').value || 0);
      if (!Number.isFinite(mVal) || mVal < 0 || mVal > 0.7) throw Error('马赫数 M 需在 0–0.7 之间');
      if (mVal > 0) body.mach = mVal;
    }
    if (body.wake !== 'fixed') {
      if (body.wake === 'free_filament' && el('nearWakeMode')) {
        body.near_wake_mode = el('nearWakeMode').value || 'w1_strands';
      }
      for (const id of ['iterations','anderson_m','core_radius','diffusion']) {
        if (el(id).parentElement.hidden) continue;
        if (!el(id).value || !el(id).reportValidity()) throw Error('请检查自由尾迹参数');
        body[id] = Number(el(id).value);
      }
    }
    if (angles().length > 1) body.alphas = angles();
    if (state.disks.length) {
      body.disks = state.disks.map(serializeDiskForApi);
      if (body.mach > 0) throw Error('作动盘推进器当前仅支持不可压模式（M=0），请将马赫数设为 0');
    }
    clearLog();
    const wakeLabel = {fixed: '固定', free: '自由（面元）', free_filament: '自由（涡线）'};
    logLine('求解中：α=' + (body.alphas || body.alpha) + '°，尾迹=' + wakeLabel[body.wake]);
    await api('/api/solve', body);
    await pollJob();
  } catch (error) {
    logLine('[错误] ' + error.message);
  } finally {
    setBusy(false);
  }
}

function pollMesh() {
  return new Promise((resolve) => {
    const tick = async () => {
      let data;
      try {
        data = await api('/api/job?id=' + encodeURIComponent(state.jobId));
      } catch (error) {
        logLine('[错误] ' + error.message);
        resolve();
        return;
      }
      renderLog(data.log || []);
      if (data.state === 'meshed') {
        await loadMesh();
        state.tab = 'mesh';
        document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === 'mesh'));
        el('resultViewMode').classList.remove('visible');
        updateHint();
        draw();
        resolve();
        return;
      }
      if (data.state === 'error' || data.state === 'cancelled') {
        logLine(data.error || '已取消');
        resolve();
        return;
      }
      setTimeout(tick, 700);
    };
    tick();
  });
}

function pollJob() {
  return new Promise((resolve) => {
    const tick = async () => {
      let data;
      try {
        data = await api('/api/job?id=' + encodeURIComponent(state.jobId));
      } catch (error) {
        logLine('[错误] ' + error.message);
        resolve();
        return;
      }
      renderLog(data.log || []);
      if (data.state === 'done') {
        if (!state.mesh) await loadMesh();
        openResult(data.result);
        state.tab = 'result';
        document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === 'result'));
        el('resultViewMode').classList.add('visible');
        renderResult();
        draw();
        refreshRunHistory().catch(() => {});
        resolve();
        return;
      }
      if (data.state === 'solving' && !state.mesh) await loadMesh();
      if (data.state === 'error' || data.state === 'cancelled') {
        if (!state.mesh) await loadMesh();
        if (data.state === 'cancelled' && data.result) {
          openResult(data.result);
          state.tab = 'result';
          document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === 'result'));
          el('resultViewMode').classList.add('visible');
          renderResult();
          draw();
          refreshRunHistory().catch(() => {});
          logLine(data.result.warning || '已取消，当前可查看已完成的求解结果');
        } else {
          logLine(data.error || '已取消');
        }
        resolve();
        return;
      }
      setTimeout(tick, 700);
    };
    tick();
  });
}

async function loadMesh() {
  if (!state.jobId || state.meshLoading) return;
  state.meshLoading = true;
  try {
    state.mesh = await api('/api/mesh?id=' + encodeURIComponent(state.jobId));
    if (state.build?.design) {
      const label = el('benchmarkName').selectedOptions[0]?.textContent || state.build.design.name;
      el('designStatus').textContent = label + ' · 已生成 ' + state.mesh.faces.length + ' 面网格';
    }
    draw();
    updateHint();
  } catch (error) {
    state.meshError = error.message;
  } finally {
    state.meshLoading = false;
  }
}

let logCache = [];
function renderLog(lines) {
  if (lines.length === logCache.length && lines.slice(-1)[0] === logCache.slice(-1)[0]) return;
  logCache = lines.slice();
  el('log').textContent = lines.join('\n');
  el('log').scrollTop = el('log').scrollHeight;
}

async function doCancel() {
  const job = state.jobId;
  if (!job) return;
  try {
    await api('/api/cancel', { job });
    logLine('已请求取消…');
  } catch (error) {
    logLine('[错误] ' + error.message);
  }
}

async function refreshRunHistory() {
  const response = await api('/api/runs');
  const select = el('runHistory');
  select.innerHTML = '<option value="">历史记录</option>';
  (response.runs || []).forEach((run) => {
    const option = document.createElement('option');
    option.value = run.id;
    option.textContent = run.id;
    select.appendChild(option);
  });
}

function showDesign(design) {
  const active = Boolean(design);
  const isDataset = design?.kind === 'dataset';
  for (const id of ['partList', 'editor']) el(id).closest('.card').hidden = active;
  if (el('caseActions')) el('caseActions').hidden = !active;
  el('editParts').hidden = !active;
  if (el('unlockCase')) el('unlockCase').hidden = !(active && state.readOnly && !isDataset);
  if (el('resampleDataset')) el('resampleDataset').hidden = !isDataset;
  if (el('toggleDatasetPreview')) {
    const isRawDs = isDataset && String(design?.name || '').startsWith('dataset:');
    el('toggleDatasetPreview').hidden = !isRawDs;
    el('toggleDatasetPreview').textContent = isMeshPreview() ? '切至四图推理' : '切至网格预览';
  }
  el('build').hidden = active;
  syncTrackSwitch();
  syncHeadInputSwitch();
  if (active && el('benchmarkName').querySelector('option[value="' + design.name + '"]')) {
    el('benchmarkName').value = design.name;
  }
  const titleText = active
    ? (el('benchmarkName').selectedOptions[0]?.textContent || design.name)
    : '';
  el('designStatus').textContent = active
    ? titleText + (state.mesh ? ' · ' + state.mesh.faces.length + ' 面' : ' · 几何已加载') + (state.readOnly ? '（只读对照）' : '')
    : '';
}

el('presetSizes').addEventListener('click', () => {
  const design = state.build?.design;
  if (design?.name?.startsWith('euler_tapered_round_')) el('size').value = '4x12, 8x24, 12x40';
  else if (design?.name?.startsWith('euler_')) el('size').value = '4x12, 6x20, 8x32';
  else if (design) el('size').value = 'screen, design, check';
  else el('size').value = '0.55, 0.35, 0.22';
  solveControls();
  updateHint();
});

function syncHeadInputSwitch() {
  const wrap = el('headInputSwitch');
  if (!wrap) return;
  const bundle = window.DPanelQuad?.resolveDatasetBundle(state.result, state.headInput);
  const show = Boolean(
    state.tab === 'result' &&
    state.result?.dataset_case &&
    !isMeshPreview() &&
    bundle?.hasFast &&
    !['polar', 'convergence', 'compare', 'lift', 'drag'].includes(state.resultViewMode)
  );
  wrap.hidden = !show;
  const eff = bundle?.activeInput || 'exact';
  if (state.headInput !== eff) state.headInput = eff;
  if (el('btnHeadExact')) el('btnHeadExact').classList.toggle('active', eff === 'exact');
  if (el('btnHeadFast')) el('btnHeadFast').classList.toggle('active', eff === 'fast');
}

function setHeadInputMode(mode) {
  const next = mode === 'fast' ? 'fast' : 'exact';
  const bundle = window.DPanelQuad?.resolveDatasetBundle(state.result, next);
  if (next === 'fast' && !bundle?.hasFast) return;
  state.headInput = next;
  syncHeadInputSwitch();
  renderResult();
  updateHint();
  draw();
}

if (el('btnHeadExact')) el('btnHeadExact').addEventListener('click', () => setHeadInputMode('exact'));
if (el('btnHeadFast')) el('btnHeadFast').addEventListener('click', () => setHeadInputMode('fast'));

if (el('toggleDatasetPreview')) {
  el('toggleDatasetPreview').addEventListener('click', async () => {
    const benchId = state.build?.design?.name || el('benchmarkName').value;
    if (!benchId || !benchId.startsWith('dataset:') || state.busy) return;
    const ci = state.result?.dataset_case?.case_info || {};
    const targetMode = isMeshPreview() ? 'full' : 'preview_v4';
    const payload = { id: benchId, mode: targetMode };
    if (ci.case_name) payload.case_name = ci.case_name;
    if (ci.geom_name) payload.geom_name = ci.geom_name;
    if (ci.fold !== null && ci.fold !== undefined) payload.fold = ci.fold;
    setBusy(true);
    try {
      const data = await api('/api/benchmark', payload);
      applyRunRecord(data);
      el('runHistory').value = '';
      logLine('已切换至' + (targetMode === 'full' ? '固定尾迹四图对照' : '网格预览') + '：' + (ci.case_name || benchId));
    } catch (error) { logLine('[错误] ' + error.message); }
    finally { setBusy(false); }
  });
}

function syncTrackSwitch() {
  const row = el('trackSwitchRow');
  if (!row) return;
  const avail = state.rawResult?.available_tracks || [];
  const canSwitch = Array.isArray(avail) && avail.includes('track1') && avail.includes('track2');
  row.hidden = !canSwitch;
  const active = state.rawResult?.active_track || '';
  if (el('btnTrack1')) {
    if (!state.busy) el('btnTrack1').textContent = 'Track 1 · 固定尾迹 (+代理/RANS头)';
    el('btnTrack1').classList.toggle('active', active === 'track1');
  }
  if (el('btnTrack2')) {
    if (!state.busy) el('btnTrack2').textContent = 'Track 2 · 自由尾迹 (W1领口+涡丝+Uhlman)';
    el('btnTrack2').classList.toggle('active', active === 'track2');
  }
}

async function switchActiveTrack(track) {
  const curId = state.rawResult?.benchmark_id || state.build?.design?.name || el('benchmarkName').value;
  if (!curId || state.busy) return;
  const reqId = (curId === 'freeass:random' && state.rawResult?.actual_family)
    ? ('freeass:' + state.rawResult.actual_family)
    : curId;
  const payload = { id: reqId, track };
  if (reqId.startsWith('freeass:') && Number.isFinite(Number(state.rawResult?.source_seed))) {
    payload.seed = Number(state.rawResult.source_seed);
  } else if (reqId.startsWith('dataset:')) {
    const ci = state.rawResult?.dataset_case?.case_info || {};
    if (ci.case_name) payload.case_name = ci.case_name;
    if (ci.geom_name) payload.geom_name = ci.geom_name;
    if (ci.fold !== null && ci.fold !== undefined) payload.fold = ci.fold;
  }
  setBusy(true);
  if (el('btnTrack1')) el('btnTrack1').classList.toggle('active', track === 'track1');
  if (el('btnTrack2')) el('btnTrack2').classList.toggle('active', track === 'track2');
  const activeBtn = track === 'track2' ? el('btnTrack2') : el('btnTrack1');
  if (activeBtn) {
    activeBtn.textContent = track === 'track2' ? 'Track 2 · 自由尾迹求解中…' : 'Track 1 · 切换中…';
  }
  logLine('正在求解 ' + (track === 'track2' ? 'Track 2 自由尾迹 (w1_strands)' : 'Track 1 固定尾迹') + '：' + reqId + ' …');
  try {
    const data = await api('/api/benchmark', payload);
    applyRunRecord(data);
    el('runHistory').value = '';
    if (el('wake') && data.result?.options?.wake) {
      el('wake').value = data.result.options.wake;
    }
    logLine('已切换至 ' + (track === 'track1' ? 'Track 1 · 固定尾迹' : 'Track 2 · 高级白盒自由尾迹') + '：' + reqId);
  } catch (error) {
    logLine('[错误] ' + error.message);
  } finally {
    setBusy(false);
    syncTrackSwitch();
  }
}

if (el('btnTrack1')) el('btnTrack1').addEventListener('click', () => switchActiveTrack('track1'));
if (el('btnTrack2')) el('btnTrack2').addEventListener('click', () => switchActiveTrack('track2'));

el('loadBenchmark').onclick = async () => {
  const benchId = el('benchmarkName').value;
  if (!benchId) return;
  setBusy(true);
  try {
    const data = await api('/api/benchmark', { id: benchId });
    applyRunRecord(data);
    el('runHistory').value = '';
    logLine((benchId.startsWith('dataset:') ? '已加载固定尾迹四图对照：' : '已加载只读对照结果与三维几何：') + benchId);
  } catch (error) { logLine('[错误] ' + error.message); }
  finally { setBusy(false); }
};

if (el('resampleDataset')) {
  el('resampleDataset').addEventListener('click', async () => {
    const benchId = state.build?.design?.name || el('benchmarkName').value;
    if (!benchId || (!benchId.startsWith('dataset:') && !benchId.startsWith('freeass:')) || state.busy) return;
    setBusy(true);
    try {
      const data = await api('/api/benchmark', isMeshPreview() ? { id: benchId, mode: 'preview_v5' } : { id: benchId });
      applyRunRecord(data);
      el('runHistory').value = '';
      const ci = data.result?.dataset_case?.case_info || {};
      const nCases = (data.result?.dataset_case?.geom_cases || []).length;
      logLine('已随机切换几何：' + (ci.geom_name || '-') + ' / ' + (ci.case_name || benchId) + (nCases ? '（共 ' + nCases + ' 个迎角/工况）' : ''));
    } catch (error) { logLine('[错误] ' + error.message); }
    finally { setBusy(false); }
  });
}

el('unlockCase').addEventListener('click', async () => {
  if (state.busy || !state.jobId) return;
  setBusy(true);
  try {
    const data = await api('/api/unlock', { job: state.jobId });
    applyRunRecord(data);
    state.tab = state.mesh ? 'mesh' : 'geom';
    document.querySelectorAll('.tab').forEach((button) => {
      button.classList.toggle('active', button.dataset.tab === state.tab);
    });
    el('resultViewMode').classList.remove('visible');
    draw();
    updateHint();
  } catch (error) { logLine('[错误] ' + error.message); }
  finally { setBusy(false); }
});

el('editParts').addEventListener('click', () => {
  if (state.busy) return;
  state.build = null;
  state.jobId = null;
  state.mesh = null;
  state.result = null;
  state.dirty = true;
  state.readOnly = false;
  showDesign(null);
  applyReadOnly();
  renderResult();
  state.tab = 'geom';
  document.querySelectorAll('.tab').forEach((button) => {
    button.classList.toggle('active', button.dataset.tab === state.tab);
  });
  el('resultViewMode').classList.remove('visible');
  clearLog();
  logLine('已返回几何编辑；原有部件参数已保留。');
  draw();
  updateHint();
});

function applyRunRecord(record, opts) {
  const build = record.build;
  if (!build.design) {
    const wings = build.parts.wings || [{ params: build.parts.wing, origin: [0, 0, 0] }];
    state.parts = wings.map((wing, index) => ({
      kind: 'wing', name: index === 0 ? '主翼' : '升力面 ' + (index + 1),
      params: deepClone(wing.params), origin: (wing.origin || [0, 0, 0]).slice(),
    }));
    (build.parts.bodies || []).forEach((body, index) => {
      state.parts.push({ kind: 'body', name: '机身 ' + (index + 1), params: body });
    });
    selectPart(0);
  }
  state.build = build;
  state.jobId = record.id;
  state.mesh = record.mesh;
  state.readOnly = Boolean(record.readonly || record.result?.readonly);
  if (build.design && state.mesh) {
    state.mesh.wake_groups = (record.mesh_info || {}).wake_groups;
    state.mesh.size_label = (record.mesh_info || {}).size_label;
  }
  showDesign(build.design);
  openResult(record.result, opts);
  state.meshError = null;
  state.dirty = false;
  const options = (record.result && record.result.options) || {};
  const meshOptions = record.mesh_options || {};
  if (meshOptions.size !== undefined && meshOptions.size !== null) el('size').value = meshOptions.size;
  if (meshOptions.alpha !== undefined && meshOptions.alpha !== null) el('alpha').value = meshOptions.alpha;
  if (build.design && options.alpha != null) el('alpha').value = options.alpha;
  if (options.sensitivity != null) el('sensitivity').checked = options.sensitivity;
  if (options.wake) el('wake').value = options.wake;
  if (options.alphas) el('alpha').value = options.alphas.join(', ');
  if (options.mach != null && el('mach')) el('mach').value = options.mach;
  const rawDisks = Array.isArray(options.disks) ? options.disks
    : (Array.isArray(meshOptions.disks) ? meshOptions.disks : []);
  state.disks = rawDisks.map((d, i) => hydrateDiskForUi(d, i));
  renderDisks();
  if (options.benchmark_defaults) {
    if (options.benchmark_defaults.alpha) el('alpha').value = options.benchmark_defaults.alpha;
    if (options.benchmark_defaults.mach != null && el('mach')) el('mach').value = options.benchmark_defaults.mach;
    if (options.benchmark_defaults.size) el('size').value = options.benchmark_defaults.size;
  }
  el('amr').value = options.amr?.strategy || '';
  if (options.amr) {
    el('objective').value = options.amr.objective;
    el('rounds').value = options.amr.rounds;
    el('wall_growth').value = Math.round(options.amr.wall_growth * 100);
    el('wake_insert_rows').value = options.wake === 'fixed' ? 2 : options.amr.wake_insert_rows;
  }
  for (const id of ['anderson_m','core_radius','diffusion','kutta','ncpu'])
    if (options[id] != null) el(id).value = options[id];
  solveControls();
  if (options.iterations) el('iterations').value = options.iterations;
  if (options.device_requested && state.deviceMap[options.device_requested]?.available) {
    el('device').value = options.device_requested;
    onDeviceChange(false);
  }
  if (record.result && record.result.kutta) el('kutta').value = record.result.kutta;
  logCache = [];
  clearLog();
  renderLog(record.log || []);
  renderParts();
  renderEditor();
  state.tab = state.result ? 'result' : 'geom';
  document.querySelectorAll('.tab').forEach((button) => button.classList.toggle('active', button.dataset.tab === state.tab));
  el('resultViewMode').classList.toggle('visible', state.tab === 'result');
  renderResult();
  draw();
  updateHint();
}

el('runHistory').addEventListener('change', async () => {
  const runId = el('runHistory').value;
  if (!runId) return;
  el('server').textContent = '读取记录中…';
  try {
    const record = await api('/api/run?id=' + encodeURIComponent(runId));
    applyRunRecord(record);
    el('server').textContent = '已读取 · ' + runId;
    el('server').className = 'status ok';
  } catch (error) {
    el('server').textContent = '读取失败：' + error.message;
    el('server').className = 'status bad';
  }
});

/* ---------------- tabs ---------------- */
  document.querySelectorAll('.tab').forEach((button) => {
  button.addEventListener('click', () => {
    state.tab = button.dataset.tab;
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b === button));
    el('resultViewMode').classList.toggle('visible', state.tab === 'result');
    syncHeadInputSwitch();
    renderPolarSeriesBar();
    if (state.tab === 'mesh' && !state.mesh) loadMesh();
    updateHint();
    draw();
  });
});

el('resultViewMode').addEventListener('change', () => {
  state.resultViewMode = el('resultViewMode').value;
  syncHeadInputSwitch();
  renderPolarSeriesBar();
  updateHint();
  draw();
});
el('showFullModel')?.addEventListener('change', () => {
  state.showFullModel = el('showFullModel').checked;
  viewFit.key = '';
  updateHint();
  draw();
});

el('addWing').addEventListener('click', () => addPart('wing'));
el('addBody').addEventListener('click', () => addPart('body'));
el('delPart').addEventListener('click', () => {
  if (!state.parts.length) return;
  const part = state.parts[state.selected];
  if (part.kind === 'wing' && state.parts.filter((p) => p.kind === 'wing').length === 1) {
    logLine('至少需要保留一个升力面');
    return;
  }
  state.parts.splice(state.selected, 1);
  selectPart(Math.max(0, Math.min(state.selected, state.parts.length - 1)));
  renderParts(); renderEditor(); draw(); markDirty();
});
el('mesh').addEventListener('click', () => doMesh());
el('build').addEventListener('click', () => doBuild());
el('solve').addEventListener('click', () => doSolve());
el('cancel').addEventListener('click', () => doCancel());
el('newWorkbench').addEventListener('click', () => {
  if (state.busy) return;
  if (!window.confirm('新建将放弃当前页面状态并恢复默认几何，继续吗？')) return;
  window.location.reload();
});
['alpha', 'size'].forEach((id) => el(id).addEventListener('input', updateHint));
const toggleFullRange = () => {
  if (is2dChartView()) return;
  state.cpFullRange = !state.cpFullRange;
  cpBoundsCache = null;
  draw();
};
el('legend').addEventListener('click', toggleFullRange);
if (el('errorLegend')) el('errorLegend').addEventListener('click', toggleFullRange);

function renderDevices(devices, preferredId) {
  state.devices = devices || [{ id: 'cpu', label: 'CPU', available: true }];
  state.deviceMap = Object.fromEntries(state.devices.map((item) => [item.id, item]));
  const select = el('device');
  let saved = '';
  try { saved = window.localStorage.getItem('dpanel.device') || ''; } catch (_) {}
  const current = preferredId || saved;
  select.innerHTML = '';
  state.devices.forEach((item) => {
    const option = document.createElement('option');
    option.value = item.id;
    option.textContent = item.label + (item.available || item.label.includes('离线') ? '' : '（不可用）');
    option.disabled = !item.available;
    select.appendChild(option);
  });
  const pick = (id) => id && state.deviceMap[id]?.available ? id : null;
  select.value = pick(current)
    || pick('cuda')
    || (state.devices.find((item) => item.available)?.id || 'cpu');
  onDeviceChange(true);
}

function onDeviceChange(applyDefaultThreads) {
  const item = state.deviceMap[el('device').value];
  if (!item) return;
  try { window.localStorage.setItem('dpanel.device', item.id); } catch (_) {}
  if (item.max_ncpu) el('ncpu').max = item.max_ncpu;
  if (applyDefaultThreads && item.default_ncpu) el('ncpu').value = item.default_ncpu;
  const labelEl = el('cpuLabel');
  if (labelEl) {
    labelEl.textContent = item.kind === 'remote' ? '远程 CPU 线程（建议 ≤2）' : 'CPU 线程';
  }
  const hint = el('deviceHint');
  if (hint) {
    if (item.kind === 'remote') {
      hint.textContent = '远程全GPU模式：装配、尾迹速度与稠密线性求解均在远程 GPU 执行，最小化服务器 CPU 占用';
    } else if (item.id === 'cuda') {
      hint.textContent = '本机混合模式：矩阵装配与尾迹速度在 CUDA GPU，线性求解在本机 CPU';
    } else {
      hint.textContent = '本机纯 CPU 模式';
    }
  }
}

el('device').addEventListener('change', () => onDeviceChange(true));
el('refreshDevices').addEventListener('click', async () => {
  const btn = el('refreshDevices');
  btn.disabled = true;
  btn.textContent = '检测中…';
  try {
    const data = await api('/api/devices?refresh=1');
    renderDevices(data.devices, el('device').value);
    logLine('已刷新计算设备列表（共 ' + (data.devices || []).filter((d) => d.available).length + ' 个可用）');
  } catch (error) {
    logLine('[错误] 刷新设备失败：' + error.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '刷新设备';
  }
});

function renderBenchmarks(items) {
  state.benchmarks = items || [];
  const select = el('benchmarkName');
  select.replaceChildren();
  const groups = new Map();
  state.benchmarks.forEach((item) => {
    const grpName = item.group || '基准';
    if (!groups.has(grpName)) groups.set(grpName, []);
    groups.get(grpName).push(item);
  });
  for (const [grpName, list] of groups.entries()) {
    const og = document.createElement('optgroup');
    og.label = grpName;
    list.forEach((item) => {
      og.appendChild(new Option(item.label, item.id));
    });
    select.appendChild(og);
  }
  el('loadBenchmark').disabled = !state.benchmarks.length;
}

async function boot() {
  try {
    const schema = await api('/api/schema');
    state.schema = schema.params || [];
    state.sections = cloneSections(schema.grass_defaults);
    state.bodySchema = schema.body_params || [];
    state.bodyDefaults = schema.body_defaults || {};
    el('ncpu').value = schema.solve_threads || 4;
    el('ncpu').max = schema.cpu_count || 128;
    renderDevices(schema.devices);
    renderBenchmarks(schema.benchmarks);
    await refreshRunHistory();
    state.parts = [{ kind: 'wing', name: '主翼', params: wingDefaults(), origin: [0, 0, 0] }];
    selectPart(0);
    renderParts(); renderEditor(); draw();
    el('server').textContent = '就绪 · runs: ' + (schema.runs || '').split(/[\\/]/).slice(-2).join('/');
    el('server').className = 'status ok';
    resize();
    await doBuild();
  } catch (error) {
    el('server').textContent = '无法连接：' + error.message;
    el('server').className = 'status bad';
  }
}
const inspectChoice = el('inspectMeshChoice');
const inspectStatus = el('inspectMeshStatus');
inspectChoice.addEventListener('change', () => {
  const mesh = inspectedMeshes.get(inspectChoice.value);
  inspectStatus.textContent = mesh
    ? `${mesh.geometry} · ${mesh.method} · ${mesh.faces.length} 半模面 · 仅预览`
    : '当前任务网格';
  if (mesh && state.tab !== 'mesh') document.querySelector('.tab[data-tab="mesh"]').click();
  draw();
});
function inspectMesh(mesh) {
  if (mesh.schema !== 'dpanel.mesh_inspection.v1' || mesh.half_model !== true ||
      typeof mesh.geometry !== 'string' || typeof mesh.method !== 'string' ||
      !Array.isArray(mesh.coordinates) || !mesh.coordinates.length ||
      !mesh.coordinates.every(p => Array.isArray(p) && p.length === 3 &&
        p.every(Number.isFinite) && p[1] >= 0) ||
      !Array.isArray(mesh.faces) || !mesh.faces.length ||
      !mesh.faces.every(f => Array.isArray(f) && f.length === 3 &&
        f.every(i => Number.isInteger(i) && i >= 0 && i < mesh.coordinates.length))) {
    throw new Error('需要一张有效的正半模检查网格');
  }
  const label = `${mesh.geometry} · ${mesh.method} · ${mesh.faces.length} 面`;
  const key = String(inspectedMeshes.size + 1);
  inspectedMeshes.set(key, mesh);
  inspectChoice.add(new Option(label, key));
  inspectChoice.value = key;
  inspectChoice.dispatchEvent(new Event('change'));
}

const inspectSample = el('inspectMeshSample');
async function loadInspectionSample(name) {
  if (!name) return;
  try {
    inspectMesh(await api('/api/mesh-inspection?sample=' + encodeURIComponent(name)));
  } catch (error) {
    inspectStatus.textContent = error.message;
  } finally {
    inspectSample.value = '';
  }
}
inspectSample.addEventListener('change', () => loadInspectionSample(inspectSample.value));
el('inspectCurrentGeometry').addEventListener('click', async (event) => {
  const button = event.currentTarget;
  if (!state.jobId) {
    inspectStatus.textContent = '请先生成几何。';
    return;
  }
  const targetFaces = el('contourTargetFaces');
  if (!targetFaces.reportValidity()) return;
  button.disabled = true;
  inspectStatus.textContent = '正在生成新网格…';
  try {
    inspectMesh(await api('/api/mesh-inspection', {
      job: state.jobId, target_faces: Number(targetFaces.value),
    }));
  } catch (error) {
    inspectStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
el('inspectMeshFiles').addEventListener('change', async (event) => {
  const files = Array.from(event.target.files);
  event.target.value = '';
  for (const file of files) {
    try {
      inspectMesh(JSON.parse(await file.text()));
    } catch (error) {
      inspectStatus.textContent = `${file.name}：${error.message}`;
    }
  }
});
async function loadMeshSamples() {
  try {
    const {samples} = await api('/api/mesh-inspection');
    for (const name of samples) inspectSample.add(new Option(name, name));
    const sample = new URLSearchParams(window.location.search).get('inspect');
    if (sample && samples.includes(sample)) {
      inspectSample.closest('details').open = true;
      await loadInspectionSample(sample);
    }
  } catch (error) {
    inspectStatus.textContent = error.message;
  }
}
boot();
loadMeshSamples();

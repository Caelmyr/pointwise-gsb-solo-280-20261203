const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const state = { library: [], tools: [], session: null, tool: 'original', frameKey: null, lastRecipe: null, finding: null, noticeTimer: null };
const groups = [
  ['Setup', ['original', 'fixture', 'texture']],
  ['Material measurements', ['motion', 'strain', 'trajectory', 'gauges', 'path']],
  ['Evidence', ['timing', 'footprints', 'return', 'pull-image']],
  ['Instrument checks', ['registration', 'clocks', 'drift', 'metrology', 'repeat']],
];

function on(id, event, handler) {
  ui[id].addEventListener(event, (...args) => Promise.resolve().then(() => handler(...args)).catch(error => showNotice(error.message, true)));
}

async function endpoint(path, options = {}) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error ?? `DrawPath returned ${response.status}.`);
  return result;
}

function requestJSON(path, body, method = 'POST') {
  return endpoint(path, { method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body) });
}

function prefix() { return `/api/cases/${state.session.case.id}`; }
function tool() { return state.tools.find(item => item.id === state.tool); }
function showNotice(message, error = false) {
  clearTimeout(state.noticeTimer);
  ui.notice.hidden = false;
  ui.notice.textContent = message;
  ui.notice.dataset.level = error ? 'error' : 'normal';
  state.noticeTimer = setTimeout(() => { ui.notice.hidden = true; }, error ? 8500 : 4100);
}

function options(select, rows, active) {
  select.replaceChildren(...rows.map(([key, title]) => new Option(title, key)));
  if (active !== undefined) select.value = active;
}

async function refreshLibrary() {
  state.library = await endpoint('/api/cases');
  options(ui['case-picker'], [['', 'Select a study'], ...state.library.map(row => [row.id, row.title])], state.session?.case.id ?? '');
}

function settingsDocument() {
  let result;
  try { result = JSON.parse(ui.settings.value || '{}'); }
  catch { throw new Error('Measurement settings must be valid JSON.'); }
  if (result === null || Array.isArray(result) || typeof result !== 'object') throw new Error('Measurement settings must be a JSON object.');
  return result;
}

function frameOptions() {
  return state.session.case.frames.map(frame => [frame.id, `${frame.id} · ${frame.elapsed_ms} ms`]);
}

function renderNav() {
  ui.operations.replaceChildren();
  if (!state.session) return;
  for (const [name, names] of groups) {
    const heading = document.createElement('div');
    heading.className = 'group-heading';
    heading.textContent = name;
    ui.operations.append(heading);
    for (const key of names) {
      const row = state.tools.find(entry => entry.id === key);
      if (!row) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('aria-current', String(state.tool === key));
      button.textContent = row.title;
      button.addEventListener('click', () => selectTool(key));
      ui.operations.append(button);
    }
  }
}

function selectTool(key) {
  state.tool = key;
  renderNav();
  const action = tool();
  ui['operation-title'].textContent = action.title;
  ui['operation-description'].textContent = action.description;
  const knobs = state.session.workspace.settings[key] ?? state.session.defaults[key] ?? {};
  ui.settings.value = JSON.stringify(knobs, null, 2);
  ui['frame-controls'].hidden = action.input_kind !== 'pair';
  ui['witness-controls'].hidden = !action.allows_separate_witness_case;
  if (action.input_kind === 'pair') {
    const list = frameOptions();
    options(ui.reference, list, knobs.reference ?? state.session.case.reference);
    options(ui.target, list, knobs.target ?? list.at(-1)?.[0]);
  }
  if (action.allows_separate_witness_case) {
    const together = state.library.filter(row => row.id !== state.session.case.id && row.specimen === state.session.case.specimen);
    options(ui.witness, [['', 'Witness attached to this study'], ...together.map(row => [row.id, row.title])]);
  }
  state.lastRecipe = null;
  ui.save.disabled = true;
  if (key === 'pull-image' && knobs.frame && state.frameKey !== knobs.frame) {
    ui['frame-picker'].value = knobs.frame;
    showFrame(knobs.frame).catch(error => showNotice(error.message, true));
  }
}

function showSaved(rows) {
  const list = ui['saved-list'];
  list.replaceChildren();
  if (!rows.length) { list.textContent = 'No saved findings yet'; return; }
  for (const entry of rows) {
    const button = document.createElement('button');
    button.type = 'button'; button.textContent = entry.name;
    button.addEventListener('click', () => openFinding(entry.id).catch(error => showNotice(error.message, true)));
    list.append(button);
  }
}

async function openCase(key) {
  state.session = await endpoint(`/api/cases/${key}`);
  const metadata = state.session.case;
  state.finding = null;
  ui.landing.hidden = true;
  ui.workspace.hidden = false;
  ui.result.hidden = true;
  ui['study-title'].textContent = metadata.title;
  ui['study-scope'].textContent = metadata.is_program_original ? 'Procedural teaching sample' : 'Native camera observations';
  ui['study-meta'].textContent = `${metadata.specimen} · ${metadata.frame_count} frames · ${metadata.sensor.width} × ${metadata.sensor.height} sensor`;
  ui['original-link'].href = `${prefix()}/original.zip`;
  ui['case-picker'].value = metadata.id;
  options(ui['frame-picker'], frameOptions(), metadata.reference);
  showSaved(state.session.saved_findings);
  selectTool('original');
  await showFrame(metadata.reference);
}

async function showFrame(key) {
  state.frameKey = key;
  const route = `${prefix()}/frames/${key}`;
  const frame = state.session.case.frames.find(item => item.id === key);
  const width = state.session.case.sensor.width;
  const height = state.session.case.sensor.height;
  ui['frame-original'].href = `${route}/original`;
  if (frame.support) ui['frame-support'].href = `${route}/coverage.png`;
  else ui['frame-support'].removeAttribute('href');
  ui['frame-description'].textContent = `${frame.elapsed_ms} ms · ${frame.grayscale_bits}-bit · ${frame.supported_native_pixels.toLocaleString()} observed pixels`;
  ui['native-point'].textContent = 'Select a pixel to read its original value.';
  const image = new Image();
  image.src = `${route}/preview.png`;
  await image.decode();
  if (state.frameKey !== key || route !== `${prefix()}/frames/${key}`) return;
  const canvas = ui['native-image'];
  const scale = width < 350 ? 2 : 1;
  canvas.width = width * scale; canvas.height = height * scale;
  const context = canvas.getContext('2d', {alpha: false});
  context.fillStyle = '#d6dfdd'; context.fillRect(0, 0, canvas.width, canvas.height);
  context.imageSmoothingEnabled = false;
  context.drawImage(image, frame.roi[0] * scale, frame.roi[1] * scale, image.width * scale, image.height * scale);
}

function setResultActions(id) {
  ui['finding-actions'].hidden = !id;
  if (!id) return;
  ui['export-table'].href = `/api/findings/${id}/table.csv`;
  ui['export-evidence'].href = `/api/findings/${id}/evidence.zip`;
}

function memoBlocks(record) {
  const obs = record.observations; const id = record.measurement.id;
  const percent = value => value == null ? 'Unavailable' : `${(value * 100).toFixed(2)}%`;
  if (id === 'original') return [['Detector code', obs.original_grayscale_code ?? 'Unavailable'], ['Native position', obs.native_point_xy.join(', ')], ['Original support', obs.coverage]];
  if (id === 'fixture') return [['Fixture status', obs.status], ['Fit residual', `${obs.fit.weighted_rms.toFixed(4)} mm`], ['Held markers', obs.held_out_markers.length]];
  if (id === 'texture') return [['Two-axis support', percent(obs.native_two_axis_fraction)], ['Subset width', `${obs.subset_side_px} px`]];
  if (id === 'motion') return [['Measured subsets', obs.directly_observed_points], ['Requested subsets', obs.intended_subsets], ['Largest motion', `${obs.maximum_measured_displacement_mm ?? 'Unavailable'} mm`]];
  if (id === 'strain') return [['Measured patches', obs.physical_statistics.measured_patch_count], ['Median axial strain', percent(obs.physical_statistics.axial_strain_p10_median_p90[1])]];
  if (id === 'trajectory') return [['Material points', obs.material_point_paths.length], ['Native exposures', obs.actual_exposure_order.length], ['Measured matches', obs.status_counts.measured ?? 0]];
  if (id === 'gauges') return obs.gauges.map(row => [row.id, percent(row.measured_strain_bounds[1])]);
  if (id === 'path') return obs.native_material_regions.map(row => [row.id, percent(row.observed_extrema_only?.greatest_observed_axial_strain)]);
  if (id === 'timing') return [['Fixed overhead', `${obs.timing_model.fixed_time_ms.toFixed(3)} ms`], ['Per row', `${obs.timing_model.additional_time_per_row_ms.toFixed(4)} ms`], ['Held result', obs.readout_fit_status]];
  if (id === 'footprints') return obs.region_footprint_reports.map(row => [row.id, `${row.full_footprint_qualified} supported exposures`]);
  if (id === 'registration') return [['Paired sensor sites', obs.paired_native_pixel_count], ['Original overlap', percent(obs.paired_original_fraction)]];
  if (id === 'clocks') return [['Clock status', obs.status], ['Clock fit residual', `${obs.clock_fit.fitted_residual_sigma_ns} ns`]];
  if (id === 'drift') return [['Camera visits', obs.camera_pose_review.length], ['Maximum drift', `${obs.maximum_projected_drift_over_measured_visits_mm ?? 'Unavailable'} mm`]];
  if (id === 'metrology') return [['Held witness status', obs.status], ['Original references', obs.held_native_reference_measurements.length]];
  if (id === 'repeat') return obs.site_repeat_results.map(row => [row.material_region, row.result]);
  if (id === 'pull-image') return obs.actual_material_span_witnesses.map(row => [row.material_track, row.optical_result]);
  return obs.material_positions.map(row => [row.id, row.later_pull_result]);
}

function showResult(result, image, finding = null) {
  ui.result.hidden = false;
  ui['result-title'].textContent = finding?.name ?? result.measurement.title;
  ui['result-caption'].textContent = result.measurement.decision;
  ui['result-view'].src = image;
  ui['result-summary'].replaceChildren(...memoBlocks(result).map(([label, value]) => {
    const card = document.createElement('section');
    const name = document.createElement('span'); name.textContent = label;
    const text = document.createElement('strong'); text.textContent = value;
    card.append(name, text); return card;
  }));
  ui['result-details'].textContent = JSON.stringify(result, null, 2);
  setResultActions(finding?.id);
}

function recipe() {
  const controls = settingsDocument();
  const chosen = tool();
  if (chosen.input_kind === 'frame' || chosen.input_kind === 'sample') controls.frame = state.frameKey;
  if (chosen.input_kind === 'pair') { controls.reference = ui.reference.value; controls.target = ui.target.value; }
  return { operation: state.tool, settings: controls, independent_case: chosen.allows_separate_witness_case ? ui.witness.value || null : null };
}

async function measureRun() {
  const submitted = recipe();
  const current = prefix();
  ui.measure.disabled = true;
  ui.save.disabled = true;
  try {
    const result = await requestJSON(`${current}/measure`, submitted);
    if (prefix() !== current || state.tool !== submitted.operation) return;
    state.lastRecipe = submitted;
    state.finding = null;
    showResult(result.result, `data:image/png;base64,${result.preview_png_base64}`);
    ui.save.disabled = false;
    showNotice('Measurement complete');
  } finally { ui.measure.disabled = false; }
}

async function openFinding(id) {
  const found = await endpoint(`/api/findings/${id}`);
  if (state.session?.case.id !== found.case_id) await openCase(found.case_id);
  state.finding = found;
  selectTool(found.operation);
  ui.settings.value = JSON.stringify(found.settings, null, 2);
  showResult(found.result, `/api/findings/${found.id}/view.png`, found);
}

async function teaching() {
  const result = await endpoint('/api/cases/demo', {method: 'POST'});
  await refreshLibrary(); await openCase(result.case.id);
}

on('demo', 'click', teaching);
on('landing-demo', 'click', teaching);
on('case-picker', 'change', async () => { if (ui['case-picker'].value) await openCase(ui['case-picker'].value); });
on('frame-picker', 'change', () => showFrame(ui['frame-picker'].value));
on('native-image', 'click', async event => {
  const rect = event.currentTarget.getBoundingClientRect();
  const expected = state.session.case.sensor;
  const x = Math.min(expected.width - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * expected.width)));
  const y = Math.min(expected.height - 1, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * expected.height)));
  const read = await endpoint(`${prefix()}/frames/${state.frameKey}/point?x=${x}&y=${y}`);
  ui['native-point'].textContent = `(${x}, ${y}) · ${read.adc ?? 'Unavailable'}${read.adc == null ? '' : ' ADU'} · ${read.state}`;
  if (state.tool === 'original') ui.settings.value = JSON.stringify({...settingsDocument(), column: x, row: y}, null, 2);
});
on('measure', 'click', measureRun);
on('save', 'click', async () => {
  if (!state.lastRecipe) return;
  const saved = await requestJSON(`${prefix()}/save`, state.lastRecipe);
  const all = await endpoint(`/api/findings?case=${state.session.case.id}`);
  showSaved(all); state.finding = saved;
  showResult(saved.result, `/api/findings/${saved.id}/view.png`, saved);
  showNotice('Saved with the original images and settings');
});
on('save-controls', 'click', async () => {
  const workspace = state.session.workspace;
  state.session.workspace = await requestJSON(`${prefix()}/workspace`, {revision: workspace.revision,
    settings: {...workspace.settings, [state.tool]: settingsDocument()}}, 'PUT');
  showNotice('Work settings saved');
});
on('reproduce', 'click', async () => {
  if (!state.finding) return;
  await endpoint(`/api/findings/${state.finding.id}/reproduce`, {method: 'POST'});
  showNotice('Matched the saved finding using its original images');
});
on('show-import', 'click', () => ui['import-dialog'].showModal());
on('cancel-import', 'click', () => ui['import-dialog'].close());
on('import-kind', 'change', () => {
  const typed = ui['import-kind'].value === 'typed';
  ui['typed-controls'].hidden = !typed;
  ui['typed-sidecard'].required = typed;
});
on('import-form', 'submit', async event => {
  event.preventDefault();
  const data = new FormData(event.currentTarget);
  const kind = data.get('kind');
  const evidence = kind === 'evidence';
  data.delete('kind');
  if (kind !== 'typed') data.delete('metadata');
  const route = evidence ? '/api/exchange' : kind === 'typed' ? '/api/cases/typed' : '/api/cases';
  const result = await endpoint(route, {method: 'POST', body: data});
  ui['import-dialog'].close(); event.currentTarget.reset();
  await refreshLibrary();
  if (evidence) await openFinding(result.id); else await openCase(result.case.id);
  showNotice('Imported original evidence');
});

Promise.all([endpoint('/api/operations'), refreshLibrary()]).then(([catalog]) => {
  state.tools = catalog;
  renderNav();
}).catch(error => showNotice(error.message, true));

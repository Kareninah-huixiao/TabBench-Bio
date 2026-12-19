const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const { test } = require('node:test');
const root = path.join(__dirname, '../src/tabbench_bio/web/js');
const app = fs.readFileSync(path.join(root, 'app.js'), 'utf8').replace('main().catch(showLoadError);', '');
const datasets = fs.readFileSync(path.join(root, 'datasets.js'), 'utf8');

function context(page, search = '', identity = {}) {
  const elements = {};
  const ctx = vm.createContext({
    URL, URLSearchParams, console,
    document: { currentScript: {src: 'https://tabbench-bio.eu/js/app.js'}, body: { dataset: { page, ...identity } }, getElementById: id =>
      elements[id] ||= { value: '', options: [], style: {setProperty() {}}, addEventListener() {},
        removeAttribute(name) { delete this[name]; } },
      querySelector: selector => elements[selector] ||= {} },
    location: { href: `https://tabbench-bio.eu/${page}.html${search}`, pathname: `/${page}.html`, search,
      replace(url) { this.replaced = url; }, assign(url) { this.assigned = url; } },
  });
  ctx.history = { replaceState(_state, _title, url) {
    const parsed = new URL(url, ctx.location.href);
    Object.assign(ctx.location, {href: parsed.href, pathname: parsed.pathname, search: parsed.search});
  } };
  ctx.window = ctx;
  vm.runInContext(app, ctx);
  return { ctx, elements };
}

test('detail URLs use the published model and dataset slugs', () => {
  const { ctx } = context('model');
  assert.equal(vm.runInContext('detailPageUrl("model", "RF")', ctx), 'https://tabbench-bio.eu/models/rf/');
  assert.equal(vm.runInContext('detailPageUrl("model", "custom/α")', ctx), 'https://tabbench-bio.eu/models/custom/');
  assert.equal(vm.runInContext('detailPageUrl("dataset", "x~2F?&")', ctx), 'https://tabbench-bio.eu/datasets/x-2f/');
});

test('legacy model links redirect to the matching page and retain control settings', async () => {
  const { ctx } = context('models', '?model=RF&p=2000&compare=XT');
  await vm.runInContext('main()', ctx);
  assert.equal(ctx.location.replaced, 'https://tabbench-bio.eu/models/rf/?p=2000&compare=XT');
});

test('dataset details show the task type and preserve filters and budgets', async () => {
  const { ctx, elements } = context('dataset', '?p=2000&metric=f1_macro', {entityId: 'GEO-X'});
  vm.runInContext(datasets, ctx);
  ctx.fetch = async url => {
    assert.equal(url, 'https://tabbench-bio.eu/data/datasets/scores.json');
    return {ok: true, json: async () => ({dataset_id: 'GEO-X', scores: []})};
  };
  vm.runInContext(`DATA = {
    datasets: [{dataset_id: 'GEO-X', display_name: 'Example dataset', modality: 'Gene expression',
      task: 'Classification', problem_type: 'multiclass', target: 'Diagnosis', source: 'geo', repositories: {GEO: null},
      scores_file: 'scores.json', default_cell: 'ref', metrics: [{key: 'f1_macro', label: 'Macro-F1'}]}],
    models: {}, cell_options: [{id: 'ref', feature_cap: 2000, n_train: 100}]
  };
  setOptions = (select, options, value) => { select.value = String(value); };
  datasetCells = () => DATA.cell_options;
  loadExternalScript = async () => {};
  renderDatasetCharts = () => {};`, ctx);
  await vm.runInContext('initializeDatasetDetail()', ctx);
  assert.equal(ctx.location.replaced, undefined);
  assert.equal(elements['detail-title'].textContent, 'Example dataset');
  assert.equal(elements['detail-task'].textContent, 'Multiclass classification');
  assert.equal(elements['detail-source'].innerHTML, '');
  vm.runInContext(`DATA.datasets[0].source_links = {
    GSE1: 'https://example.org/1', 'Study & cohort': 'https://example.org/2?a=1&b=2'
  };`, ctx);
  await vm.runInContext('initializeDatasetDetail()', ctx);
  assert.match(elements['detail-source'].innerHTML, /href="https:\/\/example.org\/1"[^>]*>GSE1 ↗/);
  assert.match(elements['detail-source'].innerHTML, /2\?a=1&amp;b=2"[^>]*>Study &amp; cohort ↗/);
  assert.equal(vm.runInContext('sourceLinks({GEO: "https://example.org/"})', ctx),
    '<a class="source-link" href="https://example.org/" target="_blank" rel="noreferrer">GEO ↗</a>');
  assert.equal(vm.runInContext('datasetLink("GEO-Y")', ctx), 'https://tabbench-bio.eu/datasets/geo-y/?p=2000&metric=f1_macro');
});

test('Clinical filters overlap existing modalities without duplicating datasets', () => {
  const { ctx } = context('datasets');
  vm.runInContext(datasets, ctx);
  vm.runInContext(`
    DATA = { datasets: [
      {dataset_id: "a", display_name: "A", modality: "Gene expression", modalities: ["Gene expression", "Clinical"],
       repositories: {TCGA: "https://example.org/tcga", GEO: "https://example.org/geo"}, source_links: {GSE123: "https://example.org/123"}},
      {dataset_id: "b", display_name: "B", modality: "Gene expression", repositories: {GEO: "https://example.org/geo"}},
      {dataset_id: "c", display_name: "C", modality: "Other", modalities: ["Other", "Clinical"], repositories: {PRIDE: "https://example.org/pride"}}
    ] };
    byId("dataset-sort").value = "display_name";
  `, ctx);
  function ids(modality) {
    ctx.filterModality = modality;
    return vm.runInContext('byId("dataset-modality").value = filterModality; filteredDatasetRows().map(r => r.dataset_id).join("")', ctx);
  }
  assert.equal(ids(""), "abc");
  assert.equal(ids("Clinical"), "ac");
  assert.equal(ids("Gene expression"), "ab");
  vm.runInContext('byId("dataset-source").value = "GEO"', ctx);
  assert.equal(ids(""), "ab");
  assert.equal(ids("Clinical"), "a");
  vm.runInContext('byId("dataset-source").value = "PRIDE"', ctx);
  assert.equal(ids("Clinical"), "c");
  vm.runInContext('byId("dataset-source").value = ""; byId("dataset-search").value = "gse123"', ctx);
  assert.equal(ids(""), "a");
});

test('model switching navigates to the selected card while retaining controls', async () => {
  const { ctx, elements } = context('model', '?p=2000&compare=XT', {entityId: 'RF'});
  await vm.runInContext(`
    DATA = { models: {RF: { id: 'RF', display: 'Random Forest', category: 'Tree-based',
        source_url: 'https://github.com/scikit-learn/scikit-learn' },
        XT: { id: 'XT', display: 'Extra Trees', category: 'Tree-based', source_url: null }},
      domains: [], domain_elo: [], model_card_coverage: [],
      cell_options: [{id: 'ref', feature_cap: 2000}], meta: {reference_cell: 'ref'}, reference: [] };
    setOptions = (select, options, current) => { select.value = String(current); };
    loadModelDetail = async () => {};
    initializeModelCard();
  `, ctx);
  assert.equal(elements['model-card-model'].value, 'RF');
  assert.equal(elements['model-card-comparator'].value, 'XT');
  assert.equal(elements['model-card-cap'].value, '2000');
  assert.equal(elements['model-card-source'].href, 'https://github.com/scikit-learn/scikit-learn');
  assert.equal(elements['model-card-source'].hidden, false);
  elements['model-card-model'].value = 'XT';
  elements['model-card-model'].onchange();
  assert.equal(ctx.location.assigned, 'https://tabbench-bio.eu/models/xt/?p=2000&compare=XT');
  ctx.document.body.dataset.entityId = 'XT';
  vm.runInContext('renderModelCard()', ctx);
  assert.equal(elements['model-card-source'].hidden, true);
  assert.equal(elements['model-card-source'].href, undefined);
  assert.equal(elements['model-card-name'].textContent, 'Extra Trees');
  elements['model-card-model'].value = 'RF';
  elements['model-card-model'].onchange();
  assert.equal(ctx.location.assigned, 'https://tabbench-bio.eu/models/rf/?p=2000&compare=XT');
  ctx.document.body.dataset.entityId = 'RF';
  vm.runInContext('delete DATA.models.RF.source_url', ctx);
  assert.throws(() => elements['model-card-model'].onchange(), /Missing source_url for model RF/);
});

test('missing reference results are not replaced by the first model', () => {
  const { ctx } = context('model');
  vm.runInContext(`DATA = {
    models: {RF: {id: 'RF', display: 'Random Forest', source_url: null}}, reference: []
  };`, ctx);
  assert.throws(() => vm.runInContext('initializeModelCard()', ctx), /model_id/);
});

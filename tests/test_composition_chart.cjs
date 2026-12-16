const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { test } = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/tabbench_bio/web/js/app.js'), 'utf8')
  .replace('main().catch(showLoadError);', '');

function composition(datasets) {
  const chart = { querySelectorAll: () => [], removeAllListeners() {}, on() {} };
  const context = vm.createContext({
    URL, datasets,
    document: {
      currentScript: { src: 'https://tabbench-bio.eu/js/app.js' },
      body: { classList: { contains: () => false } },
      getElementById: () => chart,
    },
    window: { matchMedia: () => ({ matches: false }) },
    Plotly: { async react(target, traces, layout) { Object.assign(target, { traces, layout }); } },
  });
  vm.runInContext(source, context);
  vm.runInContext('DATA = { datasets }; renderComposition();', context);
  return structuredClone({ traces: chart.traces, layout: chart.layout });
}

test('composition stacks each dataset once by modality and registry problem type', () => {
  const { traces, layout } = composition([
    { modality: 'A', task: 'Classification', problem_type: 'binary' },
    { modality: 'A', task: 'Classification', problem_type: 'multiclass' },
    { modality: 'B', task: 'Classification', problem_type: 'multiclass' },
    { modality: 'A', task: 'Regression', problem_type: 'regression' },
  ]);
  assert.equal(layout.barmode, 'stack');
  assert.deepEqual(traces[0].y, ['B', 'A']);
  assert.deepEqual(traces.map(t => [t.name, t.x]), [
    ['Binary classification (1)', [0, 1]],
    ['Multiclass classification (2)', [1, 1]],
    ['Regression (1)', [0, 1]],
  ]);
  assert.deepEqual(traces[0].text, ['', '1']);
});

test('older and custom datasets remain visible without an inferred class count', () => {
  const { traces } = composition([
    { modality: 'A', task: 'Classification' },
    { modality: 'A', task: 'Classification', problem_type: 'classification' },
  ]);
  assert.deepEqual(traces.map(t => t.name), ['Classification (2)']);
});

test('Clinical has a separate bar and each task counts once in the legend', () => {
  const { traces } = composition([
    { modality: 'A', modalities: ['A', 'Clinical'], problem_type: 'binary' },
    { modality: 'A', problem_type: 'binary' },
  ]);
  assert.deepEqual(traces[0].y, ['Clinical', 'A']);
  assert.deepEqual(traces[0].x, [1, 2]);
  assert.equal(traces[0].name, 'Binary classification (2)');
});

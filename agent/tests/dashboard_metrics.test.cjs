const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const m = require('../src/api/static/metrics.js');
const reward = { key: 'reward', label: 'Reward', format: 'number', direction: 'maximize', display_order: 1, leaderboard_priority: 1, unit: 'points' };
const latency = { key: 'latency', label: 'Latency', format: 'number', direction: 'minimize', display_order: 0, leaderboard_priority: 3, unit: 'ms' };
const display = { key: 'observations', label: 'Observations', format: 'number', direction: 'none', display_order: 2, leaderboard_priority: null };
const definitions = [reward, display, latency];
const record = (id, metrics = {}) => ({ id, name: id, metrics, status: 'SUCCESS', updated_at: '2026-01-01T00:00:00Z', created_at: '2026-01-01T00:00:00Z' });

test('formatting preserves percentage points, zero, units and missing values', () => {
  assert.equal(m.formatMetric(98.7, { format: 'percentage' }, 'en-US'), '98.7%');
  assert.equal(m.formatMetric(1234.567, latency, 'en-US'), '1,234.57 ms');
  assert.equal(m.formatMetric(0, reward, 'en-US'), '0 points');
  for (const missing of [undefined, null, NaN, Infinity]) assert.equal(m.formatMetric(missing, reward), '—');
  const hostile = { ...reward, key: '\"<key>', label: '<img src=x>', description: '\" onmouseover=\"bad', unit: '<script>' };
  const markup = m.metricMarkup(record('a', { [hostile.key]: 1 }), [hostile]);
  assert.ok(!markup.includes('<img') && !markup.includes('<script>'));
  assert.ok(markup.includes('&quot;&lt;key&gt;') && markup.includes('&quot; onmouseover=&quot;bad'));
  assert.deepEqual(m.orderedDefinitions(definitions).map(d => d.key), ['latency', 'reward', 'observations']);
});

test('ranking follows priorities and directions with deterministic ties and missing last when reversed', () => {
  const records = [record('z', { reward: 8, latency: 2 }), record('b', { reward: 9, latency: 3 }), record('a', { reward: 9, latency: 3 }), record('c', { reward: 9, latency: 1 }), record('missing', { latency: 0 }), record('zero', { reward: 0 })];
  assert.deepEqual([...records].sort((a,b) => m.compareRank(a,b,definitions)).map(r=>r.id), ['c','a','b','z','zero','missing']);
  assert.deepEqual([...records].sort((a,b) => m.compareRank(a,b,definitions,true)).map(r=>r.id), ['zero','z','a','b','c','missing']);
  for (const reverse of [false, true]) {
    assert.ok(m.compareMetric(record('a'), record('b', { latency: 0 }), latency, reverse) > 0);
    assert.ok(m.compareMetric(record('a'), record('b', { reward: 0 }), reward, reverse) > 0);
  }
  assert.ok(m.eligible(record('a', { reward: 0 }), definitions));
  assert.ok(!m.eligible(record('a', { observations: 50 }), definitions));
  assert.ok(!m.eligible(records[0], []));
  assert.equal(m.primaryDefinition([]), null);
});

test('plot preparation keeps generations, omits missing endpoints and selects maximize/minimize winners', () => {
  const nodes = [record('a', {reward:0}), record('missing'), record('c', {reward:10}), record('d', {reward:10})].map((data,index) => ({data, depth:index+1}));
  const links = nodes.slice(1).map((target,i) => ({source:nodes[i],target}));
  const plot = m.preparePlot(nodes,links,definitions);
  assert.deepEqual(plot.points.map(n=>n.depth), [1,3,4]);
  assert.equal(plot.links.length,1);
  assert.equal(plot.links[0].source.data.id,'c');
  assert.equal(plot.winner.data.id,'c');
  assert.equal(plot.maximumGeneration,3);
  assert.equal(plot.accessibleName,'Reward (points) by experiment generation. Higher is better.');
  assert.equal(m.pointLabel(nodes[0], reward),'a, generation 0, Reward: 0 points');
  assert.equal(m.preparePlot(nodes,links,[{...reward,direction:'minimize'}]).winner.data.id,'a');
  for (const points of [[nodes[0]], [nodes[2],nodes[3]]]) {
    const domain=m.preparePlot(points,[],definitions).yDomain;
    assert.ok(domain[0] < points[0].data.metrics.reward && domain[1] > points[0].data.metrics.reward);
  }
  const empty=m.preparePlot(nodes,links,[]);
  assert.equal(empty.winner,null);
  assert.deepEqual(empty.points,[]);
  assert.equal(empty.emptyTitle,'No primary metric configured');
  assert.match(m.preparePlot([nodes[1]],[],definitions).emptyTitle,/Reward/);
});

// Execute the actual Dashboard script against a small DOM boundary, without a browser or CDN.
function dashboard(payloads) {
  const elements = new Map();
  const element = () => ({ innerHTML:'', textContent:'', open:false, classList:{add(){},toggle(){},contains(){return false;}}, setAttribute(){}, removeAttribute(){}, addEventListener(){}, querySelector(){return element();}, querySelectorAll(){return [];} });
  const get = key => { if (!elements.has(key)) elements.set(key,element()); return elements.get(key); };
  const requests=[], listeners={}, timers=[];
  const context = vm.createContext({ Intl, Date, Set, Map, Error, console,
    document:{querySelector:get,querySelectorAll:()=>[],body:element(),documentElement:element()},
    window:{ DashboardMetrics:m, matchMedia:()=>({matches:false,addEventListener(){}}), location:{pathname:'/cost-evolution'}, addEventListener(){},setInterval(){},clearTimeout(){},setTimeout(fn){timers.push(fn);} },
    customElements:{whenDefined:async()=>{}},
    fetch:async url=>{requests.push(url); const data=payloads[url]; return {ok:data!==undefined,status:data===undefined?500:200,json:async()=>data};},
    EventSource:class {addEventListener(name,fn){listeners[name]=fn;}},
  });
  vm.runInContext(fs.readFileSync(require.resolve('../src/api/static/dashboard.js'),'utf8'),context);
  return {context,elements,requests,listeners,timers,run:code=>vm.runInContext(code,context)};
}
const settle = () => new Promise(resolve=>setImmediate(resolve));
test('actual renderers use catalog metadata, stable winner, generic details and shared SSE reload', async () => {
  const records=[record('best',{reward:10,latency:4,observations:2}),record('other',{reward:0,latency:1})];
  const app=dashboard({'/api/experiment-metrics':definitions,'/api/experiment-statuses':[{status:'SUCCESS',label:'Success',tone:'success'}],'/api/experiments':records,'/api/experiments/best':{experiment:records[0],researcher_jobs:[],developer_jobs:[]}});
  await settle();
  assert.equal(app.run('state.view'),'evolution');
  assert.match(app.elements.get('#kanban-board').innerHTML,/Observations/);
  const html=app.elements.get('#leaderboard-view').innerHTML;
  assert.ok(html.indexOf('Latency')<html.indexOf('Reward'));
  assert.ok(!html.includes('data-leaderboard-sort="metric:observations"'));
  app.run('setLeaderboardSort("metric:reward"); setLeaderboardSort("metric:reward")');
  assert.match(app.elements.get('#leaderboard-view').innerHTML, /aria-label="Winner">🏆/);
  await app.run('showExperimentDetail("best")');
  assert.match(app.elements.get('#detail-content').innerHTML,/10 points/);
  assert.match(app.elements.get('#detail-content').innerHTML,/Observations/);
  app.listeners['experiments.results-changed']();
  await app.timers.pop()();
  for(const url of ['/api/experiment-metrics','/api/experiment-statuses','/api/experiments']) assert.equal(app.requests.filter(r=>r===url).length,2);
});
test('catalog load failure retains consistent state and surfaces existing refresh error', async () => {
  const app=dashboard({'/api/experiment-statuses':[],'/api/experiments':[record('a')]});
  await settle();
  assert.equal(app.run('state.experiments.length'),0);
  assert.equal(app.elements.get('#refresh-status').textContent,'Refresh failed');
  assert.equal(app.elements.get('#error').textContent,'Request failed: 500');
});

test('evolution renderer uses prepared plot data, escaped metadata and accessible point labels', async () => {
  const app=dashboard({'/api/experiment-metrics':definitions,'/api/experiment-statuses':[],'/api/experiments':[]});
  await settle();
  const attributes=[];
  // Only the D3 selection/scale boundary is stubbed; production render code computes content.
  const selection = (data=[]) => new Proxy({}, {get(_,key) {
    if(key==='data') return values=>selection(values);
    if(key==='filter') return predicate=>selection(data.filter(predicate));
    if(key==='attr' || key==='text') return (name,value)=>{
      if(key==='attr') attributes.push([name,typeof value==='function' ? data.map(value) : value]);
      return selection(data);
    };
    return ()=>selection(data);
  }});
  const scale=()=>{const fn=value=>value; for(const key of ['domain','range','nice']) fn[key]=()=>fn; return fn;};
  app.context.window.d3={scaleLinear:scale,select:()=>selection(),range:n=>Array.from({length:n},(_,i)=>i),axisLeft:()=>selection(),axisBottom:()=>selection(),format:()=>String};
  const hostile={...reward,label:'Reward <img>',unit:'<unit>'};
  app.context.chartDefinitions=[hostile];
  const nodes=[{data:record('zero',{reward:0}),depth:1},{data:record('missing'),depth:2},{data:record('winner',{reward:9}),depth:3}];
  app.context.chartHierarchy={descendants:()=>[{},...nodes],links:()=>[{source:nodes[0],target:nodes[1]},{source:nodes[1],target:nodes[2]}]};
  app.run('state.definitions=chartDefinitions; renderMetricEvolution(chartHierarchy)');
  const html=app.elements.get('#lineage-content').innerHTML;
  assert.match(html,/id="metric-evolution-chart"/);
  assert.match(html,/Reward &lt;img&gt; \(&lt;unit&gt;\) by experiment generation/);
  assert.ok(html.indexOf('data-experiment-id="winner"')<html.indexOf('data-experiment-id="zero"'));
  assert.ok(!html.includes('data-experiment-id="missing"'));
  assert.ok(attributes.some(([name,values])=>name==='aria-label' && Array.isArray(values) && values.includes('zero, generation 0, Reward <img>: 0 <unit>')));
  app.run('state.definitions=[]; renderMetricEvolution(chartHierarchy)');
  assert.match(app.elements.get('#lineage-content').innerHTML,/No primary metric configured/);
  assert.ok(!app.elements.get('#lineage-content').innerHTML.includes('🏆'));
});

// Python's cross-layer fixtures invoke this case with actual API response JSON.
// Ordinary Node runs remain self-contained; no generated fixture is committed.
if (process.env.METRIC_API_FIXTURE) test('serialized API profile drives production formatting, ranking and plot helpers', () => {
  const {profile, definitions: catalog, experiments, ids} = JSON.parse(fs.readFileSync(process.env.METRIC_API_FIXTURE, 'utf8'));
  assert.equal(experiments.length, ids.length);
  const ordered = [...experiments].sort((a, b) => m.compareRank(a, b, catalog));
  const nodes = ids.map((id, index) => ({data: experiments.find(item => item.id === id), depth: index + 1}));
  const plot = m.preparePlot(nodes, nodes.slice(1).map((target, index) => ({source: nodes[index], target})), catalog);
  if (profile === 'empty') {
    assert.deepEqual(catalog, []);
    assert.deepEqual(experiments[0].metrics, {});
    assert.equal(m.eligible(experiments[0], catalog), false);
    assert.equal(m.metricMarkup(experiments[0], catalog), '');
    assert.equal(plot.winner, null);
    assert.equal(plot.emptyTitle, 'No primary metric configured');
    return;
  }
  assert.deepEqual(ordered.map(item => item.id), [ids[2], ids[1], ids[0]]);
  assert.equal(m.primaryDefinition(catalog).direction, profile === 'custom' ? 'maximize' : 'minimize');
  assert.equal(plot.points.length, 3);
  assert.equal(plot.links.length, 2);
  assert.ok(plot.winner.data.metrics[m.primaryDefinition(catalog).key] === (profile === 'custom' ? 10 : 0));
  assert.ok(experiments.every(item => m.eligible(item, catalog)));
  const markup = m.metricMarkup(nodes[2].data, catalog);
  for (const definition of catalog) assert.ok(markup.includes(`data-metric-key="${definition.key}"`));
  if (profile === 'custom') {
    assert.deepEqual(m.orderedDefinitions(catalog).map(item => item.key), ['latency', 'reward', 'observations']);
    assert.equal(m.formatMetric(nodes[2].data.metrics.reward, m.primaryDefinition(catalog), 'en-US'), '10 points');
    assert.equal(m.rankedDefinitions(catalog).length, 2);
    assert.equal(plot.accessibleName, 'Reward (points) by experiment generation. Higher is better.');
  } else {
    assert.equal(catalog.length, 5);
    assert.equal(m.primaryDefinition(catalog).key, 'mean_total_cost');
    assert.ok(catalog.every(item => item.minimum === 0));
    const fill = catalog.find(item => item.key === 'mean_fill_rate_percentage');
    assert.equal(fill.maximum, 100);
    assert.equal(m.formatMetric(nodes[1].data.metrics[fill.key], fill, 'en-US'), '98.7%');
  }
});

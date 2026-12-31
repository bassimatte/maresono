import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

// Exercise the real tracker without loading Umami or sending events.
function tracker(path) {
  const html = readFileSync(new URL(path, import.meta.url), 'utf8');
  const start = html.indexOf('const MARESONO_ANALYTICS_HOST');
  const end = html.indexOf('function analyticsPreset', start);
  assert.ok(start >= 0 && end > start);
  const events = [];
  const window = {};
  let onLoad;
  const script = {dataset: {}, addEventListener(type, fn) { if (type === 'load') onLoad = fn; }};
  const document = {querySelector: () => null, createElement: () => script, head: {appendChild() {}}};
  const track = runInNewContext(html.slice(start, end) + '\ninitAnalytics(); trackUsage;', {
    location: new URL('https://bassimatte.github.io/maresono/'), document, window,
    navigator: {}, errorMonitor: {action() {}},
  });
  function load() {
    window.umami = {track: (name, data) => events.push([name, {...data}])};
    onLoad();
  }
  return {events, track, load};
}

for (const path of ['docs/index.html', 'engine/static/index.html']) {
  test(path + ' preserves all three milestones through the pending queue', () => {
    const {events, track, load} = tracker(path);
    const context = {preset: 'calma'};
    for (const duration of ['30s', '2m', '5m']) {
      track('listening_reached', {...context, duration, filename: 'private'});
    }
    assert.equal(events.length, 0);
    load();
    assert.deepEqual(events, ['30s', '2m', '5m'].map(t => ['maresono_listening_reached_' + t, context]));
    track('listening_reached', {...context, duration: 'private'});
    assert.ok(!JSON.stringify(events).includes('private'));
  });
  test(path + ' keeps the portfolio click with no constant placement', () => {
    const {events, track, load} = tracker(path);
    load();
    track('portfolio_opened', {placement: 'about'});
    assert.deepEqual(events, [['maresono_portfolio_opened', {}]]);
  });
}

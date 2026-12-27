import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createSupportPrompt } from '../docs/support.mjs';

const DAY_MS = 24 * 60 * 60 * 1000;

function setup(t) {
  let stored = null;
  let now = Date.UTC(2026, 0, 1);
  let idle = true;
  let writable = true;
  t.mock.method(Date, 'now', () => now);
  globalThis.localStorage = {
    getItem: () => stored,
    setItem: (_key, value) => {
      if (!writable) throw new Error('Storage disabled');
      stored = value;
    },
  };
  globalThis.document = { visibilityState: 'visible', activeElement: null };
  t.after(() => {
    delete globalThis.localStorage;
    delete globalThis.document;
  });
  const controls = new Map(
    ['later', 'optout', 'open'].map(action => [`[data-support-${action}]`, new EventTarget()]),
  );
  const panel = {
    hidden: true,
    contains: element => [...controls.values()].includes(element),
    querySelector: selector => controls.get(selector),
  };

  return {
    panel,
    prompt: createSupportPrompt(panel, () => idle),
    advanceDays: days => { now += days * DAY_MS; },
    setIdle: value => { idle = value; },
    disableWrites: () => { writable = false; },
    action: name => controls.get(`[data-support-${name}]`).dispatchEvent(new Event('click')),
    focusAction: name => { document.activeElement = controls.get(`[data-support-${name}]`); },
  };
}

test('the first prompt needs meaningful use and waits until the player is idle and visible', t => {
  const { panel, prompt, setIdle } = setup(t);
  prompt.recordListening(599);
  prompt.recordExport();
  prompt.show();
  assert.equal(panel.hidden, true);
  prompt.recordListening(1);
  setIdle(false);
  prompt.show();
  assert.equal(panel.hidden, true);
  setIdle(true);
  document.visibilityState = 'hidden';
  prompt.show();
  assert.equal(panel.hidden, true);
  document.visibilityState = 'visible';
  prompt.show();
  assert.equal(panel.hidden, false);
});

test('dismissal waits for both additional use and 14 days, with two prompts per rolling year', t => {
  const { panel, prompt, advanceDays, action, focusAction } = setup(t);
  let restored = false;
  prompt.recordListening(900);
  prompt.show({ focus: () => { restored = true; } });
  focusAction('later');
  action('later');
  assert.equal(panel.hidden, true);
  assert.equal(restored, true);
  prompt.recordListening(1199);
  advanceDays(14);
  prompt.show();
  assert.equal(panel.hidden, true);
  prompt.recordListening(1);
  prompt.show();
  assert.equal(panel.hidden, false);
  action('later');

  prompt.recordListening(1200);
  advanceDays(14);
  prompt.show();
  assert.equal(panel.hidden, true);
  advanceDays(337);
  prompt.show();
  assert.equal(panel.hidden, false);
});

test('permanent opt-out survives a reload', t => {
  const { panel, prompt, advanceDays, action } = setup(t);
  prompt.recordListening(900);
  prompt.show();
  action('optout');

  const reloaded = createSupportPrompt(panel, () => true);
  advanceDays(400);
  reloaded.recordListening(1800);
  reloaded.show();
  assert.equal(panel.hidden, true);
});

test('opening support pauses future prompts for a year', t => {
  const { panel, prompt, advanceDays, action } = setup(t);
  prompt.recordListening(900);
  prompt.show();
  action('open');
  prompt.recordListening(1200);
  advanceDays(364);
  prompt.show();
  assert.equal(panel.hidden, true);
  advanceDays(1);
  prompt.show();
  assert.equal(panel.hidden, false);
});

test('the prompt stays hidden when the dismissal preference cannot be saved', t => {
  const { panel, prompt, disableWrites } = setup(t);
  prompt.recordListening(900);
  disableWrites();
  prompt.show();
  assert.equal(panel.hidden, true);
});

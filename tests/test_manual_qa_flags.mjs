import test from 'node:test';
import assert from 'node:assert/strict';
import {
  findNearestFrameIndex,
  saveManualQaState,
  loadManualQaState,
  createManualFlagEntry,
  addManualFlag,
  removeManualFlagById,
  mergeAuditAndManualFlags,
  formatFusionPassStatus,
} from '../frontend/manual_qa_flags.js';

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
  };
}

test('findNearestFrameIndex syncs scrubbed timestamps to exact nearest frame index', () => {
  const frames = [{ t: 0.0 }, { t: 0.1 }, { t: 0.2 }, { t: 0.35 }, { t: 0.5 }];
  assert.equal(findNearestFrameIndex(frames, 0.0), 0);
  assert.equal(findNearestFrameIndex(frames, 0.18), 2);
  assert.equal(findNearestFrameIndex(frames, 0.15), 1, 'ties stay on the earlier frame');
  assert.equal(findNearestFrameIndex(frames, 0.36), 3);
  assert.equal(findNearestFrameIndex(frames, 0.99), 4);
  assert.equal(findNearestFrameIndex([], 0.2), 0);
});

test('manual QA flags and user marked keys persist cleanly across reloads', () => {
  const storage = createMemoryStorage();
  const f1 = createManualFlagEntry({ frameIdx: 12, t: 1.0, actor: 0, kind: 'Lật tay / Vai sai', note: 'Frame giơ tay' });
  const f2 = createManualFlagEntry({ frameIdx: 4, t: 0.33, actor: 1, kind: 'Chìm sàn / Lơ lửng', note: '' });

  let list = addManualFlag([], f1);
  list = addManualFlag(list, f2);
  assert.equal(list.length, 2);
  assert.equal(list[0].frameIdx, 4, 'Flags should stay sorted chronologically');

  const saveRes = saveManualQaState('dance_clip.mp4', list, new Set([4, 12]), storage);
  assert.equal(saveRes.ok, true);
  assert.equal(saveRes.count, 2);

  const loaded = loadManualQaState('dance_clip.mp4', storage);
  assert.equal(loaded.manualFlags.length, 2);
  assert.deepEqual(loaded.markedIndices, [4, 12]);
  assert.equal(loaded.manualFlags[1].reason, 'Lật tay / Vai sai: Frame giơ tay');

  const afterDel = removeManualFlagById(loaded.manualFlags, f2.id);
  assert.equal(afterDel.length, 1);
  assert.equal(afterDel[0].id, f1.id);
});

test('mergeAuditAndManualFlags lifts 16-flag cap and preserves manual flags', () => {
  const autoFlags = Array.from({ length: 30 }, (_, i) => ({ t: i * 0.5, actor: 0, reason: `auto_${i}` }));
  const manual = [createManualFlagEntry({ frameIdx: 5, t: 0.25, actor: 0, kind: 'Tay xuyên thân' })];
  const merged = mergeAuditAndManualFlags(autoFlags, manual, 120);
  assert.equal(merged.length, 31);
  assert.equal(merged.some((f) => f.manual === true), true);
});

test('formatFusionPassStatus honestly reports missing vendor/mediapipe vs active passes', () => {
  const missing = formatFusionPassStatus({ engineChoice: 'auto_fusion', mpAvailable: false, mpReason: 'local_assets_missing', smplFramesCount: 0 });
  assert.ok(missing.includes('1/3 nguồn hoạt động'));
  assert.ok(missing.includes('setup_mediapipe_offline.py'));

  const full = formatFusionPassStatus({ engineChoice: 'auto_fusion', mpAvailable: true, mpReason: 'ok', smplFramesCount: 120 });
  assert.ok(full.includes('3/3 nguồn hoạt động'));
  assert.ok(full.includes('SMPL: Đã nạp (120f)'));
});

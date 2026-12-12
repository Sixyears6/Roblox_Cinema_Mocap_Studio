export function initAiFixUi({
  el, getCapturedFrames, showPpNotice, applyPostProcessAction,
  ppActionLabel, auditKeyframes, setPpBatchApplying,
}) {
    const ppFixRelPath = (name) => name
      ? `workspace_data/03_postprocess/${name}`
      : 'workspace_data/03_postprocess/';
  function fillFixSelect(files, preferred) {
    if (!el.ppFixSelect) return;
    const prev = preferred || el.ppFixSelect.value;
    el.ppFixSelect.innerHTML = '';
    if (!files.length) {
      el.ppFixSelect.innerHTML = '<option value="">(Chưa có bản sửa)</option>';
      const cap = document.getElementById('ppFixCaption');
      if (cap) cap.textContent = 'Chưa có file. Đặt fixes.json trong workspace_data/03_postprocess/<tên gói>/fixes.json rồi tải lại danh sách.';
      return;
    }
    for (const item of files) {
      const name = typeof item === 'string' ? item : item.name;
      const count = typeof item === 'object' && item ? item.count : null;
      const summary = typeof item === 'object' && item ? (item.summary || '') : '';
      const opt = document.createElement('option');
      opt.value = name;
      const short = String(name).replace(/\/fixes\.json$/, '').replace(/_fixes\.json$/, '');
      opt.textContent = count == null ? name : `${short} · ${count} sửa`;
      opt.title = summary ? `${ppFixRelPath(name)}\n${summary}` : ppFixRelPath(name);
      opt.dataset.summary = summary;
      opt.dataset.count = count == null ? '' : String(count);
      el.ppFixSelect.appendChild(opt);
    }
    if (prev && [...el.ppFixSelect.options].some((o) => o.value === prev)) el.ppFixSelect.value = prev;
    announceSelectedFix(false);
  }
  function announceSelectedFix(fromUser) {
    const cap = document.getElementById('ppFixCaption');
    const name = el.ppFixSelect?.value || '';
    if (!name) {
      if (cap) cap.textContent = 'Chưa chọn file. Bản sửa nằm trong workspace_data/03_postprocess/<tên gói>/fixes.json';
      return;
    }
    const opt = el.ppFixSelect.selectedOptions?.[0];
    const count = opt?.dataset.count;
    const summary = opt?.dataset.summary || '';
    const rel = ppFixRelPath(name);
    const countText = count === '' || count == null ? 'chưa rõ số mục' : `${count} mục sửa`;
    if (cap) cap.textContent = `Đang chọn: ${rel} — ${countText}. Chưa áp cho đến khi bấm Nạp sửa AI.`;
    if (fromUser) {
      showPpNotice('info', `Đã chọn file "${name}" (${countText}). Chưa áp vào cảnh.\nĐường dẫn: ${rel}${summary ? `\nNội dung file: ${summary}` : ''}\nBấm "Nạp sửa AI" nếu muốn áp các sửa này.`);
    }
  }
  async function refreshAiFixList() {
    if (!el.ppFixSelect) return;
    try {
      const res = await fetch('/api/postprocess_fixes');
      const out = await res.json();
      let files = Array.isArray(out.files) ? out.files : [];
      const alreadyDetailed = files[0] && typeof files[0] === 'object' && 'count' in files[0];
      if (!alreadyDetailed && files.length) {
        const names = files.map((f) => (typeof f === 'string' ? f : f.name)).filter(Boolean);
        files = await Promise.all(names.map(async (name) => {
          try {
            const r = await fetch(`/api/postprocess_fixes?file=${encodeURIComponent(name)}`);
            const j = await r.json();
            const list = Array.isArray(j.fixes?.fixes) ? j.fixes.fixes : [];
            return { name: j.file || name, count: list.length, summary: j.fixes?.summary || '' };
          } catch {
            return { name, count: null, summary: 'Không đọc được file' };
          }
        }));
      }
      fillFixSelect(files);
    } catch {
      showPpNotice('err', 'Không tải được danh sách bản sửa.\nServer studio có thể đã tắt. Mở lại START_STUDIO.bat rồi tải lại trang.');
    }
  }
  el.ppFixSelect?.addEventListener('change', () => announceSelectedFix(true));
  refreshAiFixList();
  el.btnApplyAiFixes?.addEventListener('click', async () => {
    const btn = el.btnApplyAiFixes;
    const oldLabel = btn ? btn.textContent : '';
    const chosen = el.ppFixSelect?.value || '';
    if (!chosen) {
      showPpNotice('warn', 'Nạp sửa AI: chưa làm được.\nChưa chọn file. Mở danh sách, chọn một bản sửa, rồi bấm Nạp sửa AI.');
      return;
    }
    if (getCapturedFrames().length === 0) {
      showPpNotice('warn', `Nạp sửa AI: chưa làm được.\nĐã chọn "${chosen}" nhưng chưa có khung hình mocap để áp. Hãy quét video trước.`);
      return;
    }
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Đang nạp…';
    }
    showPpNotice('busy', `Đang nạp "${chosen}".\nChưa xong — đợi dòng này liệt kê từng mục đã áp.`);
    try {
      const url = `/api/postprocess_fixes?file=${encodeURIComponent(chosen)}`;
      const res = await fetch(url);
      const out = await res.json();
      if (!out.ok || !out.fixes || !Array.isArray(out.fixes.fixes) || out.fixes.fixes.length === 0) {
        showPpNotice('warn', `Nạp sửa AI: không áp được "${chosen}".\nFile không có mục sửa, hoặc server không đọc được.\nĐường dẫn kỳ vọng: ${ppFixRelPath(chosen)}`);
        return;
      }
      const lines = [];
      let applied = 0;
      let missed = 0;
      setPpBatchApplying(true);
      try {
        for (const fx of out.fixes.fixes) {
          const result = await applyPostProcessAction(fx.action, fx.actor ?? 0, fx.tStart ?? 0, fx.tEnd ?? 0);
          const who = `A${(fx.actor ?? 0) + 1}`;
          const span = `${Number(fx.tStart ?? 0).toFixed(1)}–${Number(fx.tEnd ?? 0).toFixed(1)}s`;
          const what = ppActionLabel(fx.action);
          const why = fx.reason ? ` Lý do: ${fx.reason}` : '';
          if (result?.ok) {
            applied += 1;
            lines.push(`${applied}. ${who}, ${span}: ${what}. Đã sửa ${result.frames} khung.${why}`);
          } else {
            missed += 1;
            lines.push(`Bỏ qua ${who}, ${span}: ${what}. ${result?.why || 'Không áp được.'}${why}`);
          }
        }
      } finally {
        setPpBatchApplying(false);
      }
      auditKeyframes();
      const head = missed
        ? `Đã nạp "${out.file || chosen}": áp ${applied} mục, bỏ qua ${missed} mục.`
        : `Đã nạp "${out.file || chosen}": áp ${applied} mục vào mocap.`;
      showPpNotice(missed ? 'warn' : 'ok', `${head}\n${lines.join('\n')}\nĐã quét lại lỗi sau khi nạp. Cảnh đã đổi — bấm Hoàn tác nếu muốn lùi từng bước.`);
      await refreshAiFixList();
      if (el.ppFixSelect && [...el.ppFixSelect.options].some((o) => o.value === (out.file || chosen))) {
        el.ppFixSelect.value = out.file || chosen;
        announceSelectedFix(false);
      }
    } catch (err) {
      showPpNotice('err', `Nạp sửa AI thất bại. Cảnh có thể chỉ đổi một phần.\nLý do: ${err?.message || err}.`);
    } finally {
      if (btn) {
        btn.textContent = oldLabel || 'Nạp sửa AI';
        btn.disabled = getCapturedFrames().length === 0;
      }
    }
  });
  return { refreshAiFixList };
}

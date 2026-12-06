/* Starline｜前端只有三件事：选地图、开始/结束导航、报一句状态。
   不画地图、不列任务、不选起点、不统计。 */
(function () {
  'use strict';

  // 任务固定三合一：每日宝箱 + 闪光奇波 + 奇波蛋。不给勾选。
  var TASKS = ['daily_chest', 'shiny', 'egg'];
  var KEY = 'starline.region';

  var S = {
    api: null, region: 'xysg', armed: false, busy: false,
    avail: { xysg: true, fls: true }, timer: 0, booted: false
  };

  function $(id) { return document.getElementById(id); }
  function maps() { return Array.prototype.slice.call(document.querySelectorAll('.map')); }

  /* ------------------------------------------------------------ 状态行 */
  function status(text, kind) {
    $('status').textContent = text;
    $('foot').className = kind || '';
  }

  function note(code) {
    if (code === 'no-base') { return '该区域无底图'; }
    if (code === 'no-task') { return '没有可用目标'; }
    if (code === 'plan-failed' || code === 'begin-failed') { return '路线不可用'; }
    return '启动失败';
  }

  /* ------------------------------------------------------------ 渲染 */
  function render() {
    maps().forEach(function (m) {
      var key = m.getAttribute('data-region');
      var usable = S.avail[key] !== false;
      m.setAttribute('aria-checked', S.region === key ? 'true' : 'false');
      m.setAttribute('aria-disabled', (S.armed || !usable) ? 'true' : 'false');
      m.title = usable ? '' : '该区域底图尚未收录';
    });
    var btn = $('act');
    btn.classList.toggle('stop', S.armed);
    btn.disabled = S.busy || (!S.armed && S.avail[S.region] === false);
    $('act-label').textContent = S.busy
      ? (S.armed ? '正在结束' : '正在启动')
      : (S.armed ? '结束导航' : '开始导航');
  }

  function select(key) {
    if (S.armed || S.busy || key === S.region) { return; }
    if (S.avail[key] === false) { return; }
    S.region = key;
    try { localStorage.setItem(KEY, key); } catch (e) { /* 无痕模式 */ }
    render();
    status('待机', 'idle');
  }

  /* ------------------------------------------------------------ 动作 */
  async function start() {
    if (!S.api || S.busy || S.avail[S.region] === false) { return; }
    S.busy = true;
    render();
    var res = null;
    try { res = await S.api.begin_navigation(S.region, TASKS); } catch (e) { res = null; }
    S.busy = false;
    if (res && res.ok) {
      S.armed = true;
      status('等待定位', 'wait');
    } else {
      S.armed = false;
      status(note(res && res.note), 'dead');
    }
    render();
    if (S.armed) { poll(); }
  }

  async function stop() {
    if (!S.api || S.busy) { return; }
    S.busy = true;
    render();
    try { await S.api.stop_navigation(); } catch (e) { /* 停过就算了 */ }
    S.busy = false;
    S.armed = false;
    status('待机', 'idle');
    render();
  }

  /* ------------------------------------------------------------ 轮询 */
  function poll() {
    if (!S.api) { return; }
    Promise.resolve(S.api.state()).then(function (st) {
      if (!st) { return; }
      if (!S.armed) {
        if (st.phase === 'armed') { S.armed = true; render(); }
        else { return; }
      }
      if (st.nav_alive === false) {
        // 引擎是子进程：冷了要时间，死了要重试。别一句"引擎未运行"就把人堵死。
        if (st.engine_starting) { status('引擎启动中…', 'wait'); return; }
        if (st.engine_restarts > 0 && !st.engine_error) {
          status('引擎重启中（' + st.engine_restarts + ' 次）', 'wait');
          return;
        }
        var why = st.engine_error ? '（' + st.engine_error + '）' : '';
        status('引擎未运行' + why + ' · 点「结束导航」再开始', 'dead');
        return;
      }
      // 子进程优先级最高：它在"前往起点"时要显示距离，而不是一句模糊的等待
      if (st.phase === 'ready') {
        var d = (typeof st.wait_m === 'number' && st.wait_m >= 0)
          ? '前往起点 · ' + Math.round(st.wait_m) + ' m' : '前往起点';
        status(d, 'wait');
        return;
      }
      if (st.reason === 'no-window') { status('等待游戏窗口', 'wait'); return; }
      if (st.reason === 'no-pose' || st.reason === 'not-located'
          || (st.rel === null || st.rel === undefined)) { status('等待定位', 'wait'); return; }
      if (st.off_route) { status('偏航 · 正在回路线', 'off'); return; }
      status('导航中', 'nav');
    }).catch(function () { /* 桥断了就保持上一句 */ });
  }

  /* ------------------------------------------------------------ 窗口 */
  function close() {
    if (S.api && typeof S.api.quit === 'function') {
      try { S.api.quit(); return; } catch (e) { /* 落到 window.close */ }
    }
    try { window.close(); } catch (e) { /* 忽略 */ }
  }

  /* ------------------------------------------------------------ 启动 */
  function bind() {
    maps().forEach(function (m) {
      m.addEventListener('click', function () { select(m.getAttribute('data-region')); });
      m.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          select(m.getAttribute('data-region'));
        }
      });
    });
    $('act').addEventListener('click', function () { S.armed ? stop() : start(); });
    $('close').addEventListener('click', close);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { close(); }
      else if (e.key === 'ArrowLeft') { select('xysg'); }
      else if (e.key === 'ArrowRight') { select('fls'); }
    });
  }

  async function boot() {
    if (S.booted) { return; }
    S.booted = true;
    S.api = (window.pywebview && window.pywebview.api) || null;
    bind();
    try {
      var saved = localStorage.getItem(KEY);
      if (saved === 'xysg' || saved === 'fls') { S.region = saved; }
    } catch (e) { /* 忽略 */ }
    render();
    if (!S.api) { status('未连接', 'dead'); return; }
    try {
      var rows = await S.api.list_regions() || [];
      rows.forEach(function (r) {
        if (r && (r.key === 'xysg' || r.key === 'fls')) { S.avail[r.key] = !!r.has_tiles; }
      });
    } catch (e) { /* 用默认可用 */ }
    render();
    status(S.avail[S.region] === false ? '该区域无底图' : '待机',
           S.avail[S.region] === false ? 'dead' : 'idle');
    S.timer = setInterval(poll, 500);
  }

  window.addEventListener('pywebviewready', boot);
  if (window.pywebview && window.pywebview.api) { boot(); }
})();
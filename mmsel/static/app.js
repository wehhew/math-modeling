let sessionId = null;
let columns = [];

const $ = (id) => document.getElementById(id);

function showError(err) {
  const node = document.createElement("p");
  node.className = "error";
  node.textContent = err && err.message ? err.message : String(err);
  return node;
}

function csrfToken() {
  const match = document.cookie.match(/(?:^|; )mmsel_csrf=([^;]+)/);
  return match ? decodeURIComponent(match[1]) : "";
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-CSRF-Token": csrfToken() },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok || data.ok === false) {
    throw new Error(data.error || "请求失败");
  }
  return data;
}

function renderPreview(rows) {
  const box = $("preview");
  box.innerHTML = "";
  if (!rows || !rows.length) return;
  const table = document.createElement("table");
  const head = document.createElement("tr");
  Object.keys(rows[0]).forEach((key) => {
    const cell = document.createElement("th");
    cell.textContent = key;
    head.appendChild(cell);
  });
  table.appendChild(head);
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    Object.values(row).forEach((value) => {
      const cell = document.createElement("td");
      cell.textContent = value === null ? "" : String(value);
      tr.appendChild(cell);
    });
    table.appendChild(tr);
  });
  box.appendChild(table);
}

function renderRoles(suggestions, prepared) {
  const box = $("roles");
  box.innerHTML = "";
  const table = document.createElement("table");
  columns.forEach((name) => {
    const tr = document.createElement("tr");
    const label = document.createElement("td");
    label.textContent = name + (suggestions[name] ? `（建议：${suggestions[name]}）` : "");
    const td = document.createElement("td");
    const select = document.createElement("select");
    select.dataset.column = name;
    ["unassigned", "target", "feature", "identifier", "time", "group", "ignore", "sensitive"].forEach((role) => {
      const option = document.createElement("option");
      option.value = role;
      option.textContent = {
        unassigned: "未指定",
        target: "目标",
        feature: "特征",
        identifier: "标识符",
        time: "时间",
        group: "分组",
        ignore: "忽略",
        sensitive: "敏感",
      }[role];
      select.appendChild(option);
    });
    select.value = (prepared && prepared[name]) || "unassigned";
    td.appendChild(select);
    tr.appendChild(label);
    tr.appendChild(td);
    table.appendChild(tr);
  });
  box.appendChild(table);
}

function currentRoles() {
  const roles = {};
  document.querySelectorAll("#roles select").forEach((select) => {
    roles[select.dataset.column] = select.value;
  });
  return roles;
}

function renderSheets(sheets) {
  const box = $("sheets");
  box.innerHTML = "";
  sheets.forEach((sheet) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.textContent = `选用「${sheet.sheet_name}」 ${sheet.n_rows} 行`;
    button.addEventListener("click", async () => {
      const data = await postJson("/api/sheet", { session_id: sessionId, sheet: sheet.sheet_name });
      columns = data.columns;
      $("load-note").textContent = `已选择工作表 ${data.selected_sheet}，未与其他表合并。`;
      renderPreview(data.preview);
      renderRoles(data.suggestions, null);
    });
    box.appendChild(button);
  });
}

function acceptedTable(data, prepared) {
  sessionId = data.session_id;
  columns = data.columns;
  $("load-note").textContent = `已读入 ${data.n_rows} 行。编码或示例已明确。`;
  renderPreview(data.preview);
  renderRoles(data.suggestions || {}, prepared || null);
}

$("upload").addEventListener("click", async () => {
  const file = $("file").files[0];
  if (!file) return alert("请先选择文件");
  const form = new FormData();
  form.append("file", file);
  form.append("encoding", $("encoding").value);
  const response = await fetch("/api/upload", { method: "POST", body: form, headers: { "X-CSRF-Token": csrfToken() } });
  const data = await response.json();
  if (!response.ok || data.ok === false) {
    $("load-note").textContent = data.error || "导入失败";
    return;
  }
  sessionId = data.session_id;
  if (data.format === "xlsx") {
    $("load-note").textContent = data.note;
    renderSheets(data.sheets);
    $("preview").innerHTML = "";
    $("roles").innerHTML = "";
    return;
  }
  acceptedTable(data, null);
});

async function loadDemo(name) {
  const data = await postJson("/api/demo/" + name, {});
  const taskOf = { regression: "regression", classification: "classification", timeseries: "time_series", clustering: "clustering" };
  if (taskOf[name]) $("task").value = taskOf[name];
  acceptedTable(data, data.prepared_roles);
}

$("demo-reg").addEventListener("click", () => loadDemo("regression").catch((err) => alert(err.message)));
$("demo-clf").addEventListener("click", () => loadDemo("classification").catch((err) => alert(err.message)));
$("demo-ts").addEventListener("click", () => loadDemo("timeseries").catch((err) => alert(err.message)));
$("demo-clu").addEventListener("click", () => loadDemo("clustering").catch((err) => alert(err.message)));

$("show-raw").addEventListener("change", async () => {
  if (!sessionId) return;
  const data = await postJson("/api/preview", { session_id: sessionId, roles: currentRoles(), show_raw: $("show-raw").checked });
  renderPreview(data.preview);
});

function summarizeProfile(profile) {
  const rows = profile.scale_and_sampling.n_rows;
  const box = document.createElement("div");
  const title = document.createElement("p");
  title.textContent = `画像状态 ${profile.status}。行数证据：${rows.status} / ${rows.scope} / ${JSON.stringify(rows.value)}。`;
  box.appendChild(title);
  const mech = document.createElement("p");
  mech.textContent = "缺失机制：" + profile.quality.missing_patterns.mechanism_assertion.status;
  box.appendChild(mech);
  const season = document.createElement("p");
  season.textContent = "季节：" + profile.temporal.seasonality.status + "。" + (profile.temporal.seasonality.evidence.summary || "");
  box.appendChild(season);
  return box;
}

$("do-profile").addEventListener("click", async () => {
  $("profile").innerHTML = "";
  try {
    const data = await postJson("/api/profile", { session_id: sessionId, roles: currentRoles() });
    $("profile").appendChild(summarizeProfile(data.profile));
  } catch (err) {
    $("profile").appendChild(showError(err));
  }
});

function candidateTable(items) {
  const table = document.createElement("table");
  const head = document.createElement("tr");
  ["候选", "来源", "状态", "指标", "均值", "折间标准差", "耗时秒", "可解释性", "说明"].forEach((name) => {
    const th = document.createElement("th");
    th.textContent = name;
    head.appendChild(th);
  });
  table.appendChild(head);
  if (!items.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.textContent = "这一组里没有候选。";
    tr.appendChild(td);
    table.appendChild(tr);
    return table;
  }
  items.forEach((item) => {
    const tr = document.createElement("tr");
    const label = item.rank_eligible ? "同协议内已验证" : "不是已验证名次";
    [item.display_name, `${item.origin || ""} / ${label}`, item.status, item.primary_metric_name || "", item.primary_metric_mean, item.primary_metric_std, item.runtime_sec, item.interpretability, item.notes].forEach((value) => {
      const td = document.createElement("td");
      td.textContent = value === null || value === undefined ? "" : String(value);
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });
  return table;
}

function renderResult(data, mount) {
  mount.innerHTML = "";
  const banner = document.createElement("div");
  banner.className = "banner";
  banner.textContent = data.explanation_banner || "";
  mount.appendChild(banner);
  const prefs = document.createElement("div");
  prefs.className = "grid3";
  [["performance", "性能优先"], ["speed", "速度优先"], ["interpretability", "可解释性优先"]].forEach(([key, label]) => {
    const card = document.createElement("div");
    card.className = "cardlet";
    const chosen = (data.preferences || {})[key];
    const strong = document.createElement("strong");
    strong.textContent = label;
    card.appendChild(strong);
    const text = document.createElement("p");
    text.textContent = chosen ? `${chosen.display_name}；${chosen.metric}=${chosen.mean}` : "无实跑首选";
    card.appendChild(text);
    prefs.appendChild(card);
  });
  mount.appendChild(prefs);
  const pareto = document.createElement("p");
  pareto.textContent = "帕累托非支配：" + ((data.pareto || []).join("、") || "无");
  mount.appendChild(pareto);
  const verified = document.createElement("h3");
  verified.textContent = "已在本次协议里实跑、并且可以参与同协议排序的候选";
  mount.appendChild(verified);
  mount.appendChild(candidateTable((data.candidates || []).filter((item) => item.rank_eligible)));
  const restTitle = document.createElement("h3");
  restTitle.textContent = "未运行、失败或不能跨方法排名的候选（不是已验证）";
  mount.appendChild(restTitle);
  mount.appendChild(candidateTable((data.candidates || []).filter((item) => !item.rank_eligible)));
  if (data.evaluation_preferences) {
    const extra = document.createElement("pre");
    extra.textContent = JSON.stringify({
      不同偏好名次: data.evaluation_preferences,
      权重输入: data.weights_input,
      权重使用: data.weights_used,
      敏感性: data.sensitivity,
      说明: data.statement,
    }, null, 2);
    mount.appendChild(extra);
  }
  if (data.solver_status) {
    const extra = document.createElement("pre");
    extra.textContent = JSON.stringify({
      求解状态: data.solver_status,
      目标: data.objective,
      解: data.solution,
      松弛: data.relaxation,
      与松弛的差距: data.optimality_gap_vs_relaxation,
    }, null, 2);
    mount.appendChild(extra);
  }
  const pre = document.createElement("pre");
  pre.textContent = data.explanation || "";
  mount.appendChild(pre);
}

$("do-run").addEventListener("click", async () => {
  $("result").innerHTML = "";
  try {
    const spec = {
      split_mode: $("split").value || null,
      seed: Number($("seed").value),
      budget_sec: Number($("budget").value),
      enable_mlp: $("mlp").checked,
      seasonal_period: $("period").value ? Number($("period").value) : null,
    };
    const data = await postJson("/api/run", {
      session_id: sessionId,
      task: $("task").value,
      roles: currentRoles(),
      features_confirmed: true,
      spec,
    });
    renderResult(data, $("result"));
    $("exports").hidden = false;
    $("exp-record").href = `/api/export/${sessionId}/record-json`;
    $("exp-profile").href = `/api/export/${sessionId}/profile-json`;
    $("exp-md").href = `/api/export/${sessionId}/profile-md`;
    $("exp-html").href = `/api/export/${sessionId}/report-html`;
  } catch (err) {
    $("result").appendChild(showError(err));
  }
});

async function fillJson(name) {
  const data = await postJson("/api/demo-json/" + name, {});
  $("struct").value = JSON.stringify(data.payload, null, 2);
}

$("load-eval").addEventListener("click", () => fillJson("evaluation"));
$("load-lp").addEventListener("click", () => fillJson("lp"));
$("load-bad").addEventListener("click", () => fillJson("infeasible"));

async function runStruct(url) {
  $("struct-result").innerHTML = "";
  try {
    const payload = JSON.parse($("struct").value || "{}");
    const data = await postJson(url, { payload });
    sessionId = data.session_id || sessionId;
    renderResult(data, $("struct-result"));
  } catch (err) {
    $("struct-result").appendChild(showError(err));
  }
}

$("do-eval").addEventListener("click", () => runStruct("/api/evaluate"));
$("do-opt").addEventListener("click", () => runStruct("/api/optimize"));

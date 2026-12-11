/* Series management adds a library layer; single-episode production stays in app.js. */
(() => {
  const dialog = document.createElement("dialog");
  dialog.className = "series-dialog";
  dialog.id = "seriesDialog";
  dialog.setAttribute("data-ui-aria-label", "剧集与共享素材");
  dialog.innerHTML = `<header><h2 data-ui-text="剧集与共享素材">${uiText("剧集与共享素材")}</h2><button type="button" data-series-close data-ui-aria-label="关闭剧集窗口" data-ui-text="关闭">${uiText("关闭")}</button></header>
    <div class="series-status" role="status" hidden></div>
    <div class="series-error" role="alert" hidden></div>
    <div class="series-layout"><aside class="series-sidebar"><button type="button" data-series-new data-ui-text="＋ 新建剧集">${uiText("＋ 新建剧集")}</button><div class="series-list"></div></aside>
    <section class="series-content"></section></div>`;
  document.body.append(dialog);
  applyStaticUiText();
  const content = dialog.querySelector(".series-content");
  const layout = dialog.querySelector(".series-layout");
  const errorBox = dialog.querySelector(".series-error");
  const statusBox = dialog.querySelector(".series-status");
  const creationReceiptKey = "shortdrama:series_creation_receipt";
  let selected = "";
  let tab = "episodes";
  let busy = false;
  const savedReceipt = getSessionJson(creationReceiptKey);
  let creationReceipt = savedReceipt?.runId || savedReceipt?.seriesId ? savedReceipt : null;
  const kinds = {subject: "人物", prop: "道具", scene: "场景"};
  const safe = (value) => escapeHtml(String(value ?? ""));
  async function perform(work) {
    if (busy) return;
    busy = true;
    errorBox.hidden = true;
    dialog.setAttribute("aria-busy", "true");
    layout.inert = true;
    try { await work(); }
    catch (error) { errorBox.textContent = error.message || String(error); errorBox.hidden = false; }
    finally {
      busy = false;
      statusBox.hidden = true;
      dialog.removeAttribute("aria-busy");
      layout.inert = false;
    }
  }
  function showStatus(message) {
    statusBox.textContent = message;
    statusBox.hidden = false;
  }
  function renderList(rows = state.seriesNavigation) {
    dialog.querySelector(".series-list").innerHTML = rows.map((series) =>
      `<button type="button" class="${series.series_id === selected ? "active" : ""}" data-series-id="${safe(series.series_id)}">${safe(series.title)}<small>${uiText("{0} 集 · {1} 项共享素材", series.episode_count, series.asset_count)}</small></button>`
    ).join("") || `<p class="series-muted">${uiText("还没有剧集。可选择已有项目作为第 1 集，也可创建空剧集。")}</p>`;
  }
  async function list() {
    const data = await apiGet("/api/series");
    state.seriesNavigation = data.series || [];
    state.seriesNavigationError = false;
    renderList();
  }
  async function newForm() {
    selected = "";
    setCreationReceipt(null);
    const data = await apiGet("/api/runs?recent_details=32");
    const known = new Map(state.runs.map((run) => [run.run_id, run]));
    const episodes = new Map(state.seriesNavigation.flatMap((series) => (series.episodes || [])
      .map((episode) => [episode.run_id, {...episode, series_id: series.series_id}])));
    const projects = new Map((data.runs || []).map((run) => [run.run_id, {...run,
      title: run.details_deferred ? known.get(run.run_id)?.title || episodes.get(run.run_id)?.title || run.title : run.title,
      project: {...run.project, series_id: run.project?.series_id || episodes.get(run.run_id)?.series_id}}]));
    const current = projects.get(state.runId);
    if (current && state.runData?.plan) {
      Object.assign(current, {title: state.runData.project?.display_name || state.runData.plan.title || current.title,
        has_plan: true, details_deferred: false,
        project: {...current.project, ...state.runData.project}});
    }
    let sourceId = current?.has_plan && !current.project?.series_id ? current.run_id : "";
    content.innerHTML = `<h3>${uiText("新建剧集")}</h3><p class="series-muted">${uiText("人物、音色、场景和道具集中保存；每集仍使用现有画布独立制作。")}</p>
      <form data-series-create>
      <label>${uiText("搜索来源项目")}<input type="search" data-series-source-search placeholder="${uiText("输入项目名称或 ID")}"></label>
      <p class="series-muted" data-series-search-status role="status" hidden></p>
      <label>${uiText("作为第 1 集的项目")}<select name="source_run_id" aria-describedby="seriesSourceInfo"></select></label>
      <p id="seriesSourceInfo" class="series-muted" aria-live="polite"></p>
      <label>${uiText("剧集名称")}<input name="title" maxlength="200" placeholder="${uiText("例如：巷口这一家")}"></label>
      <label>${uiText("全剧设定（可选）")}<textarea name="premise" maxlength="4000" rows="4" placeholder="${uiText("长期人物关系、故事背景，以及需要跨集延续的设定")}"></textarea></label>
      <button type="submit">${uiText("创建剧集")}</button></form>`;
    const form = content.querySelector("[data-series-create]");
    const source = form.elements.source_run_id;
    const title = form.elements.title;
    const search = form.querySelector("[data-series-source-search]");
    const searchStatus = form.querySelector("[data-series-search-status]");
    const info = form.querySelector("#seriesSourceInfo");
    function renderOptions() {
      const query = search.value.trim().toLocaleLowerCase();
      source.innerHTML = `<option value="">${uiText("暂不选择，创建空剧集")}</option>` + [...projects.values()]
        .filter((run) => run.run_id === sourceId || `${run.title} ${run.run_id}`.toLocaleLowerCase().includes(query))
        .map((run) => {
          const reason = run.project?.series_id ? uiText("已属于剧集") : !run.details_deferred && !run.has_plan ? uiText("尚无策划") : "";
          return `<option value="${escapeAttr(run.run_id)}" ${reason ? "disabled" : ""}>${safe(run.title || run.run_id)} · ${safe(run.run_id)}${reason ? `（${reason}）` : ""}</option>`;
        }).join("");
      source.value = sourceId;
    }
    let searchRevision = 0;
    let searchTimer;
    search.addEventListener("input", () => {
      const query = search.value.trim();
      const requestRevision = ++searchRevision;
      clearTimeout(searchTimer);
      searchStatus.hidden = !query;
      searchStatus.textContent = uiText("正在搜索项目名称…");
      renderOptions();
      if (!query) return;
      searchTimer = setTimeout(async () => {
        try {
          const found = await searchProjectTitles(query);
          if (requestRevision !== searchRevision || !form.isConnected || !dialog.open) return;
          for (const match of found) {
            const cached = projects.get(match.run_id);
            projects.set(match.run_id, {...cached, ...match,
              project: {...cached?.project, ...match.project,
                series_id: match.project?.series_id || cached?.project?.series_id || episodes.get(match.run_id)?.series_id}});
          }
          searchStatus.hidden = true;
          renderOptions();
        } catch {
          if (requestRevision !== searchRevision || !form.isConnected || !dialog.open) return;
          searchStatus.textContent = uiText("项目名称搜索暂不可用，可继续按项目 ID 查找。");
        }
      }, 300);
    });
    let revision = 0;
    async function inspectSource() {
      const requestRevision = ++revision;
      sourceId = source.value;
      title.required = !sourceId;
      title.placeholder = sourceId ? uiText("留空时使用来源项目名称") : uiText("例如：巷口这一家");
      if (!sourceId) {
        source.setCustomValidity("");
        info.textContent = uiText("创建空剧集，之后再制作第 1 集。也可以选择任意已有策划的独立项目，保存其素材快照。");
        return;
      }
      source.setCustomValidity(uiText("正在读取所选项目，请稍候。"));
      info.textContent = uiText("正在读取所选项目…");
      try {
        // Read only this project's planning shell; never open its canvas or scan every project's media.
        const run = await apiGet(`/api/runs/${encodeURIComponent(sourceId)}?view=core`);
        if (!form.isConnected || requestRevision !== revision) return;
        if (!run.plan) throw new Error(uiText("所选项目尚无策划，请选择其他项目，或创建空剧集。"));
        if (run.project?.series_id) throw new Error(uiText("所选项目已属于剧集，请在该剧集中继续制作，或选择其他独立项目。"));
        const label = run.project?.display_name || run.plan.title || sourceId;
        const sourceRow = projects.get(sourceId);
        if (sourceRow) sourceRow.title = label;
        source.selectedOptions[0].textContent = `${label} · ${sourceId}`;
        source.setCustomValidity("");
        info.textContent = uiText("将《{0}》作为第 1 集，保存已有的人物图、音色、道具和场景快照。不会重新生成或覆盖该项目，也不会切换当前画布。", label);
      } catch (error) {
        if (!form.isConnected || requestRevision !== revision) return;
        info.textContent = error.message || String(error);
        source.setCustomValidity(info.textContent);
      }
    }
    renderOptions();
    source.addEventListener("change", inspectSource);
    await inspectSource();
  }
  function indexSeries(series) {
    const seriesId = series.series_id;
    const navigation = {series_id: seriesId, title: series.title, episode_count: series.episodes.length,
      asset_count: series.assets.length, episodes: series.episodes.map(({run_id, number, title}) => ({run_id, number, title}))};
    state.seriesNavigation = [navigation, ...state.seriesNavigation.filter((row) => row.series_id !== seriesId)];
    renderRuns();
    renderList();
  }
  function setSeriesTab(name) {
    if (name !== tab) {
      content.querySelectorAll(`[data-series-pane="${tab}"] audio`).forEach((audio) => audio.pause());
    }
    tab = name;
    content.querySelectorAll("[data-series-pane]").forEach((panel) => {
      panel.hidden = panel.dataset.seriesPane !== tab;
    });
    content.querySelectorAll("[data-series-tab]").forEach((button) => {
      const active = button.dataset.seriesTab === tab;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
  }
  async function show(seriesId, data = null) {
    if (!data) showStatus(uiText("正在读取剧集详情…"));
    const series = data || (await apiGet(`/api/series/${encodeURIComponent(seriesId)}`)).series;
    const episodeForm = content.querySelector(`[data-episode-series="${CSS.escape(seriesId)}"]`);
    selected = seriesId;
    indexSeries(series);
    const belongs = state.runData?.project?.series_id === seriesId;
    const versions = series.assets.filter((asset) => (asset.versions || []).length > 1);
    const versionFields = versions.length ? `<details><summary>${uiText("指定要沿用的素材版本")}</summary>
      ${versions.map((asset) => `<label>${safe(asset.name)}<select name="asset:${escapeAttr(asset.asset_id)}">
        <option value="">${uiText("默认 v{0}", Number(asset.revision))}</option>
        ${asset.versions.slice().reverse().map((row) => `<option value="${Number(row.revision)}">v${Number(row.revision)}</option>`).join("")}
      </select></label>`).join("")}</details>` : "";
    content.innerHTML = `<h3>${safe(series.title)}</h3>${series.premise ? `<p class="series-muted">${safe(series.premise)}</p>` : ""}
      <div class="series-toolbar"><button type="button" data-series-tab="episodes">${uiText("分集（{0}）", series.episodes.length)}</button>
      <button type="button" data-series-tab="assets">${uiText("共享素材（{0}）", series.assets.length)}</button></div>
      <div data-series-pane="episodes" hidden><div class="series-episodes">${series.episodes.map((episode) => `<div class="series-episode"><div><span>${uiText("第 {0} 集 · {1}", episode.number, safe(episode.title))}</span><small>${episode.has_video ? uiText("成片已完成") : episode.has_plan ? uiText("策划已就绪") : uiText("待开始策划")}</small></div><button type="button" data-series-run="${safe(episode.run_id)}">${uiText("打开本集")}</button></div>`).join("") || `<p class="series-muted">${uiText("创建第 1 集开始制作。")}</p>`}</div>
      <form data-series-episode data-episode-series="${escapeAttr(seriesId)}" class="series-new-episode"><h3>${uiText("创建第 {0} 集", series.episodes.length + 1)}</h3>
      <label>${uiText("本集名称（可选）")}<input name="title" maxlength="200"></label>
      <label>${uiText("本集需求")}<textarea name="brief" maxlength="4000" rows="3" placeholder="${uiText("本集发生什么？默认承接前情，并沿用已有素材。")}"></textarea></label>
      <div data-episode-asset-versions>${versionFields}</div>
      <p class="series-muted">${uiText("创建后在 Agent 中发送需求开始制作。只继承设定与素材，不复制前集分镜、视频或生产记录。")}</p><button type="submit">${uiText("创建并打开本集")}</button></form></div>
      <div data-series-pane="assets" hidden>${belongs && state.runData?.plan ? `<div class="series-publish"><strong>${uiText("从当前集保存素材")}</strong><label>${uiText("前情摘要")}<textarea id="seriesSummary" rows="3" maxlength="4000">${safe(series.episodes.find((row) => row.run_id === state.runId)?.summary || state.runData.plan.summary || "")}</textarea></label><label class="series-check"><input id="seriesUpdateExisting" type="checkbox">${uiText("将本集修改发布为共享素材新版本，仅供以后新建的集使用")}</label><button type="button" data-series-publish>${uiText("保存素材与前情")}</button><span class="series-muted">${uiText("已创建的集固定使用各自版本，不会被覆盖。未勾选时只补充新增素材。")}</span></div>` : ""}
      <div class="series-assets">${series.assets.map((asset) => `<article class="series-asset"><img src="${escapeAttr(mediaUrl(asset.image))}" alt="${escapeAttr(asset.name)}" loading="lazy"><strong>${safe(asset.name)}</strong><small>${uiText(kinds[asset.kind] || asset.kind)} · v${asset.revision}</small>${asset.voice ? `<audio controls preload="none" src="${escapeAttr(mediaUrl(asset.voice))}"></audio>` : ""}
        ${(asset.version_use || []).length ? `<details><summary>${uiText("版本与使用集数")}</summary>${asset.version_use.slice().reverse().map((row) =>
          `<p>v${Number(row.revision)} · ${row.episodes.map((item) => uiText("第 {0} 集{1}", Number(item.number), item.image ? "" : uiText("（音色）"))).join("、") || uiText("暂无分集使用")}</p>`).join("")}</details>` : ""}</article>`).join("") || `<p class="series-muted">${uiText("暂无已生成素材。完成首集后会自动收录，也可以从当前集手动保存。")}</p>`}</div></div>`;
    if (episodeForm) {
      const nextForm = content.querySelector("[data-series-episode]");
      episodeForm.querySelector("h3").textContent = nextForm.querySelector("h3").textContent;
      const oldVersions = new FormData(episodeForm);
      const nextVersions = nextForm.querySelector("[data-episode-asset-versions]");
      nextVersions.querySelectorAll("select").forEach((select) => {
        const value = oldVersions.get(select.name);
        if (Array.from(select.options).some((option) => option.value === value)) select.value = value;
      });
      episodeForm.querySelector("[data-episode-asset-versions]").replaceWith(nextVersions);
      nextForm.replaceWith(episodeForm);
    }
    setSeriesTab(tab);
  }
  const openLibrary = (seriesId = "") => perform(async () => {
    dialog.showModal();
    if (creationReceipt) {
      renderList();
      renderCreationReceipt();
      return;
    }
    selected = seriesId || state.runData?.project?.series_id || selected;
    if (state.seriesNavigation.length) {
      renderList();
    } else {
      dialog.querySelector(".series-list").innerHTML = uiText('<p class="series-muted" role="status">正在读取剧集…</p>');
      await list();
    }
    if (selected) {
      await show(selected);
    } else if (state.seriesNavigation.length) {
      content.innerHTML = uiText('<p class="series-muted">选择剧集查看分集和共享素材。</p>');
    } else {
      await newForm();
    }
  });
  document.getElementById("seriesLibraryBtn")?.addEventListener("click", () => openLibrary());
  window.addEventListener("shortdrama:open-series", (event) => openLibrary(event.detail?.seriesId || ""));

  function setCreationReceipt(receipt) {
    creationReceipt = receipt;
    if (!receipt) {
      removeSessionValue(creationReceiptKey);
      return;
    }
    const { runId, seriesId, sourceId } = receipt;
    setSessionValue(creationReceiptKey, JSON.stringify({ runId, seriesId, sourceId }));
  }

  function renderCreationReceipt() {
    const episode = Boolean(creationReceipt?.runId);
    content.innerHTML = `<h3>${episode ? uiText("分集已创建") : uiText("剧集已创建")}</h3>
      <button type="button" data-series-open-receipt>${episode ? uiText("打开已创建的分集") : uiText("打开已创建的剧集")}</button>`;
  }

  async function openEpisode(runId, errorMessage) {
    await loadRun(runId);
    if (state.runId !== runId || !state.runData?.exists) throw new Error(errorMessage);
  }

  async function openCreated() {
    const receipt = creationReceipt;
    if (!receipt || !dialog.open) return;
    if (receipt.runId) {
      showStatus(uiText("正在打开新分集…"));
      await openEpisode(receipt.runId, uiText("分集已创建，打开项目失败，请重试打开。"));
      if (!dialog.open) return;
      const brief = receipt.brief ?? state.runData?.series_episode?.brief;
      if (!el.agentInput.value) {
        el.agentInput.value = brief
          ? uiText("{0}\n请延续本剧设定，制作这一集的完整短剧。", brief)
          : uiText("请承接前一集剧情，沿用剧集素材，制作这一集的完整短剧。");
      }
      dialog.close();
      setPanelOpen("right", true);
      el.agentInput.focus({ preventScroll: true });
    } else {
      if (receipt.sourceId && state.runId === receipt.sourceId) await loadRun(receipt.sourceId);
      await show(receipt.seriesId, receipt.series);
    }
    setCreationReceipt(null);
  }

  dialog.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.hasAttribute("data-series-close")) { dialog.close(); return; }
    if (busy) return;
    if (button.dataset.seriesTab) {
      setSeriesTab(button.dataset.seriesTab);
      return;
    }
    perform(async () => {
      if (button.hasAttribute("data-series-new")) { await newForm(); renderList(); return; }
      if (button.hasAttribute("data-series-open-receipt")) { await openCreated(); return; }
      if (button.dataset.seriesId) {
        await show(button.dataset.seriesId);
        setCreationReceipt(null);
      }
      if (button.dataset.seriesRun) {
        await openEpisode(button.dataset.seriesRun, uiText("暂时无法打开这一集，请重试。"));
        dialog.close();
      }
      if (button.hasAttribute("data-series-publish")) {
        const project = projectContext();
        const seriesId = selected;
        if (!(await finishPendingPlanSave(project))) return;
        const {series} = await apiPost(`/api/series/${encodeURIComponent(seriesId)}/publish`, {run_id: project.runId,
          update_existing: Boolean(document.getElementById("seriesUpdateExisting")?.checked),
          summary: document.getElementById("seriesSummary")?.value || ""});
        if (isCurrentProject(project)) await loadRun(project.runId, { preserveEditorFocus: true });
        await show(seriesId, series);
      }
    });
  });
  dialog.addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.target;
    perform(async () => {
      const values = new FormData(form);
      if (form.hasAttribute("data-series-create")) {
        if (creationReceipt) return;
        const sourceId = String(values.get("source_run_id") || "");
        if (sourceId && state.runId === sourceId && !(await finishPendingPlanSave(projectContext()))) return;
        const body = {title: values.get("title"), premise: values.get("premise"), source_run_id: sourceId};
        showStatus(uiText("正在创建剧集…"));
        const {series} = await postWithReceipt("/api/series", body, "series", "剧集");
        selected = series.series_id;
        setCreationReceipt({ seriesId: selected, sourceId, series });
        renderCreationReceipt();
        await openCreated();
      } else if (form.hasAttribute("data-series-episode")) {
        if (creationReceipt) return;
        const brief = String(values.get("brief") || "").trim();
        const assetVersions = Array.from(values).filter(([key, value]) => key.startsWith("asset:") && value)
          .map(([key, value]) => ({asset_id: key.slice("asset:".length), revision: Number(value)}))
          .sort((a, b) => a.asset_id.localeCompare(b.asset_id));
        const body = {title: values.get("title"), brief};
        if (assetVersions.length) body.asset_versions = assetVersions;
        showStatus(uiText("正在创建分集…"));
        const data = await postWithReceipt(`/api/series/${encodeURIComponent(selected)}/episodes`, body, "run_id", "分集");
        setCreationReceipt({ runId: data.run_id, brief });
        if (data.series) indexSeries(data.series);
        renderCreationReceipt();
        await openCreated();
      }
    });
  });
})();

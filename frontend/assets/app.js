(() => {
  "use strict";

  const MAX_SEED = 9223372036854775807n;
  const HISTORY_KEY = "questforgeai.history.v1";
  const HISTORY_LIMIT = 50;
  const fields = [
    ["tema", "Tema"], ["dificuldade", "Dificuldade"], ["tipo", "Tipo"], ["titulo", "Título"],
    ["contexto", "Contexto"], ["objetivo", "Objetivo"], ["obstaculo", "Obstáculo"], ["recompensa", "Recompensa"],
  ];
  const form = document.querySelector("#mission-form");
  const resultsList = document.querySelector("#results-list");
  const emptyState = document.querySelector("#empty-state");
  const generateButton = document.querySelector("#generate-button");
  const formError = document.querySelector("#form-error");
  const toast = document.querySelector("#toast");
  const resultActions = document.querySelector("#result-actions");
  const rerunActions = document.querySelector("#rerun-actions");
  const systemStatus = document.querySelector("#system-status");
  let currentMissions = [];
  let lastRequest = null;
  let busy = false;
  let toastTimer;
  let exampleContext = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fullMission(mission) {
    return fields.map(([key, label]) => `[${label.toLocaleUpperCase("pt-BR")}] ${mission[key] ?? ""}`).join("\n") + "\n[FIM]";
  }

  function showToast(message) {
    toast.textContent = message;
    toast.hidden = false;
    window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => { toast.hidden = true; }, 3200);
  }

  function showFormError(message) {
    formError.textContent = message;
    formError.hidden = !message;
  }

  function apiMessage(payload, fallback) {
    if (typeof payload?.detail === "string") return payload.detail;
    if (Array.isArray(payload?.errors)) {
      return payload.errors.map((entry) => `${entry.campo ? `${entry.campo}: ` : ""}${entry.mensagem}`).join(" ");
    }
    return fallback;
  }

  async function requestJson(path, options = {}, timeoutMs = 45000) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(path, { ...options, signal: controller.signal, cache: "no-store" });
      const raw = await response.text();
      let payload = {};
      try {
        // Preserva seeds inteiras de até 63 bits, que excedem a precisão numérica do JavaScript.
        payload = JSON.parse(raw.replace(/("seed"\s*:\s*)(-?\d+)/g, "$1\"$2\""));
      } catch {
        throw new Error("O backend retornou uma resposta que não é JSON válido.");
      }
      if (!response.ok) throw new Error(apiMessage(payload, `O backend respondeu com HTTP ${response.status}.`));
      return payload;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("A solicitação demorou demais. Verifique o estado da IA e tente novamente.");
      if (error instanceof TypeError) throw new Error("Não foi possível acessar o backend local. Verifique se a IA está disponível.");
      throw error;
    } finally {
      window.clearTimeout(timer);
    }
  }

  function setHealth(online, detail = "") {
    systemStatus.dataset.state = online ? "online" : "offline";
    const label = systemStatus.querySelector(".status-label");
    label.textContent = online ? "IA disponível" : "IA indisponível";
    systemStatus.setAttribute("aria-label", detail || label.textContent);
    const aboutState = document.querySelector("#about-model-state");
    aboutState.dataset.state = online ? "online" : "offline";
    aboutState.textContent = online ? "Modelo carregado" : "Modelo indisponível";
  }

  async function refreshHealth() {
    try {
      const health = await requestJson("/health", {}, 4500);
      const online = health.status === "ok" && health.backend_disponivel && health.gerador_disponivel && health.checkpoint_carregado && health.base_conhecimento_carregada;
      setHealth(online, online ? "API, gerador, checkpoint e base de conhecimento disponíveis" : "O backend local está degradado");
      document.querySelector("#about-device").textContent = `Inferência em ${health.dispositivo_inferencia.toUpperCase()}`;
    } catch {
      setHealth(false, "Não foi possível consultar a saúde do backend local");
      document.querySelector("#about-device").textContent = "Estado não consultado";
    }
  }

  async function loadModelInfo() {
    try {
      const info = await requestJson("/api/v1/model/info", {}, 6000);
      document.querySelector("#about-parameters").textContent = info.parametros_neurais?.toLocaleString("pt-BR") ?? "Não informado";
      document.querySelector("#about-strategy").textContent = info.estrategia_geracao || "Não informado";
      document.querySelector("#about-version").textContent = info.versao_gerador || "Não informado";
      document.querySelector("#about-inference").textContent = `Local · ${info.dispositivo || "CPU"}`;
      document.querySelector("#about-device").textContent = `Inferência em ${(info.dispositivo || "cpu").toUpperCase()}`;
      if (!info.checkpoint_carregado || !info.base_conhecimento_disponivel) setHealth(false, "Checkpoint ou base de conhecimento indisponível");
    } catch {
      document.querySelector("#about-parameters").textContent = "Indisponível";
      document.querySelector("#about-strategy").textContent = "Indisponível";
      document.querySelector("#about-version").textContent = "Indisponível";
      document.querySelector("#about-inference").textContent = "Sem conexão com a IA";
    }
  }

  function readRequest() {
    const theme = form.elements.tema.value.trim();
    const type = form.elements.tipo.value.trim();
    const difficulty = form.elements.dificuldade.value;
    const description = form.elements.descricao.value.trim();
    const universe = form.elements.universo.value.trim();
    const constraints = form.elements.restricoes.value.trim();
    const quantityRaw = form.elements.quantidade.value;
    const seedRaw = form.elements.seed.value.trim();
    if (!theme) throw new Error("Informe o tema da missão.");
    if (theme.length > 120) throw new Error("O tema deve ter até 120 caracteres.");
    if (!type) throw new Error("Informe o tipo de missão.");
    if (type.length > 120) throw new Error("O tipo deve ter até 120 caracteres.");
    if (!["Fácil", "Média", "Difícil"].includes(difficulty)) throw new Error("Selecione uma dificuldade válida.");
    if (!/^[1-5]$/.test(quantityRaw)) throw new Error("A quantidade deve ser um número inteiro entre 1 e 5.");
    if (description.length > 2000 || universe.length > 500 || constraints.length > 1000) throw new Error("Um dos campos de contexto excede o limite permitido.");
    if (seedRaw && !/^[0-9]{1,19}$/.test(seedRaw)) throw new Error("A seed deve conter somente dígitos inteiros positivos.");
    if (seedRaw) {
      const seedValue = BigInt(seedRaw);
      if (seedValue > MAX_SEED) throw new Error("A seed deve ser menor ou igual a 9.223.372.036.854.775.807.");
      if (seedValue + BigInt(quantityRaw) - 1n > MAX_SEED) throw new Error("A seed não cobre toda a quantidade de missões solicitada.");
    }
    return { tema: theme, tipo: type, dificuldade: difficulty, descricao: description, universo: universe, restricoes: constraints, quantidade: Number(quantityRaw), seed: seedRaw || null };
  }

  function requestBody(request) {
    const body = JSON.stringify({ ...request, seed: null });
    return request.seed === null ? body : body.replace('"seed":null', `"seed":${request.seed}`);
  }

  function addHistory(missions, request) {
    try {
      const previous = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      const entries = Array.isArray(previous) ? previous : [];
      const newEntries = missions.map((mission) => ({ id: `${Date.now()}-${mission.seed}-${Math.random().toString(16).slice(2, 8)}`, createdAt: new Date().toISOString(), mission, request: { ...request } }));
      localStorage.setItem(HISTORY_KEY, JSON.stringify([...newEntries, ...entries].slice(0, HISTORY_LIMIT)));
      renderHistory();
      return true;
    } catch {
      return false;
    }
  }

  function createMissionCard(mission, index) {
    const card = element("article", "mission-card");
    card.setAttribute("aria-labelledby", `mission-title-${index}`);
    const head = element("div", "mission-card-head");
    const titleGroup = element("div");
    const overline = element("div", "mission-overline", "✦ MISSÃO FORJADA");
    const title = element("h3", "", mission.titulo);
    title.id = `mission-title-${index}`;
    const titleRow = element("div", "mission-title-row");
    titleRow.append(title);
    const copyTitle = element("button", "copy-field", "Copiar título");
    copyTitle.type = "button";
    copyTitle.dataset.action = "copy-field";
    copyTitle.dataset.index = String(index);
    copyTitle.dataset.field = "titulo";
    titleRow.append(copyTitle);
    titleGroup.append(overline, titleRow);
    const validation = element("span", "validation-pill", mission.validacao?.valid ? "Estrutura válida" : "Verificar missão");
    head.append(titleGroup, validation);

    const meta = element("div", "mission-meta");
    [["tema", mission.tema], ["tipo", mission.tipo], ["dificuldade", mission.dificuldade]].forEach(([key, value]) => {
      const tag = element("span", "meta-tag");
      tag.append(element("span", "", value));
      const copy = element("button", "copy-field", "Copiar");
      copy.type = "button"; copy.dataset.action = "copy-field"; copy.dataset.index = String(index); copy.dataset.field = key;
      copy.setAttribute("aria-label", `Copiar ${key}`);
      tag.append(copy); meta.append(tag);
    });
    meta.append(element("span", "meta-tag meta-seed", `Seed ${mission.seed}`));
    const fieldList = element("div", "mission-fields");
    for (const [key, label] of fields.slice(4)) {
      const field = element("section", "mission-field");
      const labelRow = element("div", "mission-field-title");
      labelRow.append(element("span", "", label));
      const copy = element("button", "copy-field", "Copiar");
      copy.type = "button";
      copy.dataset.action = "copy-field";
      copy.dataset.index = String(index);
      copy.dataset.field = key;
      copy.setAttribute("aria-label", `Copiar campo ${label}`);
      labelRow.append(copy);
      field.append(labelRow, element("p", "", mission[key] || "—"));
      fieldList.append(field);
    }
    const actions = element("div", "mission-card-actions");
    [["copy-mission", "Copiar missão"], ["export-txt", "Baixar TXT"], ["export-json", "Baixar JSON"]].forEach(([action, label]) => {
      const button = element("button", "button button-small", label);
      button.type = "button";
      button.dataset.action = action;
      button.dataset.index = String(index);
      actions.append(button);
    });
    card.append(head, meta, fieldList);
    if (Array.isArray(mission.avisos) && mission.avisos.length) {
      const warnings = element("div", "mission-warnings", mission.avisos.join(" "));
      warnings.setAttribute("role", "note");
      card.append(warnings);
    }
    card.append(actions);
    return card;
  }

  function renderResults(missions) {
    resultsList.replaceChildren();
    currentMissions = missions;
    emptyState.hidden = missions.length > 0;
    if (!missions.length) resultsList.append(emptyState);
    missions.forEach((mission, index) => resultsList.append(createMissionCard(mission, index)));
    resultActions.hidden = missions.length === 0;
    rerunActions.hidden = missions.length === 0;
  }

  async function generate(request) {
    if (busy) return;
    busy = true;
    generateButton.disabled = true;
    generateButton.querySelector("span:last-child").textContent = "Gerando…";
    showFormError("");
    try {
      const data = await requestJson("/api/v1/missions/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json; charset=utf-8", Accept: "application/json" },
        body: requestBody(request),
      });
      if (!Array.isArray(data.missoes) || data.missoes.length !== data.quantidade) throw new Error("A resposta do backend não corresponde à quantidade solicitada.");
      lastRequest = { ...request, seed: data.missoes[0]?.seed ?? request.seed };
      renderResults(data.missoes);
      const historySaved = addHistory(data.missoes, { ...request, seed: data.missoes[0]?.seed ?? request.seed });
      showToast(historySaved
        ? `${data.quantidade} ${data.quantidade === 1 ? "missão gerada" : "missões geradas"} pelo QuestForgeAI.`
        : "Missão gerada, mas o navegador não conseguiu salvar o histórico local.");
    } catch (error) {
      showFormError(error.message || "Falha inesperada na comunicação com a IA local.");
      await refreshHealth();
    } finally {
      busy = false;
      generateButton.disabled = false;
      updateGenerateLabel();
    }
  }

  function download(filename, content, mimeType) {
    const blob = new Blob([content], { type: `${mimeType};charset=utf-8` });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function safeName(value) {
    return (value || "missao").normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-zA-Z0-9]+/g, "-").replace(/^-|-$/g, "").toLowerCase() || "missao";
  }

  function exportMission(mission, format, prefix = "") {
    const name = `${prefix}${safeName(mission.titulo)}`;
    if (format === "json") download(`${name}.json`, JSON.stringify(mission, null, 2), "application/json");
    else download(`${name}.txt`, fullMission(mission), "text/plain");
  }

  function getHistory() {
    try {
      const parsed = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      return Array.isArray(parsed) ? parsed.filter((entry) => entry && entry.mission && entry.createdAt) : [];
    } catch {
      showToast("O histórico local não pôde ser lido; o gerador continua disponível.");
      return [];
    }
  }

  function renderHistory() {
    const query = document.querySelector("#history-search").value.trim().toLocaleLowerCase("pt-BR");
    const difficulty = document.querySelector("#history-difficulty").value;
    const entries = getHistory().filter(({ mission }) => {
      const matchesText = !query || `${mission.titulo} ${mission.tema}`.toLocaleLowerCase("pt-BR").includes(query);
      return matchesText && (!difficulty || mission.dificuldade === difficulty);
    });
    const container = document.querySelector("#history-list");
    container.replaceChildren();
    for (const entry of entries) {
      const card = element("article", "history-card");
      const date = new Date(entry.createdAt).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
      card.append(element("div", "history-card-meta", `${entry.mission.dificuldade} · ${date}`), element("h3", "", entry.mission.titulo), element("p", "", entry.mission.tema));
      const actions = element("div", "history-card-actions");
      const open = element("button", "button button-small", "Reabrir");
      open.type = "button"; open.dataset.action = "history-open"; open.dataset.id = entry.id;
      const txt = element("button", "button button-small", "Exportar TXT");
      txt.type = "button"; txt.dataset.action = "history-txt"; txt.dataset.id = entry.id;
      const json = element("button", "button button-small", "Exportar JSON");
      json.type = "button"; json.dataset.action = "history-json"; json.dataset.id = entry.id;
      const remove = element("button", "button button-quiet", "Excluir");
      remove.type = "button"; remove.dataset.action = "history-delete"; remove.dataset.id = entry.id;
      actions.append(open, txt, json, remove);
      card.append(actions);
      container.append(card);
    }
    document.querySelector("#history-empty").hidden = entries.length > 0 || getHistory().length > 0;
    if (!entries.length && getHistory().length > 0) {
      const empty = element("p", "empty-state", "Nenhum resultado encontrado para os filtros atuais.");
      container.append(empty);
    }
  }

  function switchView(name) {
    document.querySelectorAll(".view").forEach((view) => { view.hidden = view.id !== `view-${name}`; });
    document.querySelectorAll(".nav-link").forEach((button) => {
      const active = button.dataset.view === name;
      button.classList.toggle("is-active", active);
      if (active) button.setAttribute("aria-current", "page"); else button.removeAttribute("aria-current");
    });
    if (name === "history") renderHistory();
    if (name === "about") loadModelInfo();
    document.querySelector("#main-content").focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleAction(event) {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const { action, index, field, id } = button.dataset;
    const mission = currentMissions[Number(index)];
    if (action === "copy-field" && mission) copyText(mission[field]);
    else if (action === "copy-mission" && mission) copyText(fullMission(mission));
    else if (action === "export-txt" && mission) exportMission(mission, "txt");
    else if (action === "export-json" && mission) exportMission(mission, "json");
    else if (action === "export-all-txt") download("questforge-missoes.txt", currentMissions.map(fullMission).join("\n\n────────────────────────\n\n"), "text/plain");
    else if (action === "export-all-json") download("questforge-missoes.json", JSON.stringify(currentMissions, null, 2), "application/json");
    else if (action === "rerun-same" && lastRequest) generate({ ...lastRequest });
    else if (action === "rerun-new" && lastRequest) generate({ ...lastRequest, seed: randomSeed() });
    else if (action.startsWith("history-")) handleHistoryAction(action, id);
  }

  async function copyText(value) {
    try {
      await navigator.clipboard.writeText(value);
      showToast("Conteúdo copiado.");
    } catch {
      showToast("Não foi possível copiar. Selecione o texto e tente novamente.");
    }
  }

  function handleHistoryAction(action, id) {
    const entries = getHistory();
    const entry = entries.find((item) => item.id === id);
    if (action === "history-delete") {
      try { localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.filter((item) => item.id !== id))); renderHistory(); showToast("Registro excluído do histórico."); }
      catch { showToast("Não foi possível atualizar o histórico local."); }
    } else if (entry && action === "history-txt") exportMission(entry.mission, "txt");
    else if (entry && action === "history-json") exportMission(entry.mission, "json");
    else if (entry && action === "history-open") {
      exampleContext = null;
      currentMissions = [entry.mission];
      lastRequest = entry.request || { tema: entry.mission.tema, tipo: entry.mission.tipo, dificuldade: entry.mission.dificuldade, quantidade: 1, seed: entry.mission.seed, descricao: "", universo: "", restricoes: "" };
      form.elements.tema.value = lastRequest.tema;
      form.elements.tipo.value = lastRequest.tipo;
      form.elements.dificuldade.value = lastRequest.dificuldade;
      form.elements.descricao.value = lastRequest.descricao || "";
      form.elements.universo.value = lastRequest.universo || "";
      form.elements.restricoes.value = lastRequest.restricoes || "";
      form.elements.quantidade.value = "1";
      form.elements.seed.value = String(entry.mission.seed);
      updateCounters();
      updateAdvancedSummary();
      renderResults(currentMissions);
      switchView("generator");
    }
  }

  function randomSeed() {
    const values = new Uint32Array(2);
    crypto.getRandomValues(values);
    const candidate = (BigInt(values[0]) << 32n) | BigInt(values[1]);
    return String(candidate % (BigInt(Number.MAX_SAFE_INTEGER) - 1n) + 1n);
  }

  function updateCounters() {
    document.querySelector("#theme").parentElement.querySelector(".field-hint span").textContent = `${form.elements.tema.value.length}/120`;
    document.querySelector("#description").parentElement.querySelector(".field-hint span").textContent = `${form.elements.descricao.value.length}/2000`;
  }

  function updateAdvancedSummary() {
    const state = document.querySelector("#advanced-summary-state");
    if (!state) return;
    const active = [];
    if (form.elements.universo.value.trim()) active.push("universo ativo");
    if (form.elements.restricoes.value.trim()) active.push("restrições ativas");
    state.textContent = active.length ? ` · ${active.join(" e ")}` : " · sem contexto adicional";
  }

  function clearUnusedExampleContext() {
    if (!exampleContext) return;
    let removed = false;
    for (const name of ["universo", "restricoes"]) {
      if (exampleContext[name] !== null && form.elements[name].value === exampleContext[name]) {
        form.elements[name].value = "";
        removed = true;
      }
      exampleContext[name] = null;
    }
    if (removed) {
      document.querySelector(".advanced-fields details").open = false;
      updateAdvancedSummary();
      showToast("O contexto avançado preenchido pelo exemplo foi removido após alterar o pedido.");
    }
    exampleContext = null;
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    try { generate(readRequest()); }
    catch (error) { showFormError(error.message); }
  });
  document.querySelector("#clear-button").addEventListener("click", () => {
    form.reset();
    exampleContext = null;
    document.querySelector("#quantity").value = "1";
    document.querySelector(".advanced-fields details").open = false;
    showFormError("");
    renderResults([]);
    updateCounters();
    updateGenerateLabel();
    updateAdvancedSummary();
  });
  document.querySelector("#example-button").addEventListener("click", () => {
    showFormError("");
    document.querySelector(".advanced-fields details").open = true;
    form.elements.tema.value = "Civilização submarina";
    form.elements.tipo.value = "Resgate";
    form.elements.dificuldade.value = "Difícil";
    form.elements.descricao.value = "Uma falha no reator de cristais ameaça os habitats de uma cidade submersa.";
    form.elements.universo.value = "Uma civilização submarina que utiliza cristais como fonte de energia";
    form.elements.restricoes.value = "O resgate deve preservar os cristais e evitar danos aos habitats.";
    form.elements.seed.value = "15015";
    exampleContext = {
      universo: form.elements.universo.value,
      restricoes: form.elements.restricoes.value,
    };
    updateCounters();
    updateAdvancedSummary();
    form.elements.tema.focus();
  });
  document.querySelector("#mission-form").addEventListener("input", (event) => {
    updateCounters();
    if (["tema", "tipo", "dificuldade", "descricao"].includes(event.target.name)) clearUnusedExampleContext();
    else if (["universo", "restricoes"].includes(event.target.name) && exampleContext) {
      exampleContext[event.target.name] = null;
      if (Object.values(exampleContext).every((value) => value === null)) exampleContext = null;
    }
    updateAdvancedSummary();
  });
  document.querySelector("#quantity").addEventListener("input", updateGenerateLabel);
  document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));
  resultsList.addEventListener("click", handleAction);
  resultActions.addEventListener("click", handleAction);
  rerunActions.addEventListener("click", handleAction);
  document.querySelector("#history-list").addEventListener("click", handleAction);
  document.querySelector("#history-search").addEventListener("input", renderHistory);
  document.querySelector("#history-difficulty").addEventListener("change", renderHistory);
  document.querySelector("#clear-history").addEventListener("click", () => {
    if (!getHistory().length) { showToast("O histórico já está vazio."); return; }
    if (!window.confirm("Excluir todas as missões salvas neste navegador? Esta ação não pode ser desfeita.")) return;
    try { localStorage.removeItem(HISTORY_KEY); renderHistory(); showToast("Histórico local limpo."); }
    catch { showToast("Não foi possível limpar o histórico local."); }
  });

  updateCounters();
  updateAdvancedSummary();
  updateGenerateLabel();
  refreshHealth();
  loadModelInfo();
  window.setInterval(refreshHealth, 30000);

  function updateGenerateLabel() {
    if (!busy) generateButton.querySelector("span:last-child").textContent = Number(form.elements.quantidade.value) > 1 ? "Gerar missões" : "Gerar missão";
  }
})();

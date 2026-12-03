(() => {
  "use strict";

  const MAX_SEED = 9223372036854775807n;
  const OFFICIAL_THEMES = ["Fantasia", "Medieval", "Ficção científica", "Futurista"];
  const OFFICIAL_TYPES = ["Exploração", "Combate", "Investigação", "Sobrevivência", "Diplomacia e intriga social"];
  const OFFICIAL_DIFFICULTIES = ["Fácil", "Médio", "Difícil"];
  const HISTORY_KEY = "questforgeai.history.v1";
  const HISTORY_LIMIT = 50;
  const fields = [
    ["tema", "Tema"], ["dificuldade", "Dificuldade"], ["tipo", "Tipo"], ["titulo", "Título"],
    ["contexto", "Contexto"], ["objetivo", "Objetivo"], ["obstaculo", "Obstáculo"], ["recompensa", "Recompensa"],
  ];
  const form = document.querySelector("#mission-form");
  const resultsList = document.querySelector("#results-list");
  const missionPanel = document.querySelector("#mission-panel");
  const formHeading = document.querySelector("#form-heading");
  const resultView = document.querySelector("#mission-result-view");
  const resultTitle = document.querySelector("#mission-result-title");
  const resultSummary = document.querySelector("#mission-result-summary");
  const localNote = document.querySelector("#local-note");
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
  let randomFramesByTheme = {};
  let v5TrainingContextsByTheme = {};
  let previousMissionSignature = null;
  try { previousMissionSignature = window.sessionStorage.getItem("questforgeai.last-mission-signature"); } catch { /* storage can be disabled */ }
  let previousMissionIntent = null;
  try { previousMissionIntent = window.sessionStorage.getItem("questforgeai.last-mission-intent"); } catch { /* storage can be disabled */ }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function fullMission(mission) {
    return fields.map(([key, label]) => `[${label.toLocaleUpperCase("pt-BR")}] ${mission[key] ?? ""}`).join("\n") + "\n[FIM]";
  }

  function missionSignature(mission) {
    return JSON.stringify(["tema", "dificuldade", "tipo", "titulo", "contexto", "objetivo", "obstaculo", "recompensa"]
      .map((key) => String(mission[key] ?? "").trim()));
  }

  function recentMissionSignatures(limit = 20) {
    try {
      const entries = JSON.parse(window.localStorage.getItem(HISTORY_KEY) || "[]");
      if (!Array.isArray(entries)) return [];
      return [...new Set(entries
        .map((entry) => entry?.mission)
        .filter(Boolean)
        .map(missionSignature))].slice(0, limit);
    } catch { return []; }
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
      randomFramesByTheme = info.quadros_aleatorios_por_tema || {};
      v5TrainingContextsByTheme = info.transformer_v5_contextos_por_tema || {};
      updateContextOptions(form.elements.tema.value);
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
      form.elements.contexto_id.disabled = true;
    }
  }

  function updateContextOptions(theme) {
    const select = form.elements.contexto_id;
    select.replaceChildren();
    select.append(element("option", "", "Contexto aleatório"));
    select.options[0].value = "";
    select.value = "";
    select.disabled = true;
    updateRandomContextPreview(theme);
  }

  function updateRandomContextPreview(theme) {
    const preview = document.querySelector("#random-context-preview");
    const list = document.querySelector("#random-context-list");
    const useV5 = document.querySelector("#v5-experimental").checked;
    const contexts = useV5 ? (v5TrainingContextsByTheme[theme] || []) : (randomFramesByTheme[theme] || []);
    preview.querySelector("strong").textContent = useV5
      ? "Contextos do treino disponíveis neste tema"
      : "Cenários que podem sair no modo aleatório";
    preview.querySelector("p").textContent = useV5
      ? "O contexto será escolhido pela seed entre os contextos de treino compatíveis com o tema, tipo e dificuldade:"
      : "O contexto será escolhido automaticamente ao gerar a missão:";
    list.replaceChildren();
    for (const frame of contexts) {
      const event = String(frame.evento || "").trim();
      const conflict = String(frame.conflito || "").trim();
      if (!event || (!useV5 && !conflict)) continue;
      const item = element("li", "", useV5 ? event : `${event.charAt(0).toLocaleUpperCase("pt-BR")}${event.slice(1)} — ${conflict}`);
      list.append(item);
    }
    preview.hidden = !OFFICIAL_THEMES.includes(theme) || list.children.length === 0;
  }

  function readRequest() {
    const theme = form.elements.tema.value.trim();
    const type = form.elements.tipo.value.trim();
    const difficulty = form.elements.dificuldade.value;
    const quantityRaw = form.elements.quantidade.value;
    const seedRaw = form.elements.seed.value.trim();
    if (!theme) throw new Error("Informe o tema da missão.");
    if (!OFFICIAL_THEMES.includes(theme)) throw new Error("Selecione Fantasia, Medieval, Ficção científica ou Futurista.");
    if (!type) throw new Error("Informe o tipo de missão.");
    if (!OFFICIAL_TYPES.includes(type)) throw new Error("Selecione um dos cinco tipos oficiais de missão.");
    if (!OFFICIAL_DIFFICULTIES.includes(difficulty)) throw new Error("Selecione Fácil, Médio ou Difícil.");
    const useV5 = document.querySelector("#v5-experimental").checked;
    if (useV5 && quantityRaw !== "1") throw new Error("O modo experimental V5 gera uma missão por vez.");
    if (!/^[1-5]$/.test(quantityRaw)) throw new Error("A quantidade deve ser um número inteiro entre 1 e 5.");
    if (seedRaw && !/^[0-9]{1,19}$/.test(seedRaw)) throw new Error("A seed deve conter somente dígitos inteiros positivos.");
    if (seedRaw) {
      const seedValue = BigInt(seedRaw);
      if (seedValue > MAX_SEED) throw new Error("A seed deve ser menor ou igual a 9.223.372.036.854.775.807.");
      if (seedValue + BigInt(quantityRaw) - 1n > MAX_SEED) throw new Error("A seed não cobre toda a quantidade de missões solicitada.");
    }
    return { tema: theme, tipo: type, dificuldade: difficulty, contexto_id: null, quantidade: Number(quantityRaw), seed: seedRaw || null, modo_v5: useV5 };
  }

  function requestBody(request) {
    const { modo_v5, ...apiRequest } = request;
    const body = JSON.stringify({ ...apiRequest, seed: null });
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
    const isTransformer = mission.fonte === "transformer" || mission.metadados?.fonte === "transformer";
    const validationLabel = mission.validacao?.valid
      ? (isTransformer ? "Estrutura válida · narrativa não validada" : "Estrutura válida")
      : (isTransformer ? "Saída rejeitada · revisar" : "Verificar missão");
    const validation = element("span", "validation-pill", validationLabel);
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
    if (mission.metadados?.contexto_automatico) {
      meta.append(element("span", "meta-tag", `Contexto automático: ${mission.metadados.contexto_automatico}`));
    }
    if (mission.metadados?.motor) meta.append(element("span", "meta-tag", `Motor: ${mission.metadados.motor}`));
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
    if (missions.length) {
      previousMissionSignature = missionSignature(missions[missions.length - 1]);
      try { window.sessionStorage.setItem("questforgeai.last-mission-signature", previousMissionSignature); } catch { /* repetition guard still works for this page */ }
      previousMissionIntent = missions[missions.length - 1].metadados?.intencao || null;
      try {
        if (previousMissionIntent) window.sessionStorage.setItem("questforgeai.last-mission-intent", previousMissionIntent);
      } catch { /* intent guard still works for this page */ }
    }
    missions.forEach((mission, index) => resultsList.append(createMissionCard(mission, index)));
    const showingMission = missions.length > 0;
    formHeading.hidden = showingMission;
    form.hidden = showingMission;
    localNote.hidden = showingMission;
    resultView.hidden = !showingMission;
    missionPanel.setAttribute("aria-labelledby", showingMission ? "mission-result-title" : "form-title");
    resultTitle.textContent = missions.length === 1 ? "Missão gerada" : `${missions.length} missões geradas`;
    resultSummary.textContent = missions.length === 1 ? "Sua missão está pronta." : "Suas missões estão prontas.";
    resultActions.hidden = missions.length < 2;
    rerunActions.hidden = !showingMission;
  }

  function startNewMission() {
    lastRequest = null;
    form.reset();
    form.elements.quantidade.value = "1";
    form.elements.quantidade.disabled = false;
    updateContextOptions("", "");
    showFormError("");
    renderResults([]);
    updateGenerateLabel();
    form.elements.tema.focus();
  }

  async function generate(request) {
    if (busy) return;
    busy = true;
    generateButton.disabled = true;
    generateButton.querySelector("span:last-child").textContent = "Gerando\u2026";
    showFormError("");
    try {
      const automaticSeed = request.seed === null;
      const maxAttempts = 1;
      let activeRequest = { ...request, seed: automaticSeed ? randomSeed() : request.seed };
      const useV5 = Boolean(request.modo_v5);
      const avoidedSignatures = automaticSeed && !useV5
        ? [...new Set([previousMissionSignature, ...recentMissionSignatures()].filter(Boolean))].slice(0, 20)
        : [];
      if (avoidedSignatures.length) activeRequest.evitar_assinaturas = avoidedSignatures;
      if (automaticSeed && previousMissionIntent && !useV5) activeRequest.evitar_intencao = previousMissionIntent;
      let data;
      let unique = false;
      for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
        const route = useV5 ? "/api/v1/missions/generate/transformer-v5-experimental" : "/api/v1/missions/generate";
        data = await requestJson(route, {
          method: "POST",
          headers: { "Content-Type": "application/json; charset=utf-8", Accept: "application/json" },
          body: requestBody(activeRequest),
        });
        if (!Array.isArray(data.missoes) || data.missoes.length !== data.quantidade) throw new Error("A resposta do backend n\u00e3o corresponde \u00e0 quantidade solicitada.");
        if (useV5) { unique = true; break; }
        const signatures = data.missoes.map(missionSignature);
        const avoided = new Set(avoidedSignatures);
        unique = !automaticSeed || signatures.every((signature, index) => !avoided.has(signature) && signatures.indexOf(signature) === index);
        if (unique) break;
        if (attempt + 1 < maxAttempts) activeRequest = { ...activeRequest, seed: randomSeed() };
      }
      if (!unique) throw new Error("O gerador repetiu uma miss\u00e3o anterior. Tente novamente ou altere o contexto.");
      lastRequest = { ...activeRequest, seed: data.missoes[0]?.seed ?? activeRequest.seed };
      renderResults(data.missoes);
      const historySaved = addHistory(data.missoes, { ...activeRequest, seed: data.missoes[0]?.seed ?? activeRequest.seed });
      showToast(useV5 ? (data.missoes[0]?.validacao?.valid ? "Saída neural V5 gerada; revise a coerência narrativa." : "Saída neural V5 rejeitada pelos validadores; sem fallback simbólico.") : historySaved
        ? `${data.quantidade} ${data.quantidade === 1 ? "miss\u00e3o gerada" : "miss\u00f5es geradas"} pelo QuestForgeAI.`
        : "Miss\u00e3o gerada, mas o navegador n\u00e3o conseguiu salvar o hist\u00f3rico local.");
    } catch (error) {
      showFormError(error.message || "Falha inesperada na comunica\u00e7\u00e3o com a IA local.");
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
    else if (action === "new-mission") startNewMission();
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
      try { localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.filter((item) => item.id !== id))); renderHistory(); showToast("Registro exclu\u00eddo do hist\u00f3rico."); }
      catch { showToast("N\u00e3o foi poss\u00edvel atualizar o hist\u00f3rico local."); }
    } else if (entry && action === "history-txt") exportMission(entry.mission, "txt");
    else if (entry && action === "history-json") exportMission(entry.mission, "json");
    else if (entry && action === "history-open") {
      currentMissions = [entry.mission];
      const archived = entry.request || { tema: entry.mission.tema, tipo: entry.mission.tipo, dificuldade: entry.mission.dificuldade };
      const difficulty = archived.dificuldade === "M\u00e9dia" ? "M\u00e9dio" : archived.dificuldade;
      const supported = OFFICIAL_THEMES.includes(archived.tema) && OFFICIAL_TYPES.includes(archived.tipo)
        && OFFICIAL_DIFFICULTIES.includes(difficulty);
      form.elements.tema.value = supported ? archived.tema : "";
      form.elements.tipo.value = supported ? archived.tipo : "";
      form.elements.dificuldade.value = supported ? difficulty : "M\u00e9dio";
      updateContextOptions(supported ? archived.tema : "");
      form.elements.quantidade.value = "1";
      form.elements.seed.value = String(entry.mission.seed);
      lastRequest = supported ? {
        tema: archived.tema, tipo: archived.tipo, dificuldade: difficulty,
        contexto_id: null, quantidade: 1, seed: entry.mission.seed,
      } : null;
      if (!supported) {
        rerunActions.hidden = true;
        showToast("Este registro foi preservado, mas suas op\u00e7\u00f5es n\u00e3o pertencem ao escopo atual. Selecione tema e tipo oficiais para gerar novamente.");
      } else if (["descricao", "universo", "restricoes"].some((name) => typeof archived[name] === "string" && archived[name].trim())) {
        showToast("Registro antigo preservado. A nova gera\u00e7\u00e3o ignora os campos livres removidos.");
      }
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

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    try { generate(readRequest()); }
    catch (error) { showFormError(error.message); }
  });
  document.querySelector("#clear-button").addEventListener("click", () => {
    form.reset();
    form.elements.quantidade.disabled = false;
    updateContextOptions("", "");
    document.querySelector("#quantity").value = "1";
    showFormError("");
    renderResults([]);
    updateGenerateLabel();
  });
  document.querySelector("#example-button").addEventListener("click", () => {
    showFormError("");
    const examples = {
      "Fantasia": ["Explora\u00e7\u00e3o", "Dif\u00edcil", "15023"],
      "Medieval": ["Diplomacia e intriga social", "M\u00e9dio", "15024"],
      "Fic\u00e7\u00e3o cient\u00edfica": ["Investiga\u00e7\u00e3o", "Dif\u00edcil", "15025"],
      "Futurista": ["Combate", "M\u00e9dio", "15026"],
    };
    const theme = OFFICIAL_THEMES.includes(form.elements.tema.value) ? form.elements.tema.value : "Fantasia";
    const [type, difficulty, seed] = examples[theme];
    form.elements.tema.value = theme;
    updateContextOptions(theme);
    form.elements.tipo.value = type;
    form.elements.dificuldade.value = difficulty;
    form.elements.seed.value = seed;
    form.elements.tema.focus();
  });
  form.elements.tema.addEventListener("change", () => updateContextOptions(form.elements.tema.value));
  document.querySelector("#quantity").addEventListener("input", updateGenerateLabel);
  document.querySelector("#v5-experimental").addEventListener("change", (event) => {
    const quantity = document.querySelector("#quantity");
    quantity.disabled = event.target.checked;
    if (event.target.checked) quantity.value = "1";
    updateContextOptions(form.elements.tema.value);
    updateGenerateLabel();
  });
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

  updateContextOptions("", "");
  updateGenerateLabel();
  refreshHealth();
  loadModelInfo();
  window.setInterval(refreshHealth, 30000);

  function updateGenerateLabel() {
    if (!busy) generateButton.querySelector("span:last-child").textContent = Number(form.elements.quantidade.value) > 1 ? "Gerar missões" : "Gerar missão";
  }
})();

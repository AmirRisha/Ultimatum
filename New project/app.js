import { RepeatedUltimatumSession } from "./src/session_engine.mjs";
import { MODES } from "./src/payoff_engine.mjs";
import { DEFAULT_FITTED_PARAMS } from "./src/types.mjs";
import { roundTo } from "./src/utils.mjs";

const elements = {
  modeSelect: document.querySelector("#modeSelect"),
  roundsInput: document.querySelector("#roundsInput"),
  stakeSelect: document.querySelector("#stakeSelect"),
  wealthSelect: document.querySelector("#wealthSelect"),
  offerUnitSelect: document.querySelector("#offerUnitSelect"),
  policyModeSelect: document.querySelector("#policyModeSelect"),
  startBtn: document.querySelector("#startBtn"),
  modelStatus: document.querySelector("#modelStatus"),

  decisionPanel: document.querySelector("#decisionPanel"),
  roundStatus: document.querySelector("#roundStatus"),
  mode1Block: document.querySelector("#mode1Block"),
  mode2Block: document.querySelector("#mode2Block"),
  botOfferText: document.querySelector("#botOfferText"),
  acceptBtn: document.querySelector("#acceptBtn"),
  rejectBtn: document.querySelector("#rejectBtn"),
  offerInputLabel: document.querySelector("#offerInputLabel"),
  offerInput: document.querySelector("#offerInput"),
  submitOfferBtn: document.querySelector("#submitOfferBtn"),
  decisionFeedback: document.querySelector("#decisionFeedback"),

  debugPanel: document.querySelector("#debugPanel"),
  debugInferredType: document.querySelector("#debugInferredType"),
  debugExpectedAccept: document.querySelector("#debugExpectedAccept"),
  debugBeliefs: document.querySelector("#debugBeliefs"),
  debugGridWrap: document.querySelector("#debugGridWrap"),
  debugGridBody: document.querySelector("#debugGridBody"),

  resultsPanel: document.querySelector("#resultsPanel"),
  payoffStatus: document.querySelector("#payoffStatus"),
  resultsBody: document.querySelector("#resultsBody"),
  downloadCsvBtn: document.querySelector("#downloadCsvBtn"),
  resetBtn: document.querySelector("#resetBtn"),
};

let fittedParams = { ...DEFAULT_FITTED_PARAMS };
let nnModel = null;
let session = null;
let calibrationMessage = "Calibration unavailable.";
let nnMessage = "NN unavailable.";

function show(element, visible) {
  if (!element) {
    return;
  }
  element.classList.toggle("hidden", !visible);
}

function toSessionParams(rawPayload) {
  if (!rawPayload) {
    return { ...DEFAULT_FITTED_PARAMS };
  }
  if (rawPayload.coefficients) {
    return {
      ...DEFAULT_FITTED_PARAMS,
      ...rawPayload.coefficients,
      priors: rawPayload.priors ?? DEFAULT_FITTED_PARAMS.priors,
    };
  }
  return {
    ...DEFAULT_FITTED_PARAMS,
    ...rawPayload,
    priors: rawPayload.priors ?? DEFAULT_FITTED_PARAMS.priors,
  };
}

async function loadFittedParams() {
  try {
    const response = await fetch("./data/fitted_params.json");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    fittedParams = toSessionParams(payload);
    calibrationMessage = `Calibration loaded (${payload.sample_size ?? "n/a"} rows).`;
  } catch (error) {
    fittedParams = { ...DEFAULT_FITTED_PARAMS };
    calibrationMessage = `Calibration file not found; using fallback defaults. (${error.message})`;
  }
}

async function loadNnModel() {
  try {
    const response = await fetch("./data/nn_model.json");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    nnModel = await response.json();
    nnMessage = `NN loaded (${nnModel.training?.rows ?? "n/a"} rows, loss ${
      nnModel.training?.loss ?? "n/a"
    }).`;
  } catch (error) {
    nnModel = null;
    nnMessage = `NN file not found; nn policy will fallback to belief. (${error.message})`;
  }
}

function renderModelStatus() {
  elements.modelStatus.textContent = `${calibrationMessage} ${nnMessage}`;
}

function currentMode() {
  return elements.modeSelect.value;
}

function updateOfferInputLabel() {
  const unit = elements.offerUnitSelect.value;
  const stake = Number(elements.stakeSelect.value);
  if (unit === "share") {
    elements.offerInputLabel.textContent = "Your offer (%)";
    elements.offerInput.min = "0";
    elements.offerInput.max = "100";
    elements.offerInput.step = "0.5";
    elements.offerInput.placeholder = "e.g. 25";
  } else {
    elements.offerInputLabel.textContent = "Your offer (rupees)";
    elements.offerInput.min = "0";
    elements.offerInput.max = String(stake);
    elements.offerInput.step = "1";
    elements.offerInput.placeholder = `0-${stake}`;
  }
}

function clearResultsTable() {
  elements.resultsBody.innerHTML = "";
}

function appendLastRecord() {
  if (!session) {
    return;
  }
  const records = session.getLogRecords();
  const record = records[records.length - 1];
  if (!record) {
    return;
  }
  const row = document.createElement("tr");
  row.innerHTML = `
    <td>${record.round}</td>
    <td>${record.offer_amount} (${roundTo(Number(record.offer_share) * 100, 1)}%)</td>
    <td>${record.accept_reject}</td>
    <td>${record.inferred_type}</td>
    <td>${record.expected_accept_prob}</td>
    <td>${record.decision_rationale}</td>
  `;
  elements.resultsBody.appendChild(row);
}

function updatePayoffStatus() {
  if (!session) {
    elements.payoffStatus.textContent = "";
    return;
  }
  const progress = session.getProgress();
  elements.payoffStatus.textContent = `Round ${Math.min(
    progress.roundIndex,
    progress.totalRounds
  )}/${progress.totalRounds} | Human payoff: ${roundTo(
    progress.cumulativePayoffs.human,
    2
  )} | Bot payoff: ${roundTo(progress.cumulativePayoffs.bot, 2)}`;
}

function renderModeBlocks() {
  const mode = currentMode();
  show(elements.mode1Block, mode === MODES.HUMAN_RESPONDER);
  show(elements.mode2Block, mode === MODES.HUMAN_PROPOSER);
}

function renderDebugPanel() {
  if (!session) {
    show(elements.debugPanel, false);
    return;
  }
  const debug = session.getDebugState();
  show(elements.debugPanel, true);

  elements.debugInferredType.textContent = `Policy: ${debug.policyMode ?? "belief"} | Inferred type: ${
    debug.inferredType ?? "n/a"
  }`;
  elements.debugExpectedAccept.textContent =
    debug.expectedAcceptProb === null || debug.expectedAcceptProb === undefined
      ? "Expected accept probability: n/a"
      : `Expected accept probability (current offer): ${roundTo(
          Number(debug.expectedAcceptProb),
          4
        )}`;
  elements.debugBeliefs.value = JSON.stringify(debug.beliefs ?? {}, null, 2);

  const hasGrid = Array.isArray(debug.proposerGrid) && debug.proposerGrid.length > 0;
  show(elements.debugGridWrap, hasGrid);
  if (!hasGrid) {
    elements.debugGridBody.innerHTML = "";
    return;
  }
  elements.debugGridBody.innerHTML = debug.proposerGrid
    .map(
      (item) => `
        <tr>
          <td>${item.offerAmount}</td>
          <td>${roundTo(Number(item.offerShare) * 100, 1)}%</td>
          <td>${roundTo(Number(item.expectedAcceptProb), 4)}</td>
          <td>${roundTo(Number(item.expectedValue), 2)}</td>
        </tr>
      `
    )
    .join("");
}

function finishSession() {
  if (!session) {
    return;
  }
  show(elements.decisionPanel, false);
  updatePayoffStatus();
  elements.decisionFeedback.textContent = "Session complete. Download CSV from Results.";
  renderDebugPanel();
}

function nextRoundPrompt() {
  if (!session) {
    return;
  }
  if (session.isComplete()) {
    finishSession();
    return;
  }

  const progress = session.getProgress();
  elements.roundStatus.textContent = `Round ${progress.roundIndex} of ${progress.totalRounds}`;
  if (currentMode() === MODES.HUMAN_RESPONDER) {
    const pending = session.startRoundForHumanResponderMode();
    elements.botOfferText.textContent = `Bot proposes ${pending.offerAmount} rupees (${roundTo(
      pending.offerShare * 100,
      1
    )}%).`;
    elements.decisionFeedback.textContent = pending.rationale;
  } else {
    elements.decisionFeedback.textContent =
      "Enter your offer and submit. Bot will infer proposer type online before responding.";
  }
  renderDebugPanel();
}

function startSession() {
  const config = {
    mode: currentMode(),
    policyMode: elements.policyModeSelect.value,
    rounds: Number(elements.roundsInput.value),
    stake: Number(elements.stakeSelect.value),
    wealth: Number(elements.wealthSelect.value),
  };
  session = new RepeatedUltimatumSession(
    config,
    {
      ...fittedParams,
      nnModel,
    },
    Math.random
  );

  show(elements.decisionPanel, true);
  show(elements.resultsPanel, true);
  renderModeBlocks();
  clearResultsTable();
  updateOfferInputLabel();
  updatePayoffStatus();
  renderDebugPanel();
  if (config.policyMode === "nn" && !nnModel) {
    elements.decisionFeedback.textContent = "NN mode requested but no model loaded; using belief mode.";
  }
  nextRoundPrompt();
}

function handleHumanResponse(accepted) {
  if (!session || session.isComplete()) {
    return;
  }
  const result = session.submitHumanResponse(accepted);
  elements.decisionFeedback.textContent = `You ${accepted ? "accepted" : "rejected"} ${result.offerAmount}. ${
    result.rationale
  }`;
  appendLastRecord();
  updatePayoffStatus();
  renderDebugPanel();
  nextRoundPrompt();
}

function parseOfferInput() {
  const rawValue = Number(elements.offerInput.value);
  if (!Number.isFinite(rawValue)) {
    throw new Error("Offer input must be numeric.");
  }
  const unit = elements.offerUnitSelect.value;
  if (unit === "share") {
    const percent = Math.max(0, Math.min(100, rawValue));
    return {
      offerInputMode: "share",
      offerShare: percent / 100,
    };
  }
  const stake = Number(elements.stakeSelect.value);
  const amount = Math.max(0, Math.min(stake, Math.round(rawValue)));
  return {
    offerInputMode: "amount",
    offerAmount: amount,
  };
}

function handleSubmitOffer() {
  if (!session || session.isComplete()) {
    return;
  }
  try {
    const parsed = parseOfferInput();
    const result = session.submitHumanOffer(parsed);
    elements.decisionFeedback.textContent = `Bot ${result.accepted ? "accepted" : "rejected"} your offer. ${
      result.rationale
    }`;
    appendLastRecord();
    updatePayoffStatus();
    elements.offerInput.value = "";
    renderDebugPanel();
    nextRoundPrompt();
  } catch (error) {
    elements.decisionFeedback.textContent = error.message;
  }
}

function downloadCsv() {
  if (!session) {
    return;
  }
  const modeShort = currentMode() === MODES.HUMAN_RESPONDER ? "mode1" : "mode2";
  const blob = new Blob([session.toCsv()], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `ultimatum_${modeShort}_stake${elements.stakeSelect.value}_wealth${elements.wealthSelect.value}.csv`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  elements.startBtn.addEventListener("click", startSession);
  elements.acceptBtn.addEventListener("click", () => handleHumanResponse(true));
  elements.rejectBtn.addEventListener("click", () => handleHumanResponse(false));
  elements.submitOfferBtn.addEventListener("click", handleSubmitOffer);
  elements.downloadCsvBtn.addEventListener("click", downloadCsv);
  elements.resetBtn.addEventListener("click", () => {
    session = null;
    show(elements.decisionPanel, false);
    show(elements.debugPanel, false);
    show(elements.resultsPanel, false);
    elements.decisionFeedback.textContent = "";
    clearResultsTable();
    updatePayoffStatus();
  });
  elements.offerUnitSelect.addEventListener("change", updateOfferInputLabel);
  elements.modeSelect.addEventListener("change", renderModeBlocks);
  elements.stakeSelect.addEventListener("change", updateOfferInputLabel);
}

async function init() {
  bindEvents();
  renderModeBlocks();
  updateOfferInputLabel();
  show(elements.decisionPanel, false);
  show(elements.debugPanel, false);
  show(elements.resultsPanel, false);
  await Promise.all([loadFittedParams(), loadNnModel()]);
  renderModelStatus();
}

init();

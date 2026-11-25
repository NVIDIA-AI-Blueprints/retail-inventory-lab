// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { confirmAction } from "./confirmation.js";

let pending = false;

// Moves to these columns stop active work without starting an agent, so they are confirmed first.
const CONFIRMATIONS = {
  DRAFT: "Active work will stop and the experiment will wait in Draft. Its recorded metrics, evaluation, and any block will be cleared; associated files will be kept.",
  SUCCESS: "Active work will stop and the experiment will finish. Successful experiments with recorded metrics are ranked on the leaderboard.",
  FAIL: "Active work will stop and the experiment will finish as failed.",
};

// Moves to other columns start the column's agent, which receives the optional message.
const AGENT_MOVES = {
  DEVELOP: { action: "Start developer" },
  EVALUATE: {
    action: "Run evaluation",
    note: (experiment) => (experiment.run_dir_path
      ? `Evaluate ${experiment.run_dir_path}/policy-bundle.`
      : "Evaluate this experiment’s final policy bundle."),
  },
  JUDGE: { action: "Start judge", note: () => "The judge reviews this run’s evaluation and moves the experiment." },
};

/**
 * Confirm a move, or ask for an optional conversation message when the column starts an agent, then submit it.
 *
 * Resolves to Arena's move receipt, or null when the move is cancelled. A rejected confirmed move throws; the
 * message dialog shows a rejection itself and stays open so the move can be retried with the same message id.
 */
export async function requestMove(experiment, column, label, submit) {
  if (!Object.hasOwn(CONFIRMATIONS, column)) return requestMessage(experiment, column, label, submit);
  if (!await confirmAction(`Move to ${label}?`, CONFIRMATIONS[column], `Move to ${label}`)) return null;
  return submit({ column });
}

function requestMessage(experiment, column, label, submit) {
  if (pending) return Promise.resolve(null);
  pending = true;
  const dialog = document.querySelector("#experiment-move");
  const form = dialog.querySelector("form");
  const message = dialog.querySelector("[name=message]");
  const noteSection = dialog.querySelector("[data-move-note]");
  const cancelButton = dialog.querySelector("[data-cancel-move]");
  const submitButton = dialog.querySelector("[type=submit]");
  const feedback = dialog.querySelector("[data-move-feedback]");
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const move = Object.hasOwn(AGENT_MOVES, column) ? AGENT_MOVES[column] : {};
  const notes = [
    move.note?.(experiment),
    experiment.is_running ? "Active work will stop first." : "",
  ].filter(Boolean);
  let submitting = false;
  let receipt = null;

  // Moving a blocked experiment into its own column retries the blocked stage.
  const retry = experiment.is_blocked && experiment.status === column;
  dialog.querySelector("h2").textContent = `${retry ? "Retry" : "Move to"} ${label}`;
  dialog.querySelector("[data-move-experiment]").textContent = experiment.name;
  noteSection.hidden = !notes.length;
  noteSection.textContent = notes.join(" ");
  message.value = "";
  let messageId;
  message.addEventListener("input", () => { messageId = undefined; }, options);
  feedback.textContent = "";
  submitButton.textContent = move.action ?? `Move to ${label}`;

  cancelButton.addEventListener("click", () => dialog.close(), options);
  dialog.addEventListener("cancel", (event) => {
    if (submitting) event.preventDefault();
  }, options);
  dialog.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    if (!submitting) dialog.close();
  }, options);

  async function submitMove(event) {
    event.preventDefault();
    if (submitting) return;
    const content = message.value;
    const payload = { column };
    if (content.trim()) {
      messageId ??= globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      payload.message = content;
      payload.message_id = messageId;
    }
    submitting = true;
    form.setAttribute("aria-busy", "true");
    for (const control of form.elements) control.disabled = true;
    feedback.textContent = "Moving…";
    try {
      // Arena enters the column even when its run cannot start; the caller reports that block.
      receipt = await submit(payload);
      dialog.close();
    } catch (requestError) {
      feedback.textContent = requestError.message;
    } finally {
      submitting = false;
      form.removeAttribute("aria-busy");
      for (const control of form.elements) control.disabled = false;
    }
  }

  // An explicit click also works in embeds that disable native form submission.
  submitButton.addEventListener("click", submitMove, options);
  form.addEventListener("submit", submitMove, options);

  return new Promise((resolve) => {
    dialog.addEventListener("close", () => {
      controller.abort();
      pending = false;
      resolve(receipt);
    }, { once: true });
    dialog.showModal();
    message.focus();
  });
}

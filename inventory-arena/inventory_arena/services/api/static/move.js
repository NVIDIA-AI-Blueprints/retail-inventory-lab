// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { confirmAction } from "./confirmation.js";

let pending = false;

/** Describe a move into a column that starts no agent, from the rules of its stage. */
function confirmation(stage) {
  return [
    `Active work will stop and the experiment will ${stage.terminal ? "finish" : `wait in ${stage.label}`}.`,
    stage.clears_results && "Its recorded metrics, evaluation, and any block will be cleared; associated files will be kept.",
    stage.resets_counters && "Its automatic return and rerun counts start over.",
  ].filter(Boolean).join(" ");
}

/**
 * Confirm a move into a stage, or ask for an optional conversation message when the stage starts an agent, then
 * submit it.
 *
 * ``stage`` is the stage's entry from the status list. Resolves to Arena's move receipt, or null when the move is
 * cancelled. A rejected confirmed move throws; the message dialog shows a rejection itself and stays open so the
 * move can be retried with the same message id.
 */
export async function requestMove(experiment, stage, submit) {
  if (stage.subagent && !stage.terminal) return requestMessage(experiment, stage, submit);
  if (!await confirmAction(`Move to ${stage.label}?`, confirmation(stage), `Move to ${stage.label}`)) return null;
  return submit({ column: stage.status });
}

function requestMessage(experiment, stage, submit) {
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
  const notes = [stage.description, experiment.is_running ? "Active work will stop first." : ""].filter(Boolean);
  let submitting = false;
  let receipt = null;

  // Moving a blocked experiment into its own column retries the blocked stage.
  const retry = experiment.is_blocked && experiment.status === stage.status;
  dialog.querySelector("h2").textContent = `${retry ? "Retry" : "Move to"} ${stage.label}`;
  dialog.querySelector("[data-move-experiment]").textContent = experiment.name;
  noteSection.hidden = !notes.length;
  noteSection.textContent = notes.join(" ");
  message.value = "";
  let messageId;
  message.addEventListener("input", () => { messageId = undefined; }, options);
  feedback.textContent = "";
  submitButton.textContent = `Start ${stage.subagent}`;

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
    const payload = { column: stage.status };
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

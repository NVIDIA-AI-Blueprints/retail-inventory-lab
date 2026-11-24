// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

let pending = false;

const EVALUATION_REVIEW_NOTE = "A valid evaluation is followed by a judge review.";

/** Add an optional conversation message before dispatching a worker. */
export function requestDispatch(experiment, subagent, submit) {
  if (pending) return Promise.resolve(false);
  pending = true;
  const dialog = document.querySelector("#experiment-dispatch");
  const form = dialog.querySelector("form");
  const message = dialog.querySelector("[name=message]");
  const policySection = dialog.querySelector("[data-evaluation-policy]");
  const cancelButton = dialog.querySelector("[data-cancel-dispatch]");
  const submitButton = dialog.querySelector("[type=submit]");
  const feedback = dialog.querySelector("[data-dispatch-feedback]");
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const development = subagent === "developer";
  let submitting = false;

  dialog.querySelector("h2").textContent = development ? "Dispatch to developer" : "Run official evaluation";
  dialog.querySelector("[data-dispatch-experiment]").textContent = experiment.name;
  policySection.hidden = development;
  const target = experiment.run_dir_path
    ? `Evaluate ${experiment.run_dir_path}/policy-bundle.`
    : "Evaluate this experiment’s final policy bundle.";
  // A valid evaluation moves the experiment to Judge, where Arena starts a judge review.
  policySection.textContent = development ? "" : `${target} ${EVALUATION_REVIEW_NOTE}`;
  message.value = "";
  let messageId;
  message.addEventListener("input", () => { messageId = undefined; }, options);
  feedback.textContent = "";
  submitButton.textContent = development ? "Dispatch developer" : "Run evaluation";
  dialog.returnValue = "cancel";

  cancelButton.addEventListener("click", () => dialog.close("cancel"), options);
  dialog.addEventListener("cancel", (event) => {
    if (submitting) event.preventDefault();
  }, options);
  dialog.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    if (!submitting) dialog.close("cancel");
  }, options);

  async function scheduleDispatch(event) {
    event.preventDefault();
    if (submitting) return;
    const content = message.value;
    const payload = { subagent };
    if (content.trim()) {
      messageId ??= globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      payload.message = content;
      payload.message_id = messageId;
    }
    submitting = true;
    form.setAttribute("aria-busy", "true");
    for (const control of form.elements) control.disabled = true;
    feedback.textContent = "Scheduling…";
    try {
      await submit(payload);
      dialog.close("dispatched");
    } catch (requestError) {
      feedback.textContent = requestError.message;
    } finally {
      submitting = false;
      form.removeAttribute("aria-busy");
      for (const control of form.elements) control.disabled = false;
    }
  }

  // An explicit click also works in embeds that disable native form submission.
  submitButton.addEventListener("click", scheduleDispatch, options);
  form.addEventListener("submit", scheduleDispatch, options);

  return new Promise((resolve) => {
    dialog.addEventListener("close", () => {
      controller.abort();
      pending = false;
      resolve(dialog.returnValue === "dispatched");
    }, { once: true });
    dialog.showModal();
    message.focus();
  });
}

// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

let pending = false;

/** Collect dispatch inputs and keep them available if scheduling fails. */
export function requestDispatch(experiment, subagent, submit) {
  if (pending) return Promise.resolve(false);
  pending = true;
  const dialog = document.querySelector("#experiment-dispatch");
  const form = dialog.querySelector("form");
  const prompt = dialog.querySelector("[name=prompt]");
  const policySection = dialog.querySelector("[data-evaluation-policy]");
  const promptSection = dialog.querySelector("[data-developer-prompt]");
  const cancelButton = dialog.querySelector("[data-cancel-dispatch]");
  const submitButton = dialog.querySelector("[type=submit]");
  const feedback = dialog.querySelector("[data-dispatch-feedback]");
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const development = subagent === "developer";
  let submitting = false;

  dialog.querySelector("h2").textContent = development ? "Dispatch to developer" : "Run official evaluation";
  dialog.querySelector("[data-dispatch-experiment]").textContent = experiment.name;
  promptSection.hidden = !development;
  policySection.hidden = development;
  policySection.textContent = development ? "" : experiment.run_dir_path
    ? `Evaluate ${experiment.run_dir_path}/policy-bundle`
    : "Evaluate this experiment’s final policy bundle.";
  prompt.required = development;
  prompt.value = "";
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
    let payload;
    try {
      if (development && !prompt.value.trim()) throw new Error("Enter instructions for the developer.");
      payload = development ? { subagent, prompt: prompt.value.trim() } : { subagent };
    } catch (validationError) {
      feedback.textContent = validationError.message;
      return;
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
    (development ? prompt : submitButton).focus();
  });
}

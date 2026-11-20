// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

let pending = false;

/** Read named evaluation paths without silently discarding incomplete inputs. */
export function readEvaluationInputs(rows) {
  const inputs = Object.create(null);
  for (const row of rows) {
    const name = row.name.trim();
    const path = row.path.trim();
    if (!name && !path) continue;
    if (!name || !path) throw new Error("Each evaluation input needs a name and a project-relative path.");
    if (Object.hasOwn(inputs, name)) throw new Error(`The input name “${name}” is repeated.`);
    inputs[name] = path;
  }
  return inputs;
}

/** Collect dispatch inputs and keep them available if scheduling fails. */
export function requestDispatch(experiment, subagent, submit) {
  if (pending) return Promise.resolve(false);
  pending = true;
  const dialog = document.querySelector("#experiment-dispatch");
  const form = dialog.querySelector("form");
  const prompt = dialog.querySelector("[name=prompt]");
  const inputsSection = dialog.querySelector("[data-evaluation-inputs]");
  const promptSection = dialog.querySelector("[data-developer-prompt]");
  const rows = dialog.querySelector("[data-input-rows]");
  const addButton = dialog.querySelector("[data-add-input]");
  const cancelButton = dialog.querySelector("[data-cancel-dispatch]");
  const submitButton = dialog.querySelector("[type=submit]");
  const feedback = dialog.querySelector("[data-dispatch-feedback]");
  const controller = new AbortController();
  const options = { signal: controller.signal };
  const development = subagent === "developer";
  let submitting = false;

  function addInput(name = "", path = "") {
    const row = document.createElement("div");
    row.className = "evaluation-input-row";
    const nameField = document.createElement("input");
    nameField.type = "text";
    nameField.value = name;
    nameField.dataset.inputName = "";
    nameField.placeholder = "Input name";
    nameField.setAttribute("aria-label", "Input name");
    const pathField = document.createElement("input");
    pathField.type = "text";
    pathField.value = path;
    pathField.dataset.inputPath = "";
    pathField.placeholder = "Project-relative file or directory";
    pathField.setAttribute("aria-label", "Project-relative input path");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Remove input");
    remove.addEventListener("click", () => {
      if (!submitting) row.remove();
    }, options);
    row.append(nameField, pathField, remove);
    rows.append(row);
    return nameField;
  }

  dialog.querySelector("h2").textContent = development ? "Dispatch to developer" : "Run official evaluation";
  dialog.querySelector("[data-dispatch-experiment]").textContent = experiment.name;
  promptSection.hidden = !development;
  inputsSection.hidden = development;
  prompt.required = development;
  prompt.value = "";
  feedback.textContent = "";
  rows.replaceChildren();
  const previousInputs = Object.entries(experiment.evaluation?.inputs ?? {});
  if (!development) {
    for (const [name, path] of previousInputs) addInput(name, path);
    if (!previousInputs.length) addInput();
  }
  submitButton.textContent = development ? "Dispatch developer" : "Run evaluation";
  dialog.returnValue = "cancel";

  addButton.addEventListener("click", () => addInput().focus(), options);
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
      payload = development ? { subagent, prompt: prompt.value.trim() } : {
        subagent,
        inputs: readEvaluationInputs([...rows.children].map((row) => ({
          name: row.querySelector("[data-input-name]").value,
          path: row.querySelector("[data-input-path]").value,
        }))),
      };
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
    (development ? prompt : rows.querySelector("input")).focus();
  });
}

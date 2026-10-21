// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const dialog = document.querySelector("#action-confirmation");
let pending = false;

// Explicit buttons also work in embeds that disallow form submissions.
dialog.querySelector("[data-confirm-action]").addEventListener("click", () => dialog.close("confirm"));
dialog.querySelector("[data-cancel-action]").addEventListener("click", () => dialog.close("cancel"));
dialog.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  // Keep the experiment drawer from handling Escape instead of this modal.
  event.preventDefault();
  event.stopPropagation();
  dialog.close("cancel");
});

/** Confirm an action inside the page, including sandboxed browser embeds. */
export function confirmAction(title, message, actionLabel) {
  // Keep the guard until the queued close event resolves the current decision.
  if (pending) return Promise.resolve(false);
  pending = true;

  dialog.querySelector("h2").textContent = title;
  dialog.querySelector("p").textContent = message;
  dialog.querySelector("[data-confirm-action]").textContent = actionLabel;
  dialog.returnValue = "cancel";

  return new Promise((resolve) => {
    dialog.addEventListener("close", () => {
      pending = false;
      resolve(dialog.returnValue === "confirm");
    }, { once: true });
    dialog.showModal();
  });
}

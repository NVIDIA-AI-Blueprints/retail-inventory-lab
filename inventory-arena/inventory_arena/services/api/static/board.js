// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Judge and Success follow automatic progression; a blocked review is retried from the experiment details.
const MOVE_STATUSES = new Set(["DRAFT", "DEVELOP", "EVALUATE", "FAIL"]);

/** Return whether a column accepts dropped experiments. */
export function isDropStatus(status) {
  return MOVE_STATUSES.has(status);
}

/** Return whether a column offers a lifecycle action for this experiment. */
export function canMoveExperiment(experiment, status) {
  return Boolean(experiment)
    && isDropStatus(status)
    && experiment.status !== status
    && !(experiment.status === "DRAFT" && status === "EVALUATE");
}

/** Connect pointer dragging and keyboard movement to the same lifecycle action. */
export function attachExperimentBoard({ board, getExperiment, onMove, onFeedback, isBusy, onInteractionEnd }) {
  let experimentId = null;
  let keyboard = false;
  let targetStatus = null;
  let suppressClick = false;

  const columns = () => [...board.querySelectorAll("[data-drop-status]")];
  const eligible = (column) => !isBusy()
    && canMoveExperiment(getExperiment(experimentId), column?.dataset.dropStatus);

  function highlight(status) {
    targetStatus = status;
    for (const column of columns()) {
      column.classList.toggle("kanban-column--available", Boolean(experimentId) && eligible(column));
      column.classList.toggle("kanban-column--drop", column.dataset.dropStatus === status);
    }
  }

  function reset({ restoreFocus = true } = {}) {
    const id = experimentId;
    experimentId = null;
    keyboard = false;
    highlight(null);
    onInteractionEnd(restoreFocus ? id : null);
  }

  function finish(status) {
    const id = experimentId;
    const allowed = !isBusy() && canMoveExperiment(getExperiment(id), status);
    reset();
    if (allowed) onMove(id, status);
  }

  board.addEventListener("dragstart", (event) => {
    const card = event.target.closest("[data-experiment-id]");
    if (!card || isBusy()) {
      event.preventDefault();
      return;
    }
    experimentId = card.dataset.experimentId;
    keyboard = false;
    suppressClick = true;
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", experimentId);
    highlight(null);
    onFeedback("Drop in Draft to restart, Develop to dispatch, Evaluation to evaluate, or Fail to cancel.");
  });

  board.addEventListener("dragover", (event) => {
    const column = event.target.closest("[data-drop-status]");
    if (!experimentId || keyboard || !eligible(column)) {
      if (event.dataTransfer) event.dataTransfer.dropEffect = "none";
      highlight(null);
      return;
    }
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    highlight(column.dataset.dropStatus);
  });

  board.addEventListener("dragleave", (event) => {
    if (!board.contains(event.relatedTarget)) highlight(null);
  });

  board.addEventListener("drop", (event) => {
    if (!experimentId || keyboard) return;
    event.preventDefault();
    const column = event.target.closest("[data-drop-status]");
    finish(column?.dataset.dropStatus);
  });

  board.addEventListener("dragend", () => {
    if (experimentId && !keyboard) reset();
    // A drag may emit a click before the browser starts its next task.
    setTimeout(() => { suppressClick = false; }, 0);
  });

  board.addEventListener("click", (event) => {
    if (!suppressClick && !keyboard) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    suppressClick = false;
    if (keyboard) {
      reset();
      onFeedback("Move cancelled.");
    }
  }, true);

  board.addEventListener("focusout", (event) => {
    if (!keyboard || board.contains(event.relatedTarget)) return;
    reset({ restoreFocus: false });
    onFeedback("Move cancelled.");
  });

  board.addEventListener("keydown", (event) => {
    const card = event.target.closest("[data-experiment-id]");
    if (!card || isBusy()) return;
    if (!keyboard) {
      if (event.key !== " ") return;
      event.preventDefault();
      event.stopImmediatePropagation();
      experimentId = card.dataset.experimentId;
      keyboard = true;
      highlight(null);
      onFeedback("Experiment picked up. Use Left or Right to choose a column, Enter to move, or Escape to cancel.");
      return;
    }
    if (event.key === "Tab") {
      reset();
      onFeedback("Move cancelled.");
      return;
    }
    if (!["ArrowLeft", "ArrowRight", "Enter", " ", "Escape"].includes(event.key)) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (event.key === "Escape") {
      reset();
      onFeedback("Move cancelled.");
    } else if (event.key === "Enter" || event.key === " ") {
      finish(targetStatus);
    } else {
      const targets = columns().filter(eligible);
      if (!targets.length) return;
      const current = targets.findIndex((column) => column.dataset.dropStatus === targetStatus);
      const step = event.key === "ArrowRight" ? 1 : -1;
      const index = current < 0 ? (step > 0 ? 0 : targets.length - 1)
        : (current + step + targets.length) % targets.length;
      const column = targets[index];
      highlight(column.dataset.dropStatus);
      column.scrollIntoView({ block: "nearest", inline: "nearest" });
      onFeedback(`${column.dataset.dropLabel}. Press Enter to move, or Escape to cancel.`);
    }
  }, true);

  return { isInteracting: () => Boolean(experimentId) };
}

// SPDX-FileCopyrightText: Copyright (c) 2026-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A dragged card near the board's left or right edge scrolls the columns, faster closer to the edge.
const EDGE_SCROLL_ZONE = 80;
const EDGE_SCROLL_MAX_SPEED = 24;
const DRAG_HINT = "Drop in a highlighted column to move the experiment.";

/** Return why a stage cannot take the experiment yet, such as a missing evaluation, or null when it can. */
export function moveBlocker(experiment, stage) {
  return stage?.requires_evaluation && !experiment?.evaluation
    ? `${stage.label} needs the evaluation of this experiment run first.`
    : null;
}

/**
 * Return whether dropping the experiment on a column moves it: any other column whose stage accepts it, or its own
 * to retry a block.
 */
export function canMoveExperiment(experiment, status, stage) {
  return Boolean(experiment && status) && (experiment.status !== status || Boolean(experiment.is_blocked))
    && !moveBlocker(experiment, stage);
}

/** Connect pointer dragging and keyboard movement to the same move action. */
export function attachExperimentBoard({
  board, getExperiment, getStage, onMove, onFeedback, isBusy, onInteractionEnd,
}) {
  let experimentId = null;
  let keyboard = false;
  let targetStatus = null;
  let suppressClick = false;

  const page = board.ownerDocument;
  const view = page.defaultView;
  let pointerX = null;
  let scrollFrame = null;

  const columns = () => [...board.querySelectorAll("[data-drop-status]")];
  const eligible = (column) => !isBusy()
    && canMoveExperiment(getExperiment(experimentId), column?.dataset.dropStatus, getStage(column?.dataset.dropStatus));

  // Report the drag hint, or why a column cannot take the card, once per change.
  let notice = null;
  function say(message) {
    if (message !== notice) onFeedback(notice = message);
  }

  function highlight(status) {
    targetStatus = status;
    for (const column of columns()) {
      column.classList.toggle("kanban-column--available", Boolean(experimentId) && eligible(column));
      column.classList.toggle("kanban-column--drop", column.dataset.dropStatus === status);
    }
  }

  // Pixels per frame to scroll the board for the dragged pointer: negative to the left, zero away from the edges.
  function edgeScrollSpeed() {
    if (pointerX === null) return 0;
    const bounds = board.getBoundingClientRect();
    const left = Math.max(bounds.left, 0);
    const right = Math.min(bounds.right, view.innerWidth);
    const depth = (distance) => Math.min(1, distance / EDGE_SCROLL_ZONE) * EDGE_SCROLL_MAX_SPEED;
    if (pointerX < left + EDGE_SCROLL_ZONE) return -depth(left + EDGE_SCROLL_ZONE - pointerX);
    if (pointerX > right - EDGE_SCROLL_ZONE) return depth(pointerX - (right - EDGE_SCROLL_ZONE));
    return 0;
  }

  function scrollTowardPointer() {
    const speed = edgeScrollSpeed();
    if (!speed) {
      scrollFrame = null;
      return;
    }
    board.scrollLeft += speed;
    scrollFrame = view.requestAnimationFrame(scrollTowardPointer);
  }

  function stopEdgeScroll() {
    pointerX = null;
    if (scrollFrame !== null) view.cancelAnimationFrame(scrollFrame);
    scrollFrame = null;
    // Restore column snapping, which would otherwise fight the scrolling during a drag.
    board.style.scrollSnapType = "";
  }

  function reset({ restoreFocus = true } = {}) {
    const id = experimentId;
    experimentId = null;
    keyboard = false;
    stopEdgeScroll();
    highlight(null);
    onInteractionEnd(restoreFocus ? id : null);
  }

  function finish(status) {
    const id = experimentId;
    const allowed = !isBusy() && canMoveExperiment(getExperiment(id), status, getStage(status));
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
    board.style.scrollSnapType = "none";
    highlight(null);
    notice = null;
    say(DRAG_HINT);
  });

  board.addEventListener("dragover", (event) => {
    const column = event.target.closest("[data-drop-status]");
    if (!experimentId || keyboard || !eligible(column)) {
      if (event.dataTransfer) event.dataTransfer.dropEffect = "none";
      highlight(null);
      if (experimentId && !keyboard) {
        say(moveBlocker(getExperiment(experimentId), getStage(column?.dataset.dropStatus)) ?? DRAG_HINT);
      }
      return;
    }
    say(DRAG_HINT);
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    highlight(column.dataset.dropStatus);
  });

  // Follow the dragged pointer anywhere on the page, so it can scroll the board from beyond its edges.
  page.addEventListener("dragover", (event) => {
    if (!experimentId || keyboard) return;
    pointerX = event.clientX;
    if (scrollFrame === null && edgeScrollSpeed()) scrollFrame = view.requestAnimationFrame(scrollTowardPointer);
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

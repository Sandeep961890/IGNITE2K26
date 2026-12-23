(() => {
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";

  async function requestJson(url, options = {}) {
    const response = await fetch(url, {
      ...options,
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.method === "POST" ? { "X-CSRFToken": csrfToken } : {}),
        ...options.headers,
      },
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || payload.error || "The pipeline request failed.");
    }
    return payload;
  }

  function renderStages(list, stages) {
    if (!list) return;
    list.replaceChildren();
    const entries = Object.entries(stages || {});
    if (!entries.length) {
      const item = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = "Pipeline stages";
      const status = document.createElement("strong");
      status.textContent = "Not started";
      item.append(label, status);
      list.append(item);
      return;
    }
    entries.forEach(([name, details]) => {
      const item = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = name.replaceAll("_", " ");
      const status = document.createElement("strong");
      status.textContent = [details.status, details.error].filter(Boolean).join(" · ");
      item.append(label, status);
      list.append(item);
    });
  }

  const detailPanel = document.querySelector("[data-intelligence-panel]");
  if (detailPanel) {
    const statusText = detailPanel.querySelector("[data-intelligence-status]");
    const stagesList = detailPanel.querySelector("[data-intelligence-stages]");
    const processButton = detailPanel.querySelector("[data-intelligence-process]");
    const refreshButton = detailPanel.querySelector("[data-intelligence-refresh]");
    let polling = false;

    async function refreshStatus() {
      const status = await requestJson(detailPanel.dataset.statusUrl);
      if (statusText) statusText.textContent = `Current state: ${status.processing_status}`;
      renderStages(stagesList, status.processing_stages);
      return status;
    }

    refreshButton?.addEventListener("click", async () => {
      refreshButton.disabled = true;
      try {
        await refreshStatus();
      } catch (error) {
        if (statusText) statusText.textContent = error.message;
      } finally {
        refreshButton.disabled = false;
      }
    });

    processButton?.addEventListener("click", async () => {
      processButton.disabled = true;
      const originalText = processButton.textContent;
      const reprocess = processButton.dataset.reprocess === "true";
      if (statusText) statusText.textContent = "Processing email through the unified pipeline…";

      let finished = false;
      polling = true;
      const pollStatus = async () => {
        while (polling && !finished) {
          await new Promise((resolve) => window.setTimeout(resolve, 900));
          if (!polling || finished) break;
          try {
            await refreshStatus();
          } catch {
            // The final request reports any actionable error.
          }
        }
      };
      const pollTask = pollStatus();
      try {
        const result = await requestJson(processButton.dataset.endpoint, {
          method: "POST",
          body: JSON.stringify({ reprocess }),
        });
        if (statusText) {
          statusText.textContent = `Processing finished: ${result.processing_status}.`;
        }
        if (result.analysis) {
          renderStages(stagesList, result.analysis.processing_stages);
        }
        processButton.dataset.reprocess = "true";
        processButton.textContent = "Reprocess email";
        window.setTimeout(() => window.location.reload(), 900);
      } catch (error) {
        if (statusText) statusText.textContent = error.message;
        processButton.textContent = originalText;
      } finally {
        finished = true;
        polling = false;
        await pollTask;
        processButton.disabled = false;
      }
    });
  }

  const batchStatus = document.querySelector("[data-intelligence-batch-status]");
  const selectedButton = document.querySelector("[data-intelligence-batch]");
  const pendingButton = document.querySelector("[data-intelligence-pending]");
  const emailSelections = document.querySelectorAll("[data-intelligence-email-select]");

  async function runBatch(button, endpoint, payload) {
    if (!batchStatus || !button) return;
    button.disabled = true;
    batchStatus.hidden = false;
    batchStatus.textContent = "Processing email batch…";
    try {
      const result = await requestJson(endpoint, {
        method: "POST",
        body: JSON.stringify(payload),
      });
      batchStatus.textContent =
        `${result.completed} completed, ${result.partially_completed} partial, ` +
        `${result.failed} failed, ${result.skipped} skipped ` +
        `(${result.duration_seconds} seconds).`;
      if (result.total_emails) {
        window.setTimeout(() => window.location.reload(), 1100);
      }
    } catch (error) {
      batchStatus.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  }

  selectedButton?.addEventListener("click", () => {
    const emailIds = [...emailSelections]
      .filter((input) => input.checked)
      .map((input) => Number(input.value));
    if (!emailIds.length) {
      if (batchStatus) {
        batchStatus.hidden = false;
        batchStatus.textContent = "Select at least one email to process.";
      }
      return;
    }
    runBatch(selectedButton, "/api/intelligence/process-batch", {
      email_ids: emailIds,
    });
  });

  pendingButton?.addEventListener("click", () => {
    runBatch(pendingButton, "/api/intelligence/process-pending", {});
  });
})();

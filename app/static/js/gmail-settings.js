(() => {
  const status = document.querySelector("[data-gmail-status]");
  if (!status) return;

  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";
  const connectButton = document.querySelector("[data-gmail-connect]");
  const syncButton = document.querySelector("[data-gmail-sync]");
  const disconnectButton = document.querySelector("[data-gmail-disconnect]");
  const processNew = document.querySelector("[data-gmail-process-new]");
  const errors = document.querySelector("[data-gmail-errors]");
  const historySection = document.querySelector("[data-gmail-history]");
  const historyList = document.querySelector("[data-gmail-history-list]");
  const labels = {
    database_not_initialized: "Run the database initialization command before connecting Gmail.",
    configuration: "Gmail OAuth or secure token-storage configuration is incomplete.",
    credential_storage: "A valid Fernet encryption key is required before connecting Gmail.",
    authorization_denied: "Gmail access was not granted.",
    authorization_failed: "Google authorization could not be completed. Try again.",
    profile_unavailable: "Google authorized access, but the Gmail profile could not be verified.",
    storage_failed: "The Gmail connection could not be saved.",
  };

  const setText = (selector, value) => {
    const element = document.querySelector(selector);
    if (element) element.textContent = value;
  };

  const showErrors = (messages) => {
    if (!errors) return;
    errors.hidden = !messages.length;
    errors.textContent = messages.join(" ");
  };

  const formatDate = (value) => {
    if (!value) return "Never";
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "Unavailable" : date.toLocaleString();
  };

  async function loadHistory() {
    const response = await fetch("/api/gmail/history?per_page=5", {
      headers: { Accept: "application/json" },
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "Synchronization history could not be loaded.");
    historyList.replaceChildren();
    result.sync_runs.forEach((run) => {
      const item = document.createElement("li");
      const errorsSummary = run.error_summary ? ` — ${run.error_summary}` : "";
      item.textContent =
        `${formatDate(run.started_at)} · ${run.synchronization_status} · ` +
        `${run.newly_imported} imported, ${run.already_existing} existing, ` +
        `${run.failed} failed, ${run.skipped} skipped${errorsSummary}`;
      historyList.append(item);
    });
    historySection.hidden = result.sync_runs.length === 0;
  }

  async function loadStatus() {
    const params = new URLSearchParams(window.location.search);
    if (params.has("gmail_connected")) {
      status.textContent = "Gmail connected. Your inbox has not been synchronized yet.";
    } else if (params.has("gmail_error")) {
      const key = params.get("gmail_error");
      status.textContent = labels[key] || "Gmail could not be connected.";
    }
    if (params.has("gmail_initial_sync")) {
      const syncStatus = params.get("gmail_initial_sync");
      if (syncStatus === "success") {
        status.textContent = "Gmail connected. Initial synchronization completed.";
      } else if (syncStatus === "partial") {
        status.textContent = "Gmail connected. Initial synchronization completed partially.";
      } else if (syncStatus === "failed") {
        status.textContent = "Gmail connected. Initial synchronization failed.";
      } else if (syncStatus === "running") {
        status.textContent = "Gmail connected. Initial synchronization is already running.";
      } else if (syncStatus === "failed") {
        status.textContent = "Gmail connected. Initial synchronization could not be completed.";
      }
    }

    try {
      const response = await fetch("/api/gmail/status", {
        headers: { Accept: "application/json" },
      });
      const result = await response.json();
      if (response.status === 401) {
        status.textContent = "Sign in to connect and manage your personal Gmail account.";
        return;
      }
      if (!response.ok) {
        throw new Error(result.message || "Gmail connection status could not be loaded.");
      }

      const connected = result.connected === true;
      const label = document.querySelector("[data-gmail-connection-label]");
      if (label) {
        label.textContent = connected ? "Connected" : "Not connected";
        label.classList.toggle("status-processed", connected);
        label.classList.toggle("status-pending-analysis", !connected);
      }
      setText("[data-gmail-address]", result.gmail_address || "Not connected");
      setText("[data-gmail-last-sync]", formatDate(result.last_sync_at));
      setText("[data-gmail-imported-count]", String(result.imported_emails || 0));

      if (connectButton) {
        // Keep the action visible for disconnected users. The server owns
        // the final configuration and OAuth prerequisites validation.
        connectButton.hidden = connected;
        if (!result.configured && !connected) {
          status.textContent =
            "This Flask process reports incomplete Google OAuth configuration. " +
            "After updating .env, restart the server and run " +
            "python -m flask --app run.py gmail-config-status.";
        } else if (!params.has("gmail_error") && !params.has("gmail_connected")) {
          status.textContent = connected
            ? "Gmail is connected. Synchronization is on demand."
            : "Connect your account to import inbox messages.";
        }
      }
      if (syncButton) syncButton.disabled = !connected;
      if (disconnectButton) disconnectButton.disabled = !connected;
      if (result.last_sync) {
        setText("[data-gmail-skipped-count]", String(result.last_sync.already_existing));
        showErrors(result.last_sync.error_summary ? [result.last_sync.error_summary] : []);
      }
      if (connected) {
        try {
          await loadHistory();
        } catch (error) {
          showErrors([error.message || "Synchronization history could not be loaded."]);
        }
      }
    } catch (error) {
      status.textContent = error.message || "Gmail connection status could not be loaded.";
    }
  }

  connectButton?.addEventListener("click", () => {
    connectButton.setAttribute("aria-disabled", "true");
    connectButton.textContent = "Connecting to Google...";
  });

  document.querySelector("[data-gmail-connect-dashboard]")
    ?.addEventListener("click", (event) => {
      const link = event.currentTarget;
      link.setAttribute("aria-disabled", "true");
      link.textContent = "Connecting to Google...";
    });

  syncButton?.addEventListener("click", async () => {
    syncButton.disabled = true;
    status.textContent = "Reading inbox messages from Gmail...";
    showErrors([]);
    try {
      const response = await fetch("/api/gmail/sync", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          "X-CSRFToken": csrfToken,
        },
        body: JSON.stringify({ process_new: processNew?.checked === true }),
      });
      const result = await response.json();
      setText("[data-gmail-imported-count]", String(
        Number(document.querySelector("[data-gmail-imported-count]")?.textContent || 0) +
        (result.newly_imported || 0),
      ));
      setText("[data-gmail-skipped-count]", String(result.already_existing || 0));
      setText("[data-gmail-last-sync]", formatDate(result.last_sync_at));
      status.textContent =
        `Synchronization ${result.synchronization_status || "failed"}: ` +
        `${result.newly_imported || 0} new, ${result.already_existing || 0} already imported, ` +
        `${result.failed || 0} failed, ${result.skipped || 0} skipped.`;
      showErrors(Array.isArray(result.errors) ? result.errors : []);
      await loadHistory();
      if (!response.ok) throw new Error("Gmail reported a failed or partial synchronization.");
    } catch (error) {
      if (!status.textContent.startsWith("Synchronization ")) {
        status.textContent = error.message || "Gmail synchronization failed.";
      }
    } finally {
      syncButton.disabled = false;
    }
  });

  disconnectButton?.addEventListener("click", async () => {
    if (!window.confirm("Disconnect Gmail and remove its locally stored credentials? Imported emails will remain in the database.")) {
      return;
    }
    disconnectButton.disabled = true;
    status.textContent = "Removing the locally stored Gmail credentials...";
    try {
      const response = await fetch("/api/gmail/disconnect", {
        method: "POST",
        headers: { Accept: "application/json", "X-CSRFToken": csrfToken },
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.message || "Gmail could not be disconnected.");
      status.textContent = result.removed_credentials
        ? "Gmail disconnected. Imported emails were preserved."
        : "No Gmail credentials were stored.";
      window.setTimeout(() => window.location.reload(), 400);
    } catch (error) {
      status.textContent = error.message || "Gmail could not be disconnected.";
      disconnectButton.disabled = false;
    }
  });

  loadStatus();
})();

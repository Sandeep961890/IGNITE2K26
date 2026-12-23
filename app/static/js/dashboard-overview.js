(() => {
  const overview = document.querySelector("[data-dashboard-overview]");
  const actionPage = document.querySelector("[data-action-items-page]");
  if (!overview && !actionPage) return;
  if (overview && overview.dataset.authenticated !== "true") return;

  const filters = document.querySelector("[data-dashboard-filter-form]");
  let emailPage = 1;
  let actionPageNumber = 1;
  let emailPages = 1;
  let actionPages = 1;
  let emailController;
  let actionController;
  let urgentController;
  let summaryController;

  function queryString(extra = {}) {
    const params = new URLSearchParams(filters ? new FormData(filters) : {});
    for (const [key, value] of [...params.entries()]) {
      if (!value) params.delete(key);
    }
    if (params.get("date_range") !== "custom") {
      params.delete("date_from");
      params.delete("date_to");
    }
    Object.entries(extra).forEach(([key, value]) => params.set(key, String(value)));
    return params.toString();
  }

  async function fetchJson(url, signal) {
    const response = await fetch(url, {
      headers: { Accept: "application/json" },
      signal,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.message || payload.error || "Dashboard data could not be loaded.");
    }
    return payload;
  }

  function formatDate(value, options = { dateStyle: "medium" }) {
    if (!value) return "—";
    const date = new Date(value);
    return Number.isNaN(date.valueOf())
      ? "Unavailable"
      : new Intl.DateTimeFormat(undefined, options).format(date);
  }

  function setError(selector, error) {
    const element = document.querySelector(selector);
    if (!element) return;
    element.hidden = !error;
    element.textContent = error || "";
  }

  function setStat(name, value) {
    const element = document.querySelector(`[data-dashboard-stat="${name}"]`);
    if (element) element.textContent = String(value ?? 0);
  }

  function renderGmailStatus(connection) {
    if (!connection) return;
    const dashboardConnect = document.querySelector("[data-gmail-connect-dashboard]");
    if (dashboardConnect) {
      dashboardConnect.hidden = connection.connected === true;
    }
    const values = {
      status: connection.authenticated
        ? (connection.connected ? "Connected" : "Not connected")
        : "Sign in required",
      address: connection.gmail_address || "—",
      "last-sync": formatDate(connection.last_sync_at, { dateStyle: "medium", timeStyle: "short" }),
      imported: String(connection.imported_emails ?? 0),
      duplicates: String(connection.duplicates_skipped ?? 0),
    };
    Object.entries(values).forEach(([key, value]) => {
      const element = document.querySelector(`[data-gmail-overview="${key}"]`);
      if (element) element.textContent = value;
    });
  }

  function renderEmails(emails) {
    const tableBody = document.querySelector("[data-email-rows]");
    if (!tableBody) return;
    tableBody.replaceChildren();
    if (!emails.length) {
      const row = document.createElement("tr");
      row.className = "table-empty-row";
      const cell = document.createElement("td");
      cell.colSpan = 8;
      const empty = document.createElement("div");
      empty.className = "table-zero-state";
      const title = document.createElement("strong");
      title.textContent = "No matching emails found";
      const detail = document.createElement("p");
      detail.textContent = "Adjust the dashboard filters to see other records.";
      empty.append(title, detail);
      cell.append(empty);
      row.append(cell);
      tableBody.append(row);
      return;
    }

    emails.forEach((email) => {
      const row = document.createElement("tr");
      const sender = document.createElement("td");
      const senderText = document.createElement("span");
      senderText.className = "sender-cell";
      senderText.textContent = email.sender || "Unknown sender";
      sender.append(senderText);
      row.append(sender);

      const subject = document.createElement("td");
      subject.className = "subject-cell";
      subject.textContent = email.subject || "(No subject)";
      row.append(subject);

      const category = document.createElement("td");
      const categoryText = document.createElement("span");
      categoryText.className = "category-text";
      categoryText.textContent = email.category || "Unclassified";
      category.append(categoryText);
      row.append(category);

      const priorityCell = document.createElement("td");
      const priority = document.createElement("span");
      const priorityLabel = email.priority || "Unassigned";
      priority.className = `priority-badge priority-${priorityLabel.toLowerCase().replaceAll(" ", "-")}`;
      priority.textContent = priorityLabel;
      priorityCell.append(priority);
      row.append(priorityCell);

      const department = document.createElement("td");
      department.textContent = email.department || "Unassigned";
      row.append(department);

      const received = document.createElement("td");
      received.className = "date-cell";
      received.textContent = formatDate(email.received_at);
      row.append(received);

      const statusCell = document.createElement("td");
      const status = document.createElement("span");
      status.className = `status-badge status-${String(email.processing_status || "Pending").toLowerCase().replaceAll(" ", "-")}`;
      status.textContent = email.processing_status || "Pending";
      statusCell.append(status);
      row.append(statusCell);

      const actionCell = document.createElement("td");
      const actionLink = document.createElement("a");
      actionLink.className = "row-action";
      actionLink.href = `/emails/${encodeURIComponent(email.id)}`;
      actionLink.textContent = "View";
      actionCell.append(actionLink);
      row.append(actionCell);
      tableBody.append(row);
    });
  }

  function renderUrgentEmails(emails) {
    const list = document.querySelector("[data-urgent-emails]");
    if (!list) return;
    list.replaceChildren();
    if (!emails.length) {
      const empty = document.createElement("p");
      empty.className = "dashboard-panel-state";
      empty.textContent = "No Critical or High priority emails match these filters.";
      list.append(empty);
      return;
    }
    emails.forEach((email) => {
      const item = document.createElement("a");
      item.className = "dashboard-urgent-item";
      item.href = `/emails/${encodeURIComponent(email.id)}`;
      const main = document.createElement("span");
      main.className = "dashboard-urgent-main";
      const subject = document.createElement("strong");
      subject.textContent = email.subject || "(No subject)";
      const details = document.createElement("small");
      details.textContent = `${email.sender || "Unknown sender"} · ${email.department || "Unassigned"} · ${email.category || "Unclassified"}`;
      main.append(subject, details);
      const badge = document.createElement("span");
      const priority = email.priority || "Unassigned";
      badge.className = `priority-badge priority-${priority.toLowerCase().replaceAll(" ", "-")}`;
      badge.textContent = priority;
      item.append(main, badge);
      list.append(item);
    });
  }

  function deadlineLabel(deadline) {
    if (!deadline || typeof deadline !== "object") return "";
    if (deadline.normalized_date && deadline.resolved) {
      return `Due ${formatDate(`${deadline.normalized_date}T00:00:00`)}`;
    }
    return deadline.expression ? `Deadline: ${deadline.expression}` : "";
  }

  function deadlineIsOverdue(deadline) {
    if (!deadline?.resolved || !deadline.normalized_date) return false;
    const today = new Date();
    const todayValue = [
      today.getFullYear(),
      String(today.getMonth() + 1).padStart(2, "0"),
      String(today.getDate()).padStart(2, "0"),
    ].join("-");
    return deadline.normalized_date < todayValue;
  }

  function renderActionItems(items, list) {
    if (!list) return;
    list.replaceChildren();
    if (!items.length) {
      const empty = document.createElement("p");
      empty.className = "dashboard-panel-state";
      empty.textContent = "No saved action items match these filters.";
      list.append(empty);
      return;
    }
    items.forEach((action) => {
      const item = document.createElement("article");
      item.className = "dashboard-action-item";
      const heading = document.createElement("div");
      heading.className = "dashboard-action-heading";
      const text = document.createElement("strong");
      text.textContent = action.action_text || "Action text unavailable";
      heading.append(text);
      const body = document.createElement("div");
      body.className = "dashboard-action-meta";
      const emailLink = document.createElement("a");
      emailLink.href = `/emails/${encodeURIComponent(action.email_id)}`;
      emailLink.textContent = action.subject || "(No subject)";
      body.append(emailLink);
      const details = [];
      if (action.responsible_person) details.push(`Owner: ${action.responsible_person}`);
      const due = deadlineLabel(action.deadline);
      if (due) details.push(due);
      details.push(`${action.department || "Unassigned"} · ${action.workflow_status || "Not tracked"}`);
      const meta = document.createElement("small");
      meta.textContent = details.join(" · ");
      const type = document.createElement("span");
      type.className = "action-type-chip";
      type.textContent = action.action_type || "Action";
      item.append(heading, type, body, meta);
      if (deadlineIsOverdue(action.deadline)) {
        const overdue = document.createElement("span");
        overdue.className = "action-overdue";
        overdue.textContent = "Overdue";
        item.append(overdue);
      }
      list.append(item);
    });
  }

  async function loadSummary(query) {
    summaryController?.abort();
    summaryController = new AbortController();
    try {
      const data = await fetchJson(`/api/dashboard/stats?${query}`, summaryController.signal);
      [
        "total",
        "processed",
        "completed",
        "partially_completed",
        "failed",
        "pending",
        "high_priority",
        "customer_complaints",
        "emails_requiring_action",
      ].forEach((name) => setStat(name, data[name]));
      renderGmailStatus(data.gmail_connection);
      setError("[data-dashboard-error]", "");
    } catch (error) {
      if (error.name !== "AbortError") setError("[data-dashboard-error]", error.message);
    }
  }

  async function loadEmails(query) {
    emailController?.abort();
    emailController = new AbortController();
    const params = new URLSearchParams(query);
    const [sort, order] = (document.querySelector("[data-email-sort]")?.value || "received_at:desc").split(":");
    params.set("page", String(emailPage));
    params.set("per_page", "8");
    params.set("sort", sort);
    params.set("order", order);
    try {
      const data = await fetchJson(`/api/emails?${params}`, emailController.signal);
      renderEmails(data.emails);
      emailPages = Math.max(1, data.pages);
      const resultCount = document.querySelector("[data-email-result-count]");
      if (resultCount) resultCount.textContent = `${data.total} matching email${data.total === 1 ? "" : "s"}`;
      const pageLabel = document.querySelector("[data-email-page-label]");
      if (pageLabel) pageLabel.textContent = `Page ${data.page} of ${Math.max(1, data.pages)}`;
      const previous = document.querySelector("[data-email-page-prev]");
      const next = document.querySelector("[data-email-page-next]");
      if (previous) previous.disabled = data.page <= 1;
      if (next) next.disabled = data.page >= data.pages;
      setError("[data-email-error]", "");
    } catch (error) {
      if (error.name !== "AbortError") {
        setError("[data-email-error]", error.message);
        renderEmails([]);
      }
    }
  }

  async function loadUrgent(query) {
    urgentController?.abort();
    urgentController = new AbortController();
    try {
      const data = await fetchJson(
        `/api/dashboard/urgent-emails?${query}`,
        urgentController.signal,
      );
      renderUrgentEmails(data.emails);
      setError("[data-urgent-error]", "");
    } catch (error) {
      if (error.name !== "AbortError") setError("[data-urgent-error]", error.message);
    }
  }

  async function loadActions(query, page = 1) {
    actionController?.abort();
    actionController = new AbortController();
    const params = new URLSearchParams(query);
    params.set("page", String(page));
    params.set("per_page", actionPage ? "25" : "6");
    try {
      const data = await fetchJson(
        `/api/dashboard/action-items?${params}`,
        actionController.signal,
      );
      actionPages = Math.max(1, data.pages);
      if (actionPage) {
        renderActionItems(data.action_items, actionPage.querySelector("[data-action-page-list]"));
        const count = actionPage.querySelector("[data-action-page-count]");
        if (count) count.textContent = `${data.total} action${data.total === 1 ? "" : "s"}`;
        const label = actionPage.querySelector("[data-action-page-label]");
        if (label) label.textContent = `Page ${data.page} of ${Math.max(1, data.pages)}`;
        const previous = actionPage.querySelector("[data-action-page-prev]");
        const next = actionPage.querySelector("[data-action-page-next]");
        if (previous) previous.disabled = data.page <= 1;
        if (next) next.disabled = data.page >= data.pages;
        setError("[data-action-page-error]", "");
      } else {
        renderActionItems(data.action_items, document.querySelector("[data-dashboard-action-items]"));
        setError("[data-action-error]", "");
      }
    } catch (error) {
      if (error.name !== "AbortError") {
        setError(actionPage ? "[data-action-page-error]" : "[data-action-error]", error.message);
      }
    }
  }

  function refreshAll(query = queryString()) {
    emailPage = 1;
    actionPageNumber = 1;
    if (overview) {
      loadSummary(query);
      loadEmails(query);
      loadUrgent(query);
    }
    loadActions(query, actionPageNumber);
  }

  window.addEventListener("dashboard:filters-change", (event) => {
    refreshAll(event.detail?.query || queryString());
  });
  document.querySelector("[data-email-sort]")?.addEventListener("change", () => {
    emailPage = 1;
    loadEmails(queryString());
  });
  document.querySelector("[data-email-page-prev]")?.addEventListener("click", () => {
    if (emailPage > 1) {
      emailPage -= 1;
      loadEmails(queryString());
    }
  });
  document.querySelector("[data-email-page-next]")?.addEventListener("click", () => {
    if (emailPage < emailPages) {
      emailPage += 1;
      loadEmails(queryString());
    }
  });
  actionPage?.querySelector("[data-action-page-prev]")?.addEventListener("click", () => {
    if (actionPageNumber > 1) {
      actionPageNumber -= 1;
      loadActions(queryString(), actionPageNumber);
    }
  });
  actionPage?.querySelector("[data-action-page-next]")?.addEventListener("click", () => {
    if (actionPageNumber < actionPages) {
      actionPageNumber += 1;
      loadActions(queryString(), actionPageNumber);
    }
  });

  refreshAll();
})();

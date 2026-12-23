(() => {
  const root = document.documentElement;
  const themeButtons = document.querySelectorAll("[data-theme-toggle]");

  function applyTheme(theme, persist = true) {
    const selectedTheme = theme === "dark" ? "dark" : "light";
    const isDark = selectedTheme === "dark";
    root.dataset.theme = selectedTheme;
    root.style.colorScheme = selectedTheme;
    themeButtons.forEach((button) => {
      button.setAttribute("aria-label", `Switch to ${isDark ? "light" : "dark"} theme`);
      button.setAttribute("aria-pressed", String(isDark));
      const lightIcon = button.querySelector('[data-theme-icon="light"]');
      const darkIcon = button.querySelector('[data-theme-icon="dark"]');
      if (lightIcon) lightIcon.hidden = isDark;
      if (darkIcon) darkIcon.hidden = !isDark;
    });
    const themeColor = document.querySelector('meta[name="theme-color"]');
    if (themeColor) themeColor.content = isDark ? "#111827" : "#101828";
    if (persist) {
      try {
        localStorage.setItem("iei-theme", selectedTheme);
      } catch (_error) {
        // Theme switching still works for this page when storage is unavailable.
      }
    }
    window.dispatchEvent(new CustomEvent("app:themechange", {
      detail: { theme: selectedTheme },
    }));
  }

  themeButtons.forEach((button) => {
    button.addEventListener("click", () => {
      applyTheme(root.dataset.theme === "dark" ? "light" : "dark");
    });
  });
  applyTheme(root.dataset.theme, false);

  document.querySelectorAll("[data-password-toggle]").forEach((button) => {
    const password = document.getElementById(button.dataset.passwordToggle);
    if (!password) return;
    button.addEventListener("click", () => {
      const reveal = password.type === "password";
      password.type = reveal ? "text" : "password";
      button.textContent = reveal ? "Hide" : "Show";
      button.setAttribute("aria-label", `${reveal ? "Hide" : "Show"} password`);
    });
  });

  document.querySelectorAll("[data-auth-form]").forEach((form) => {
    const submit = form.querySelector("[data-auth-submit]");
    const submitLabel = form.querySelector("[data-auth-submit-label]");
    const password = form.querySelector("#signup-password");
    const confirmation = form.querySelector("#signup-confirm-password");
    const confirmationError = form.querySelector("[data-confirm-error]");

    const validateConfirmation = () => {
      if (!password || !confirmation) return true;
      const matches = confirmation.value === password.value;
      if (confirmationError) {
        confirmationError.hidden = matches || !confirmation.value;
        confirmationError.textContent = matches
          ? ""
          : "Passwords do not match.";
      }
      confirmation.setCustomValidity(
        matches || !confirmation.value ? "" : "Passwords do not match."
      );
      return matches;
    };

    password?.addEventListener("input", validateConfirmation);
    confirmation?.addEventListener("input", validateConfirmation);

    form.addEventListener("submit", (event) => {
      if (!validateConfirmation()) {
        event.preventDefault();
        confirmation?.focus();
        return;
      }
      if (!form.checkValidity()) return;
      if (submit) {
        submit.disabled = true;
        submit.classList.add("is-loading");
      }
      if (submitLabel) submitLabel.textContent = "Please wait...";
    });
  });

  const sidebarToggle = document.querySelector("[data-sidebar-toggle]");
  const sidebarBackdrop = document.querySelector("[data-sidebar-close]");
  const notificationToggle = document.querySelector("[data-notification-toggle]");
  const notificationPanel = document.querySelector("[data-notification-panel]");
  const profileMenu = document.querySelector(".profile-menu");

  function closeSidebar() {
    document.body.classList.remove("sidebar-open");
    sidebarToggle?.setAttribute("aria-expanded", "false");
  }

  sidebarToggle?.addEventListener("click", () => {
    const isOpen = document.body.classList.toggle("sidebar-open");
    sidebarToggle.setAttribute("aria-expanded", String(isOpen));
  });
  sidebarBackdrop?.addEventListener("click", closeSidebar);
  document.querySelectorAll(".sidebar .nav-link").forEach((link) => {
    link.addEventListener("click", closeSidebar);
  });

  notificationToggle?.addEventListener("click", (event) => {
    event.stopPropagation();
    const isOpen = notificationToggle.getAttribute("aria-expanded") !== "true";
    notificationToggle.setAttribute("aria-expanded", String(isOpen));
    if (notificationPanel) notificationPanel.hidden = !isOpen;
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".notification-wrap")) {
      notificationToggle?.setAttribute("aria-expanded", "false");
      if (notificationPanel) notificationPanel.hidden = true;
    }
    if (!event.target.closest(".profile-menu") && profileMenu) profileMenu.open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeSidebar();
      if (profileMenu) profileMenu.open = false;
      notificationToggle?.setAttribute("aria-expanded", "false");
      if (notificationPanel) notificationPanel.hidden = true;
    }
  });

  const tableBody = document.querySelector("[data-email-rows]");
  const searchInput = document.querySelector("[data-email-search]");
  const categorySelect = document.querySelector("[data-email-category]");
  const prioritySelect = document.querySelector("[data-email-priority]");
  const resultCount = document.querySelector("[data-email-result-count]");

  if (!tableBody || !searchInput || !categorySelect || !prioritySelect) return;

  let debounceTimer;
  let pendingRequest;

  function addCell(row, value, className) {
    const cell = document.createElement("td");
    if (className) cell.className = className;
    cell.textContent = value ?? "";
    row.append(cell);
    return cell;
  }

  function addBadge(cell, label, className) {
    const badge = document.createElement("span");
    badge.className = className;
    badge.textContent = label;
    cell.append(badge);
  }

  function showEmpty(message) {
    tableBody.replaceChildren();
    const row = document.createElement("tr");
    row.className = "table-empty-row";
    const cell = document.createElement("td");
    cell.colSpan = 7;
    const state = document.createElement("div");
    state.className = "table-zero-state";
    const title = document.createElement("strong");
    title.textContent = message;
    const detail = document.createElement("p");
    detail.textContent = "Stored email records will appear here.";
    state.append(title, detail);
    cell.append(state);
    row.append(cell);
    tableBody.append(row);
  }

  function renderEmails(emails) {
    tableBody.replaceChildren();
    if (!emails.length) {
      showEmpty("No matching emails found");
      return;
    }

    emails.forEach((email) => {
      const row = document.createElement("tr");
      addCell(row, email.sender, "sender-cell");
      addCell(row, email.subject, "subject-cell");
      addCell(row, email.category, "category-text");

      const priorityCell = document.createElement("td");
      const priorityTone = String(email.priority).toLowerCase().replaceAll(" ", "-");
      addBadge(priorityCell, email.priority, `priority-badge priority-${priorityTone}`);
      row.append(priorityCell);

      const received = email.received_at ? new Date(email.received_at) : null;
      const dateLabel = received && !Number.isNaN(received.valueOf())
        ? new Intl.DateTimeFormat(undefined, { month: "short", day: "2-digit", year: "numeric" }).format(received)
        : "-";
      addCell(row, dateLabel, "date-cell");

      const statusCell = document.createElement("td");
      const statusTone = String(email.status).toLowerCase().replaceAll(" ", "-");
      addBadge(statusCell, email.status, `status-badge status-${statusTone}`);
      row.append(statusCell);

      const actionCell = document.createElement("td");
      const action = document.createElement("a");
      action.className = "row-action";
      action.href = `/emails/${encodeURIComponent(email.id)}`;
      action.textContent = "View details";
      actionCell.append(action);
      row.append(actionCell);
      tableBody.append(row);
    });
  }

  async function loadEmails() {
    pendingRequest?.abort();
    pendingRequest = new AbortController();
    const query = new URLSearchParams({ per_page: "8" });
    if (searchInput.value.trim()) query.set("q", searchInput.value.trim());
    if (categorySelect.value) query.set("category", categorySelect.value);
    if (prioritySelect.value) query.set("priority", prioritySelect.value);

    try {
      const response = await fetch(`/api/emails?${query}`, {
        headers: { Accept: "application/json" },
        signal: pendingRequest.signal,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Email records could not be loaded.");
      renderEmails(payload.emails);
      if (resultCount) {
        resultCount.textContent = `${payload.total} matching email${payload.total === 1 ? "" : "s"}`;
      }
    } catch (error) {
      if (error.name === "AbortError") return;
      showEmpty("Unable to load email records");
      if (resultCount) resultCount.textContent = error.message;
    }
  }

  function scheduleEmailSearch() {
    window.clearTimeout(debounceTimer);
    debounceTimer = window.setTimeout(loadEmails, 220);
  }

  searchInput.addEventListener("input", scheduleEmailSearch);
  categorySelect.addEventListener("change", loadEmails);
  prioritySelect.addEventListener("change", loadEmails);
})();

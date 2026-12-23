(() => {
  const form = document.querySelector("[data-dashboard-filter-form]");
  if (!form) return;

  const rangeSelect = form.querySelector("[data-date-range]");
  const dateFields = form.querySelector("[data-custom-date-fields]");
  const filterStatus = form.querySelector("[data-dashboard-filter-status]");
  const searchInput = form.querySelector("[data-dashboard-search]");
  const globalSearchForm = document.querySelector("[data-dashboard-global-search-form]");
  const globalSearch = document.querySelector("[data-dashboard-global-search]");
  let searchTimer;

  function updateDateFields() {
    if (dateFields) dateFields.hidden = rangeSelect?.value !== "custom";
  }

  function queryString() {
    const params = new URLSearchParams(new FormData(form));
    for (const [key, value] of [...params.entries()]) {
      if (!value) params.delete(key);
    }
    if (rangeSelect?.value !== "custom") {
      params.delete("date_from");
      params.delete("date_to");
    }
    return params.toString();
  }

  function applyFilters() {
    updateDateFields();
    if (rangeSelect?.value === "custom") {
      const start = form.querySelector('[name="date_from"]')?.value;
      const end = form.querySelector('[name="date_to"]')?.value;
      if (!start || !end || start > end) {
        if (filterStatus) {
          filterStatus.textContent = "Choose a valid start and end date to apply the custom range.";
        }
        return;
      }
    }
    if (filterStatus) filterStatus.textContent = "Filters applied; results update below.";
    window.dispatchEvent(new CustomEvent("dashboard:filters-change", {
      detail: { query: queryString() },
    }));
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    applyFilters();
  });
  form.addEventListener("reset", (event) => {
    event.preventDefault();
    for (const select of form.querySelectorAll("select")) select.value = "";
    for (const input of form.querySelectorAll('input[type="date"], input[type="search"]')) {
      input.value = "";
    }
    if (rangeSelect) rangeSelect.value = "30d";
    if (searchInput && globalSearch) globalSearch.value = "";
    if (filterStatus) filterStatus.textContent = "";
    applyFilters();
  });
  form.addEventListener("change", (event) => {
    if (event.target === rangeSelect) updateDateFields();
    applyFilters();
  });
  form.addEventListener("input", (event) => {
    if (event.target !== searchInput) return;
    window.clearTimeout(searchTimer);
    searchTimer = window.setTimeout(applyFilters, 250);
  });
  globalSearchForm?.addEventListener("submit", (event) => {
    if (!searchInput) return;
    event.preventDefault();
    searchInput.value = globalSearch?.value || "";
    applyFilters();
  });
  document.querySelector("[data-dashboard-refresh]")?.addEventListener("click", applyFilters);
  updateDateFields();
})();

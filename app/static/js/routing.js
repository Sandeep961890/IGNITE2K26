(() => {
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";

  document.querySelectorAll("[data-workflow-form]").forEach((form) => {
    const status = form.querySelector("[data-workflow-status]");
    const submit = form.querySelector('button[type="submit"]');

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const values = new FormData(form);
      const department = values.get("assigned_department");
      const assignee = values.get("assigned_to") || "";
      const action = values.get("recommended_action");
      const workflowStatus = values.get("workflow_status");
      const payload = {};
      if (department !== form.dataset.initialDepartment) {
        payload.assigned_department = department;
      }
      if (assignee !== form.dataset.initialAssignee) {
        payload.assigned_to = assignee ? Number(assignee) : null;
      }
      if (action !== form.dataset.initialAction) {
        payload.recommended_action = action;
      }
      if (workflowStatus !== form.dataset.initialStatus) {
        payload.workflow_status = workflowStatus;
      }
      if (Object.keys(payload).length) payload.reason = values.get("reason");
      status.hidden = false;
      status.textContent = "Saving audited workflow changes...";
      submit.disabled = true;
      try {
        const response = await fetch(form.dataset.endpoint, {
          method: "PATCH",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          },
          body: JSON.stringify(payload),
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.message || "The workflow could not be updated.");
        }
        status.textContent = result.changed_fields.length
          ? "Workflow saved. Refreshing the current workload..."
          : "No workflow values changed.";
        if (result.changed_fields.length) window.setTimeout(() => window.location.reload(), 500);
      } catch (error) {
        status.textContent = error.message || "The workflow update failed.";
        submit.disabled = false;
      }
    });
  });

  document.querySelectorAll("[data-workflow-generate]").forEach((button) => {
    const status = document.querySelector("[data-routing-generate-status]");
    button.addEventListener("click", async () => {
      button.disabled = true;
      status.hidden = false;
      status.textContent = "Generating and saving the current routing recommendation...";
      try {
        const response = await fetch(button.dataset.endpoint, {
          method: "POST",
          headers: { Accept: "application/json", "X-CSRFToken": csrfToken },
        });
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.message || "A routing workflow could not be created.");
        }
        status.textContent = "Workflow saved. Refreshing email details...";
        window.setTimeout(() => window.location.reload(), 500);
      } catch (error) {
        status.textContent = error.message || "The workflow request failed.";
        button.disabled = false;
      }
    });
  });
})();

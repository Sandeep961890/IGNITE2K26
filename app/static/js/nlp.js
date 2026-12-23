(() => {
  const panel = document.querySelector("[data-nlp-panel]");
  if (!panel) return;

  const button = panel.querySelector("[data-nlp-run]");
  const output = panel.querySelector("[data-nlp-output]");
  const errorMessage = panel.querySelector("[data-nlp-error]");
  const receivedAt = panel.dataset.receivedAt;

  function addHeading(parent, text) {
    const heading = document.createElement("h4");
    heading.className = "nlp-subheading";
    heading.textContent = text;
    parent.append(heading);
  }

  function showEmpty(parent, message) {
    const empty = document.createElement("p");
    empty.className = "entity-empty";
    empty.textContent = message;
    parent.append(empty);
  }

  function renderResult(result) {
    output.replaceChildren();
    if (result.processing_status === "partial" && result.warnings.length) {
      const warning = document.createElement("p");
      warning.className = "nlp-status-warning";
      warning.textContent = result.warnings.join(" ");
      output.append(warning);
    }

    addHeading(output, "Extracted entities");
    if (result.entities.length) {
      const list = document.createElement("ul");
      list.className = "entity-list";
      result.entities.forEach((entity) => {
        const item = document.createElement("li");
        item.className = "nlp-entity-item";
        const type = document.createElement("span");
        type.textContent = entity.entity_type;
        const details = document.createElement("div");
        const value = document.createElement("strong");
        value.textContent = entity.entity_value;
        const source = document.createElement("small");
        source.textContent = `${entity.source_text} · ${entity.extraction_method === "spacy_ner" ? "spaCy NER" : "Regex extraction"}`;
        details.append(value, source);
        item.append(type, details);
        list.append(item);
      });
      output.append(list);
    } else {
      showEmpty(output, "No entities were extracted.");
    }

    addHeading(output, "Explicit deadlines");
    if (result.deadlines.length) {
      const deadlines = document.createElement("ul");
      deadlines.className = "nlp-deadline-list";
      result.deadlines.forEach((deadline) => {
        const item = document.createElement("li");
        const expression = document.createElement("strong");
        expression.textContent = deadline.expression;
        const normalized = document.createElement("span");
        normalized.textContent = deadline.normalized_date
          ? `Normalized: ${deadline.normalized_date}`
          : "Unresolved; original expression retained.";
        item.append(expression, normalized);
        deadlines.append(item);
      });
      output.append(deadlines);
    } else {
      showEmpty(output, "No explicit deadlines were detected.");
    }

    addHeading(output, "Requested actions");
    if (result.action_items.length) {
      const actions = document.createElement("ul");
      actions.className = "nlp-action-list";
      result.action_items.forEach((action) => {
        const item = document.createElement("li");
        const type = document.createElement("span");
        type.className = "nlp-action-type";
        type.textContent = action.action_type;
        const text = document.createElement("p");
        text.textContent = action.action_text;
        item.append(type, text);
        if (action.responsible_person) {
          const person = document.createElement("small");
          person.textContent = `Explicitly addressed to ${action.responsible_person}`;
          item.append(person);
        }
        if (action.deadline) {
          const deadline = document.createElement("small");
          deadline.textContent = action.deadline.normalized_date
            ? `Deadline: ${action.deadline.expression} (${action.deadline.normalized_date})`
            : `Deadline: ${action.deadline.expression} (unresolved)`;
          item.append(deadline);
        }
        actions.append(item);
      });
      output.append(actions);
    } else {
      showEmpty(output, "No requested actions were detected.");
    }
    errorMessage.hidden = true;
  }

  button.addEventListener("click", async () => {
    button.disabled = true;
    button.textContent = "Extracting...";
    errorMessage.hidden = true;
    try {
      const response = await fetch("/api/extract-intelligence", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          email_id: Number(panel.dataset.emailId),
          subject: panel.dataset.subject || "",
          body: panel.dataset.body || "",
          ...(receivedAt ? { received_at: receivedAt } : {}),
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.message || "The email could not be processed.");
      }
      renderResult(result);
    } catch (error) {
      errorMessage.textContent = error.message || "The NLP service could not be reached.";
      errorMessage.hidden = false;
    } finally {
      button.disabled = false;
      button.textContent = "Extract entities and actions";
    }
  });
})();

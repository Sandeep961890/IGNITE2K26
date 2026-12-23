(() => {
  const panel = document.querySelector("[data-urgency-panel]");
  if (!panel) return;

  const runButton = panel.querySelector("[data-urgency-run]");
  if (!runButton) return;

  const resultPanel = panel.querySelector("[data-urgency-result]");
  const emptyState = panel.querySelector("[data-urgency-empty]");
  const priority = panel.querySelector("[data-urgency-priority]");
  const score = panel.querySelector("[data-urgency-score]");
  const explanation = panel.querySelector("[data-urgency-explanation]");
  const reviewWarning = panel.querySelector("[data-urgency-review]");
  const indicatorList = panel.querySelector("[data-urgency-indicators]");
  const errorMessage = panel.querySelector("[data-urgency-error]");

  function renderResult(result) {
    const badge = document.createElement("span");
    const tone = result.predicted_priority.toLowerCase().replaceAll(" ", "-");
    badge.className = `priority-badge priority-${tone}`;
    badge.textContent = result.predicted_priority;
    priority.replaceChildren(badge);
    score.textContent = `${result.urgency_score} / 100`;
    explanation.textContent = result.explanation;
    reviewWarning.hidden = !result.needs_human_review;

    indicatorList.replaceChildren();
    if (result.urgency_indicators.length) {
      result.urgency_indicators.forEach((indicator) => {
        const row = document.createElement("div");
        row.className = `urgency-indicator urgency-indicator-${indicator.priority.toLowerCase()}`;
        const level = document.createElement("strong");
        level.textContent = indicator.priority;
        const evidence = document.createElement("span");
        evidence.textContent = `${indicator.explanation} — "${indicator.phrase}"`;
        row.append(level, evidence);
        indicatorList.append(row);
      });
    } else {
      const empty = document.createElement("p");
      empty.className = "entity-empty";
      empty.textContent = "No contextual indicators were detected.";
      indicatorList.append(empty);
    }

    resultPanel.hidden = false;
    if (emptyState) emptyState.hidden = true;
    errorMessage.hidden = true;
  }

  runButton.addEventListener("click", async () => {
    errorMessage.hidden = true;
    runButton.disabled = true;
    runButton.textContent = "Analyzing...";
    try {
      const response = await fetch("/api/analyze-priority", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({
          email_id: Number(panel.dataset.emailId),
          subject: panel.dataset.subject || "",
          body: panel.dataset.body || "",
        }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.message || "The urgency analysis could not be completed.");
      }
      renderResult(payload);
    } catch (error) {
      errorMessage.textContent = error.message || "The urgency service could not be reached.";
      errorMessage.hidden = false;
    } finally {
      runButton.disabled = false;
      runButton.textContent = "Analyze urgency";
    }
  });
})();

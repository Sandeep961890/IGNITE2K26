(() => {
  const form = document.querySelector("[data-classification-form]");
  const resultPanel = document.querySelector("[data-classification-result]");
  if (!form || !resultPanel) return;

  const errorMessage = document.querySelector("[data-classification-error]");
  const submitButton = form.querySelector('button[type="submit"]');
  const categoryOutput = resultPanel.querySelector("[data-predicted-category]");
  const confidenceOutput = resultPanel.querySelector("[data-prediction-confidence]");
  const versionOutput = resultPanel.querySelector("[data-model-version]");
  const confidenceNote = resultPanel.querySelector("[data-confidence-note]");
  const probabilityList = resultPanel.querySelector("[data-probability-list]");
  const importantWords = resultPanel.querySelector("[data-important-words]");
  const modelReady = submitButton && !submitButton.disabled;

  function displayError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
    resultPanel.hidden = true;
  }

  function renderResult(result) {
    categoryOutput.textContent = result.predicted_category;
    confidenceOutput.textContent = `${(result.confidence * 100).toFixed(1)}%`;
    versionOutput.textContent = result.model_version;
    confidenceNote.textContent = [result.confidence_note, result.input_note]
      .filter(Boolean)
      .join(" ");

    probabilityList.replaceChildren();
    Object.entries(result.probabilities).forEach(([category, probability]) => {
      const row = document.createElement("div");
      row.className = "probability-row";
      const label = document.createElement("span");
      label.textContent = category;
      const track = document.createElement("div");
      track.className = "probability-track";
      const bar = document.createElement("span");
      bar.style.width = `${Math.max(0, Math.min(100, probability * 100))}%`;
      track.append(bar);
      const value = document.createElement("span");
      value.textContent = `${(probability * 100).toFixed(1)}%`;
      row.append(label, track, value);
      probabilityList.append(row);
    });

    importantWords.textContent = result.important_words.length
      ? result.important_words.map((item) => item.term).join(", ")
      : "No strongly indicative terms were found in the known vocabulary.";
    resultPanel.hidden = false;
    errorMessage.hidden = true;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!modelReady) return;

    const formData = new FormData(form);
    const subject = String(formData.get("subject") || "");
    const body = String(formData.get("body") || "");
    if (!subject.trim() && !body.trim()) {
      displayError("Enter a subject or email body to classify.");
      return;
    }

    errorMessage.hidden = true;
    submitButton.disabled = true;
    submitButton.textContent = "Classifying...";
    try {
      const response = await fetch("/api/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ subject, body }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.message || "The email could not be classified.");
      }
      renderResult(payload);
    } catch (error) {
      displayError(error.message || "The classifier could not be reached.");
    } finally {
      submitButton.disabled = !modelReady;
      submitButton.textContent = "Classify email";
    }
  });

  form.addEventListener("reset", () => {
    resultPanel.hidden = true;
    errorMessage.hidden = true;
  });
})();

(() => {
  const button = document.querySelector("[data-conversation-detect]");
  const status = document.querySelector("[data-conversation-status]");
  if (!button || !status) return;

  button.addEventListener("click", async () => {
    button.disabled = true;
    status.hidden = false;
    status.textContent = "Comparing stored email headers and similarity evidence...";
    try {
      const response = await fetch("/api/conversations/detect", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "X-CSRFToken": document.querySelector('meta[name="csrf-token"]')?.content || "",
        },
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.message || "Conversation detection could not be completed.");
      }
      status.textContent =
        `${result.conversation_count} conversation(s) detected; ` +
        `${result.unmatched_email_count} email(s) remain ungrouped; ` +
        `${result.manual_review_candidates.length} candidate(s) need review.`;
      window.setTimeout(() => window.location.reload(), 1100);
    } catch (error) {
      status.textContent = error.message || "Conversation detection failed.";
      button.disabled = false;
    }
  });
})();

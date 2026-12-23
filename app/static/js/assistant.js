(() => {
  const widget = document.querySelector("[data-ai-assistant]");
  if (!widget) return;

  const launcher = widget.querySelector("[data-ai-launcher]");
  const panel = widget.querySelector("[data-ai-panel]");
  const closeButton = widget.querySelector("[data-ai-close]");
  const newButton = widget.querySelector("[data-ai-new]");
  const clearButton = widget.querySelector("[data-ai-clear]");
  const form = widget.querySelector("[data-ai-form]");
  const input = widget.querySelector("[data-ai-input]");
  const sendButton = widget.querySelector("[data-ai-send]");
  const messages = widget.querySelector("[data-ai-messages]");
  const prompts = widget.querySelector("[data-ai-prompts]");
  const status = widget.querySelector("[data-ai-status]");
  const modelLabel = widget.querySelector("[data-ai-model]");
  const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";
  let conversationId = null;
  let sending = false;

  const setStatus = (kind, label) => {
    if (!status) return;
    status.dataset.status = kind;
    const text = status.querySelector("span");
    if (text) text.textContent = label;
  };

  const formatTime = (date = new Date()) =>
    new Intl.DateTimeFormat(undefined, {
      hour: "numeric",
      minute: "2-digit",
    }).format(date);

  const scrollLatest = () => {
    messages.scrollTop = messages.scrollHeight;
  };

  const addMessage = (role, text, options = {}) => {
    const bubble = document.createElement("div");
    bubble.className = `ai-message ai-message-${role}`;
    const roleLabel = document.createElement("span");
    roleLabel.className = "ai-message-role";
    roleLabel.textContent = role === "user" ? "You" : "IEI AI";
    const copy = document.createElement("div");
    copy.className = "ai-message-copy";
    if (role === "assistant") {
      appendFormattedText(copy, text);
    } else {
      copy.textContent = text;
    }
    const timestamp = document.createElement("time");
    timestamp.textContent = options.time || formatTime();
    bubble.append(roleLabel, copy, timestamp);
    messages.append(bubble);
    scrollLatest();
    return bubble;
  };

  const appendFormattedText = (container, text) => {
    const lines = String(text).split(/\r?\n/);
    let list = null;
    let code = null;
    lines.forEach((line) => {
      if (line.trim().startsWith("```")) {
        if (code) {
          container.append(code);
          code = null;
        } else {
          code = document.createElement("pre");
          list = null;
        }
        return;
      }
      if (code) {
        code.append(document.createTextNode(`${line}\n`));
        return;
      }
      if (!line.trim()) {
        list = null;
        container.append(document.createElement("br"));
        return;
      }
      const heading = line.match(/^#{1,3}\s+(.+)$/);
      if (heading) {
        list = null;
        const element = document.createElement("strong");
        element.className = "ai-message-heading";
        appendInlineFormatting(element, heading[1]);
        container.append(element);
        return;
      }
      const bullet = line.match(/^[-*]\s+(.+)$/);
      const numbered = line.match(/^\d+[.)]\s+(.+)$/);
      if (bullet || numbered) {
        if (!list) {
          list = document.createElement(bullet ? "ul" : "ol");
          container.append(list);
        }
        const item = document.createElement("li");
        appendInlineFormatting(item, (bullet || numbered)[1]);
        list.append(item);
        return;
      }
      list = null;
      const paragraph = document.createElement("p");
      appendInlineFormatting(paragraph, line);
      container.append(paragraph);
    });
  };

  const appendInlineFormatting = (container, text) => {
    const pattern = /\*\*([^*]+)\*\*/g;
    let cursor = 0;
    let match;
    while ((match = pattern.exec(text))) {
      container.append(document.createTextNode(text.slice(cursor, match.index)));
      const strong = document.createElement("strong");
      strong.textContent = match[1];
      container.append(strong);
      cursor = match.index + match[0].length;
    }
    container.append(document.createTextNode(text.slice(cursor)));
  };

  const setTyping = (active) => {
    const existing = messages.querySelector("[data-ai-typing]");
    if (!active) {
      existing?.remove();
      return;
    }
    if (existing) return;
    const bubble = document.createElement("div");
    bubble.className = "ai-message ai-message-assistant ai-message-typing";
    bubble.dataset.aiTyping = "true";
    bubble.innerHTML =
      '<span class="ai-message-role">IEI AI</span>' +
      '<p><i></i><i></i><i></i></p>';
    messages.append(bubble);
    scrollLatest();
  };

  const openPanel = () => {
    panel.hidden = false;
    widget.classList.add("is-open");
    launcher.setAttribute("aria-expanded", "true");
    requestAnimationFrame(() => input.focus());
  };

  const closePanel = () => {
    widget.classList.remove("is-open");
    launcher.setAttribute("aria-expanded", "false");
    window.setTimeout(() => {
      panel.hidden = true;
    }, 180);
  };

  launcher.addEventListener("click", () => {
    if (widget.classList.contains("is-open")) closePanel();
    else openPanel();
  });
  closeButton?.addEventListener("click", closePanel);

  const checkStatus = async () => {
    setStatus("connecting", "Checking");
    try {
      const response = await fetch("/api/assistant/status", {
        headers: { Accept: "application/json" },
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || "Status unavailable.");
      if (data.status === "connected") {
        setStatus("connected", "Connected");
        if (modelLabel) modelLabel.textContent = data.model;
      } else if (data.status === "model_unavailable") {
        setStatus("model-unavailable", "Model unavailable");
      } else {
        setStatus("offline", "Offline");
      }
    } catch (_error) {
      setStatus("offline", "Offline");
    }
  };

  const clearConversation = async () => {
    try {
      await fetch("/api/assistant/clear", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          "X-CSRFToken": csrfToken,
        },
        body: JSON.stringify({ conversation_id: conversationId }),
      });
    } catch (_error) {
      // The visible session UI can still reset without exposing a backend error.
    }
    conversationId = null;
    messages.replaceChildren();
    addMessage("assistant", "Conversation cleared. How can I help?");
  };

  newButton?.addEventListener("click", clearConversation);
  clearButton?.addEventListener("click", clearConversation);

  prompts?.addEventListener("click", (event) => {
    const button = event.target.closest("[data-ai-prompt]");
    if (!button) return;
    input.value = button.dataset.aiPrompt || "";
    input.focus();
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!sending) form.requestSubmit();
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (sending) return;
    const message = input.value.trim();
    if (!message) return;
    sending = true;
    sendButton.disabled = true;
    input.disabled = true;
    addMessage("user", message);
    input.value = "";
    prompts?.setAttribute("hidden", "");
    setTyping(true);

    try {
      const response = await fetch("/api/assistant/chat", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
          "X-CSRFToken": csrfToken,
        },
        body: JSON.stringify({
          message,
          conversation_id: conversationId,
        }),
      });
      const data = await response.json();
      setTyping(false);
      if (!response.ok) {
        addMessage("assistant", data.message || "The assistant request failed.");
        if (data.error === "ollama_offline") setStatus("offline", "Offline");
        if (data.error === "model_unavailable") {
          setStatus("model-unavailable", "Model unavailable");
        }
        return;
      }
      conversationId = data.conversation_id;
      if (modelLabel) modelLabel.textContent = data.model;
      setStatus("connected", "Connected");
      addMessage("assistant", data.reply);
    } catch (_error) {
      setTyping(false);
      addMessage("assistant", "The assistant request could not be completed.");
      setStatus("offline", "Offline");
    } finally {
      sending = false;
      sendButton.disabled = false;
      input.disabled = false;
      input.focus();
    }
  });

  checkStatus();
})();

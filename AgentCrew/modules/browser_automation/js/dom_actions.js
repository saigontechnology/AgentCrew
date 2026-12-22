function domRegistry() { return globalThis.__agentcrewSemanticDOM || null; }

function domParent(node) {
  return node.parentElement || (node.getRootNode && node.getRootNode().host) || null;
}

function domFind(xpath) {
  if (xpath && xpath.startsWith("agentcrew-ref:")) {
    return domRegistry() ? domRegistry().resolve(xpath.slice(14)) : null;
  }
  return document.evaluate(xpath, document, null,
    XPathResult.FIRST_ORDERED_NODE_TYPE, null).singleNodeValue;
}

function domFailure(code, retry = false) {
  return { success: false, code, retry };
}

function domIdentity(element, xpath) {
  if (xpath && xpath.startsWith("agentcrew-ref:")) {
    return !!domRegistry() && domRegistry().valid(xpath.slice(14), element);
  }
  return element && element.nodeType === 1 && element.isConnected &&
    element.ownerDocument === document && domFind(xpath) === element;
}

function domEnabled(element) {
  for (let node = element; node; node = domParent(node)) {
    if (node.inert || (node.getAttribute("aria-disabled") || "").trim().toLowerCase() === "true") return false;
  }
  return !element.disabled && !element.matches(":disabled");
}

function domReadonly(element) {
  for (let node = element; node; node = domParent(node)) {
    if ((node.getAttribute("aria-readonly") || "").trim().toLowerCase() === "true") return true;
  }
  return element.readOnly === true;
}

function domPainted(element) {
  if (!element || !element.isConnected) return false;
  if (typeof element.checkVisibility === "function" &&
      !element.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true,
        contentVisibilityAuto: true })) return false;
  for (let node = element; node; node = domParent(node)) {
    const style = node.ownerDocument.defaultView.getComputedStyle(node);
    if (style.display === "none" || style.visibility === "hidden" ||
        style.visibility === "collapse" || Number(style.opacity) === 0 ||
        style.contentVisibility === "hidden") return false;
  }
  return true;
}

function domRectVisible(rect, element) {
  let left = Math.max(0, rect.left), top = Math.max(0, rect.top);
  const win = element.ownerDocument.defaultView;
  let right = Math.min(win.innerWidth, rect.right), bottom = Math.min(win.innerHeight, rect.bottom);
  for (let node = domParent(element); node; node = domParent(node)) {
    const style = node.ownerDocument.defaultView.getComputedStyle(node);
    const clip = node.getBoundingClientRect();
    if (/(hidden|clip|scroll|auto)/.test(style.overflowX)) {
      left = Math.max(left, clip.left);
      right = Math.min(right, clip.right);
    }
    if (/(hidden|clip|scroll|auto)/.test(style.overflowY)) {
      top = Math.max(top, clip.top);
      bottom = Math.min(bottom, clip.bottom);
    }
  }
  return right > left && bottom > top ? { left, top, right, bottom } : null;
}

function domVisible(element) {
  return domPainted(element) && Array.from(element.getClientRects()).some(
    rect => domRectVisible(rect, element) !== null);
}

function domKind(element) {
  const tag = element.tagName.toLowerCase();
  if (tag === "select" && !element.multiple) return "select";
  if (tag === "input") {
    if (element.type === "file") return "file";
    if (element.type === "checkbox") return "checkbox";
    if (element.type === "number") return "number";
    return ["text", "search", "email", "url", "tel", "password"].includes(element.type)
      ? "text" : "unsupported";
  }
  if (tag === "textarea" || element.isContentEditable) return "text";
  return "unsupported";
}

function domState(element, kind) {
  if (!domEnabled(element)) return domFailure("disabled", true);
  if (domReadonly(element)) return domFailure("readonly");
  const actual = domKind(element);
  if ((kind === "input" && !["text", "select", "number"].includes(actual)) ||
      (kind && kind !== "input" && kind !== actual)) return domFailure("unsupported");
  if (!domPainted(element)) return domFailure("hidden", true);
  return { success: true, kind: actual };
}

function domValue(element) {
  return element.isContentEditable ? (element.textContent === "" ? "" :
    element.innerText.replace(/\r\n/g, "\n")) : element.value;
}

function domFocused(element) {
  if (domRegistry() && !domRegistry().focused(element)) return false;
  let active = element.ownerDocument.activeElement;
  while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement;
  if (active !== element && !element.contains(active)) return false;
  if (element.isContentEditable) {
    const selection = element.ownerDocument.defaultView.getSelection();
    return selection && selection.rangeCount > 0 &&
      element.contains(selection.anchorNode) && element.contains(selection.focusNode);
  }
  return active === element;
}

function domAction(element, xpath, operation, options) {
  if (operation === "scroll" && xpath === null) {
    if (element !== window) return domFailure("target_changed");
  } else if (!domIdentity(element, xpath)) {
    return domFailure("target_changed");
  }
  if (operation === "scroll_into_view") {
    element.scrollIntoView({behavior: "instant", block: "center", inline: "center"});
    return domIdentity(element, xpath) ? {success: true} : domFailure("target_changed");
  }
  if (operation === "file_input") {
    if (element.tagName !== "INPUT" || element.type !== "file") return domFailure("unsupported");
    const state = domState(element, "file");
    return state.success ? {...state, multiple: element.multiple, accept: element.accept} : state;
  }
  if (operation === "verify_input") {
    return { success: true, verified: domValue(element) === options.value &&
      (domKind(element) !== "number" || element.validity.valid) };
  }
  if (operation === "verify_checked") {
    return { success: true, verified: element.checked === options.checked && !element.indeterminate };
  }
  if (operation === "scroll") {
    const root = xpath === null ? document.scrollingElement : element;
    if (!root || (xpath !== null && !domVisible(root))) return domFailure("hidden");
    const dx = options.direction === "left" ? -options.amount :
      options.direction === "right" ? options.amount : 0;
    const dy = options.direction === "up" ? -options.amount :
      options.direction === "down" ? options.amount : 0;
    const before = dx ? root.scrollLeft : root.scrollTop;
    root.scrollBy({ left: dx, top: dy, behavior: "instant" });
    const x = root.scrollLeft, y = root.scrollTop;
    const maxX = Math.max(0, root.scrollWidth - root.clientWidth);
    const maxY = Math.max(0, root.scrollHeight - root.clientHeight);
    const rtl = getComputedStyle(root).direction === "rtl";
    const boundary = options.direction === "up" ? y <= 0 :
      options.direction === "down" ? y >= maxY - 1 :
      options.direction === "left" ? x <= (rtl ? -maxX : 0) + 1 :
      x >= (rtl ? 0 : maxX) - 1;
    return { success: true, scroll_x: x, scroll_y: y,
      at_boundary: boundary || (dx ? x : y) === before };
  }
  const state = domState(element, options.kind);
  if (!state.success) return state;
  if (operation === "check") return clickElement(element, xpath, options, state.kind);
  if (operation === "focus") {
    const focused = focusAndClearElement(element);
    if (!domIdentity(element, xpath)) return domFailure("target_changed");
    const current = domState(element, options.kind);
    return current.success ? focused : current;
  }
  if (operation === "input_ready") {
    return domFocused(element) ? { success: true } : domFailure("focus_lost");
  }
  if (operation === "set_number") {
    return state.kind === "number" ? setNumberValue(element, xpath, options.value) : domFailure("unsupported");
  }
  if (operation === "commit_input") {
    if (state.kind === "select") return domAction(element, xpath, "select", options);
    if (state.kind === "number") return setNumberValue(element, xpath, options.value);
    if (!domFocused(element)) return domFailure("focus_lost");
    if (domValue(element) !== options.value) return domFailure("verification");
    return triggerInputEvents(element, xpath, false);
  }
  if (operation === "select") {
    if (state.kind !== "select") return domFailure("unsupported");
    const option = Array.from(element.options).find(item => item.value === options.value);
    if (!option || option.disabled ||
        (option.parentElement.tagName === "OPTGROUP" && option.parentElement.disabled)) {
      return domFailure("option");
    }
    if (element.value === options.value) return { success: true, changed: false };
    const setter = Object.getOwnPropertyDescriptor(element.ownerDocument.defaultView.HTMLSelectElement.prototype, "value").set;
    setter.call(element, options.value);
    return triggerInputEvents(element, xpath, true);
  }
  return domFailure("invalid_operation");
}

function domCondition(condition, text, xpath) {
  if (condition === "url_contains") return { success: true, matched: location.href.includes(text) };
  if (condition === "element_visible" || condition === "element_enabled") {
    const element = domFind(xpath);
    if (xpath && xpath.startsWith("agentcrew-ref:") && !element) return domFailure("target_changed");
    return { success: true, matched: !!element && element.nodeType === 1 &&
      (condition === "element_visible" ? domVisible(element) :
        domEnabled(element) && !domReadonly(element)) };
  }
  const normalize = value => value.replace(/\s+/g, " ").trim();
  const root = xpath === null ? (document.body || document.documentElement) : domFind(xpath);
  if (!root) return { success: true, matched: condition === "text_hidden" };
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const parts = [];
  let node;
  while ((node = walker.nextNode())) {
    const parent = node.parentElement;
    if (!parent || parent.closest("script,style,noscript,template") || !domPainted(parent)) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    if (Array.from(range.getClientRects()).some(rect => domRectVisible(rect, parent))) {
      parts.push(node.textContent);
    }
  }
  const needle = normalize(text);
  const found = normalize(parts.join(" ")).includes(needle) ||
    normalize(parts.join("")).includes(needle);
  return { success: true, matched: condition === "text_hidden" ? !found : found };
}

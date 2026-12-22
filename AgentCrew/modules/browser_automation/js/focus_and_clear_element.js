function focusAndClearElement(element) {
  const kind = domKind(element);
  if (!["text", "select", "number"].includes(kind)) return domFailure("unsupported");
  element.focus({ preventScroll: true });
  if (kind !== "text") return domFocused(element)
    ? { success: true, canSimulateTyping: false } : domFailure("focus_lost");
  if (element.isContentEditable) {
    const range = element.ownerDocument.createRange();
    range.selectNodeContents(element);
    const selection = element.ownerDocument.defaultView.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
  } else {
    element.select();
  }
  return domFocused(element) ? { success: true, canSimulateTyping: true } : domFailure("focus_lost");
}

function domNumberValid(element, value) {
  if (typeof value !== "string") return false;
  const probe = element.ownerDocument.createElement("input");
  probe.type = "number";
  for (const name of ["min", "max", "step", "value"]) {
    const attribute = element.getAttribute(name);
    if (attribute !== null) probe.setAttribute(name, attribute);
  }
  probe.required = element.required;
  const setter = Object.getOwnPropertyDescriptor(element.ownerDocument.defaultView.HTMLInputElement.prototype, "value").set;
  setter.call(probe, value);
  return probe.value === value && probe.validity.valid &&
    (value === "" || Number.isFinite(probe.valueAsNumber));
}

function setNumberValue(element, xpath, value) {
  if (!domNumberValid(element, value)) return domFailure("number");
  const focused = focusAndClearElement(element);
  if (!focused.success) return focused;
  if (!domIdentity(element, xpath)) return domFailure("target_changed");
  const state = domState(element, "number");
  if (!state.success) return state;
  if (!domNumberValid(element, value)) return domFailure("number");
  const changed = element.value !== value;
  if (changed) {
    const setter = Object.getOwnPropertyDescriptor(element.ownerDocument.defaultView.HTMLInputElement.prototype, "value").set;
    setter.call(element, value);
    if (element.value !== value) return domFailure("verification");
    const events = triggerInputEvents(element, xpath, true);
    if (!events.success) return events;
  }
  if (!domIdentity(element, xpath)) return domFailure("target_changed");
  return element.value === value && element.validity.valid
    ? { success: true, changed } : domFailure("verification");
}

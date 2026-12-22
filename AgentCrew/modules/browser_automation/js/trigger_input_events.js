function triggerInputEvents(element, xpath, includeInput) {
  if (includeInput) {
    element.dispatchEvent(new element.ownerDocument.defaultView.Event("input", { bubbles: true, composed: true }));
    if (!domIdentity(element, xpath)) return domFailure("target_changed");
  }
  element.dispatchEvent(new element.ownerDocument.defaultView.Event("change", { bubbles: true }));
  return { success: true, changed: true };
}

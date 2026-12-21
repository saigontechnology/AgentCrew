function triggerInputEvents(element, xpath, includeInput) {
  if (includeInput) {
    element.dispatchEvent(new Event("input", { bubbles: true, composed: true }));
    if (!domIdentity(element, xpath)) return domFailure("target_changed");
  }
  element.dispatchEvent(new Event("change", { bubbles: true }));
  return { success: true, changed: true };
}

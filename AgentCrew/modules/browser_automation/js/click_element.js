function clickElement(element, xpath, options, kind) {
  if (options.scroll) element.scrollIntoView({ behavior: "instant", block: "center", inline: "center" });
  if (!domIdentity(element, xpath)) return domFailure("target_changed");
  const state = domState(element, options.kind);
  if (!state.success) return state;
  const registry = domRegistry();
  if (registry && xpath.startsWith("agentcrew-ref:")) {
    const measured = registry.geometry(element, true);
    if (!measured.success) return domFailure(measured.code, ["hidden", "intercepted"].includes(measured.code));
    if (options.rect && measured.rect.some((value, index) => Math.abs(value - options.rect[index]) > 0.5)) return domFailure("unstable", true);
    return {success: true, x: measured.x, y: measured.y, rect: measured.rect, kind,
      checked: element.checked === true, indeterminate: element.indeterminate === true,
      elementInfo: {tagName: element.tagName.toLowerCase(), left: measured.rect[0], top: measured.rect[1],
        width: measured.rect[2], height: measured.rect[3]}};
  }
  const rect = element.getBoundingClientRect();
  const bounds = domRectVisible(rect, element);
  if (!bounds) return domFailure("hidden", true);
  const sample = [rect.left, rect.top, rect.width, rect.height];
  if (options.rect && sample.some((value, index) => Math.abs(value - options.rect[index]) > 0.5)) {
    return domFailure("unstable", true);
  }
  const x = (bounds.left + bounds.right) / 2;
  const y = (bounds.top + bounds.bottom) / 2;
  const hit = document.elementFromPoint(x, y);
  if (!hit || (hit !== element && !element.contains(hit))) return domFailure("intercepted", true);
  return {
    success: true, x, y, rect: sample, kind,
    checked: element.checked === true, indeterminate: element.indeterminate === true,
    elementInfo: {
      tagName: element.tagName.toLowerCase(), width: rect.width, height: rect.height,
      left: rect.left, top: rect.top,
    },
  };
}

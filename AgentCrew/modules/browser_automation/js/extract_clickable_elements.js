/** Extract distinct visible clickable controls without password metadata. */
(() => {
  const clickableElements = new Map();
  const seenElements = new Set();

  function isElementVisible(element) {
    if (!element || element.nodeType !== 1 || element.disabled) return false;
    let visibleElement = element;
    if (!element.checkVisibility()) {
      if (element.tagName.toLowerCase() !== "input" ||
          !["checkbox", "radio"].includes(element.type)) return false;
      visibleElement = element.parentElement;
      if (!visibleElement || !visibleElement.checkVisibility()) return false;
    }
    const rect = visibleElement.getBoundingClientRect();
    return (
      rect.top < (window.innerHeight || document.documentElement.clientHeight) &&
      rect.bottom > 0 &&
      rect.left < (window.innerWidth || document.documentElement.clientWidth) &&
      rect.right > 0 &&
      (rect.width > 1 || rect.height > 1)
    );
  }

  function getXPath(element) {
    const parts = [];
    for (let current = element; current && current.nodeType === 1; current = current.parentElement) {
      let index = 1;
      for (let sibling = current.previousElementSibling; sibling; sibling = sibling.previousElementSibling) {
        if (sibling.tagName === current.tagName) index++;
      }
      parts.unshift(`${current.tagName.toLowerCase()}[${index}]`);
    }
    return "/" + parts.join("/");
  }

  const selectors = [
    "a[href]", "button", 'input[type="button"]', 'input[type="submit"]',
    'input[type="reset"]', 'input[type="checkbox"]', 'input[type="radio"]',
    "select", "[onclick]", '[role="button"]', "[tabindex]", "area[href]",
    '[role="combobox"][aria-haspopup=true]', "label[for]", "details summary",
  ];

  document.querySelectorAll(selectors.join(",")).forEach((element) => {
    const tagName = element.tagName.toLowerCase();
    const elementType = tagName === "input" ? (element.type || "text").toLowerCase() : tagName;
    if (elementType === "password" || !isElementVisible(element)) return;
    const xpath = getXPath(element);
    if (seenElements.has(xpath)) return;
    seenElements.add(xpath);

    const label = element.labels && element.labels[0];
    let displayText = element.getAttribute("aria-label") ||
      (label && (label.innerText || label.textContent)) || "";
    if (!displayText) {
      const altTexts = Array.from(element.querySelectorAll("img"), (image) =>
        image.getAttribute("alt") || image.getAttribute("aria-label") || ""
      ).filter(Boolean);
      displayText = altTexts.join(", ");
    }
    if (!displayText) displayText = element.innerText || element.textContent || element.title || "";
    if (!displayText && ["button", "submit", "reset"].includes(elementType)) {
      displayText = element.value || "";
    }
    const checkable = elementType === "checkbox" || elementType === "radio";
    if (!displayText && checkable) {
      const parent = element.closest("label") || element.parentElement;
      displayText = (parent && (parent.innerText || parent.textContent)) || "";
    }
    displayText = displayText.trim().replace(/\s+/g, " ");
    clickableElements.set(element, {
      name: displayText,
      row: {
        xpath, type: elementType,
        text: displayText.length > 50 ? displayText.substring(0, 50) + "..." : displayText,
        ...(checkable ? { checked: Boolean(element.checked) } : {}),
      },
    });
  });

  return Array.from(clickableElements)
    .filter(([element, candidate]) => {
      if (candidate.row.type !== "label" || element.onclick ||
          ["onclick", "role", "tabindex"].some((name) => element.hasAttribute(name))) return true;
      const control = element.control;
      const represented = clickableElements.get(control);
      if (!represented || !candidate.name || candidate.name !== represented.name ||
          !["input", "button", "select", "textarea"].includes(control.tagName.toLowerCase())) return true;
      return control.matches?.(":disabled") ||
        !control.checkVisibility({ opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: true }) ||
        !isElementVisible(control);
    })
    .map(([, candidate]) => candidate.row);
})();

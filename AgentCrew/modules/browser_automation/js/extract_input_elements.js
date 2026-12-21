/** Extract visible input controls without reading password values. */
(() => {
  const inputElements = [];
  const seenElements = new Set();

  function isElementVisible(element) {
    if (!element || element.nodeType !== 1 || !element.checkVisibility()) {
      return false;
    }
    const rect = element.getBoundingClientRect();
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

  function getLabelText(element) {
    const label = element.labels && element.labels[0];
    const parentLabel = label || element.closest("label");
    return parentLabel
      ? parentLabel.getAttribute("aria-label") || parentLabel.innerText || parentLabel.textContent || ""
      : "";
  }

  const selectors = [
    'input[type="text"]',
    'input[type="email"]',
    'input[type="password"]',
    'input[type="number"]',
    'input[type="tel"]',
    'input[type="url"]',
    'input[type="search"]',
    'input[type="date"]',
    'input[type="datetime-local"]',
    'input[type="time"]',
    'input[type="month"]',
    'input[type="week"]',
    'input[type="color"]',
    'input[type="range"]',
    'input[type="file"]',
    'input[type="checkbox"]',
    'input[type="radio"]',
    "input:not([type])",
    "textarea",
    "select",
    '[contenteditable="true"]',
  ];

  document.querySelectorAll(selectors.join(",")).forEach((element) => {
    if (!isElementVisible(element)) return;
    const xpath = getXPath(element);
    if (seenElements.has(xpath)) return;
    seenElements.add(xpath);

    const tagName = element.tagName.toLowerCase();
    const elementType = tagName === "input"
      ? (element.type || "text").toLowerCase()
      : element.hasAttribute("contenteditable") ? "contenteditable" : tagName;
    const required = Boolean(element.required || element.hasAttribute("required"));
    const disabled = Boolean(element.disabled || element.hasAttribute("disabled"));

    if (elementType === "password") {
      inputElements.push({
        xpath, type: "password", description: "Password", required, disabled,
        name: "", value: "[REDACTED]",
      });
      return;
    }

    const name = element.name || "";
    let description = element.getAttribute("aria-label") || element.placeholder ||
      getLabelText(element) || element.title || name || "";
    description = description.replace(/\s+/g, " ").trim();
    if (description.length > 50) description = description.substring(0, 50) + "...";

    const options = elementType === "select" && element.options
      ? Array.from(element.options, (option) => ({
          value: option.value, label: option.label || option.text || "",
          disabled: Boolean(option.disabled),
        }))
      : null;

    const checkable = elementType === "checkbox" || elementType === "radio";
    let value = checkable ? "" : element.value || "";
    if (elementType === "select" && element.selectedOptions && element.selectedOptions.length) {
      const selectedText = element.selectedOptions[0].text;
      if (selectedText && selectedText !== value) value = `${value} (${selectedText})`;
    }

    inputElements.push({
      xpath, type: elementType, description: description || "_no description_",
      required, disabled, name, value,
      ...(checkable ? { checked: Boolean(element.checked) } : {}),
      ...(options ? { options } : {}),
    });
  });

  return inputElements;
})();

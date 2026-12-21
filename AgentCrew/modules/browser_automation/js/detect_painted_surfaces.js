/**
 * Detect visible canvas surfaces that cover more than 40 percent of the viewport.
 * Read-only: does not mutate the page or draw overlay boxes.
 *
 * @returns {{success: boolean, surfaces?: Array, error?: string}}
 */
function detectPaintedSurfaces() {
  try {
    const viewportWidth =
      window.innerWidth || document.documentElement.clientWidth || 0;
    const viewportHeight =
      window.innerHeight || document.documentElement.clientHeight || 0;
    const viewportArea = viewportWidth * viewportHeight;
    if (!viewportArea) {
      return { success: true, surfaces: [] };
    }

    const interactiveSelector = [
      "a[href]",
      "button",
      "input",
      "select",
      "textarea",
      "[role='button']",
      "[role='link']",
      "[role='checkbox']",
      "[role='radio']",
      "[role='tab']",
      "[role='menuitem']",
      "[onclick]",
    ].join(",");

    function isVisible(element) {
      if (!element || element.nodeType !== 1) {
        return false;
      }
      if (element.disabled) {
        return false;
      }
      if (
        typeof element.checkVisibility === "function" &&
        !element.checkVisibility()
      ) {
        return false;
      }
      const style = window.getComputedStyle(element);
      if (
        style.display === "none" ||
        style.visibility === "hidden" ||
        Number(style.opacity) === 0
      ) {
        return false;
      }
      const rect = element.getBoundingClientRect();
      if (rect.width <= 1 || rect.height <= 1) {
        return false;
      }
      return (
        rect.bottom > 0 &&
        rect.right > 0 &&
        rect.top < viewportHeight &&
        rect.left < viewportWidth
      );
    }

    const controls = Array.from(
      document.querySelectorAll(interactiveSelector),
    ).filter(isVisible);
    const surfaces = [];

    document.querySelectorAll("canvas").forEach((canvas) => {
      if (!isVisible(canvas)) {
        return;
      }
      const rect = canvas.getBoundingClientRect();
      const area = rect.width * rect.height;
      if (area <= viewportArea * 0.4) {
        return;
      }
      let inside = 0;
      controls.forEach((control) => {
        const box = control.getBoundingClientRect();
        const centerX = box.left + box.width / 2;
        const centerY = box.top + box.height / 2;
        if (
          centerX >= rect.left &&
          centerX <= rect.right &&
          centerY >= rect.top &&
          centerY <= rect.bottom
        ) {
          inside += 1;
        }
      });
      surfaces.push({
        tag: canvas.tagName.toLowerCase(),
        bounds: {
          x: rect.left,
          y: rect.top,
          width: rect.width,
          height: rect.height,
        },
        area_ratio: area / viewportArea,
        interactive_centers_inside: inside,
        few_interactive_controls: inside < 3,
      });
    });

    return { success: true, surfaces: surfaces };
  } catch (error) {
    return { success: false, error: String(error) };
  }
}

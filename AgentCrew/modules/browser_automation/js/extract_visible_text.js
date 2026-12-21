(() => {
  const body = document.body;
  if (!body || !body.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) return "";
  return body.innerText || "";
})();

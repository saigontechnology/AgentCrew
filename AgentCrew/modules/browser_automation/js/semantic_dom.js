function semanticDOM() {
  const existing = globalThis.__agentcrewSemanticDOM;
  if (existing && existing.document === document && existing.root === document.documentElement) return existing;
  if (existing) existing.clear();
  const documentRoot = document.documentElement;
  const MAX_REFERENCES = 4096, MAX_ROWS = 1500, MAX_FRAMES = 64;
  const entries = new Map(), byNode = new WeakMap(), frames = new Map();
  const observers = new Map(), ignored = new WeakSet();
  const token = () => Array.from(crypto.getRandomValues(new Uint32Array(4)), value => value.toString(16).padStart(8, "0")).join("");
  const generation = token();
  const normalize = (text, limit = 240) => String(text || "").replace(/\s+/g, " ").trim().slice(0, limit);
  const parent = node => node && (node.parentElement || (node.getRootNode && node.getRootNode().host) || null);
  const style = node => node.ownerDocument.defaultView.getComputedStyle(node);
  const field = node => /^(INPUT|TEXTAREA|SELECT|OPTION)$/.test(node.tagName) || node.isContentEditable ||
    /^(textbox|searchbox|combobox)$/.test(node.getAttribute("role") || "");
  const painted = node => {
    if (!node || !node.isConnected) return false;
    for (let current = node; current; current = parent(current)) {
      const css = style(current);
      if (current.hidden || current.getAttribute("aria-hidden") === "true" || css.display === "none" ||
          css.visibility === "hidden" || css.visibility === "collapse" || Number(css.opacity) === 0 ||
          css.contentVisibility === "hidden") return false;
    }
    return true;
  };
  const safeText = (node, limit = 240) => {
    const parts = [];
    let size = 0, visited = 0;
    const visit = current => {
      if (!current || size >= limit * 2 || ++visited > 3000) return;
      if (current.nodeType === 3) {
        parts.push(current.textContent || "");
        size += (current.textContent || "").length;
        return;
      }
      if (current.nodeType !== 1 || field(current) || !painted(current) ||
          /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE)$/.test(current.tagName)) return;
      if (current.tagName === "SLOT" && current.assignedNodes().length) {
        current.assignedNodes().forEach(visit);
      } else {
        Array.from((current.shadowRoot || current).childNodes).forEach(visit);
      }
    };
    visit(node);
    return normalize(parts.join(" "), limit);
  };
  const labelled = node => {
    const root = node.getRootNode();
    const ids = normalize(node.getAttribute("aria-labelledby"), 1000).split(" ").filter(Boolean);
    return normalize(ids.map(id => safeText(root.getElementById ? root.getElementById(id) : null)).join(" "));
  };
  const labels = node => normalize(Array.from(node.labels || []).map(label => safeText(label)).join(" "));
  const name = node => labelled(node) || normalize(node.getAttribute("aria-label")) || labels(node) ||
    (/^(IMG|AREA)$/.test(node.tagName) || (node.tagName === "INPUT" && node.type === "image")
      ? normalize(node.getAttribute("alt")) : "") || normalize(node.getAttribute("title")) || safeText(node);
  const role = node => {
    const explicit = normalize(node.getAttribute("role"), 80).split(" ")[0];
    if (explicit && explicit !== "none" && explicit !== "presentation") return explicit;
    const tag = node.tagName;
    if (tag === "INPUT") return ({checkbox: "checkbox", radio: "radio", range: "slider", number: "spinbutton",
      button: "button", submit: "button", reset: "button", image: "button", search: "searchbox", file: "button"})[node.type] || "textbox";
    if (tag === "SELECT") return node.multiple ? "listbox" : "combobox";
    return ({BUTTON: "button", A: node.hasAttribute("href") ? "link" : "", TEXTAREA: "textbox", SUMMARY: "button",
      TR: "row", LI: "listitem", DIALOG: "dialog", FORM: "form", SECTION: "region", ARTICLE: "article",
      FIELDSET: "group"})[tag] || (node.isContentEditable ? "textbox" : "");
  };
  const heading = node => {
    const legend = node.tagName === "FIELDSET" && node.querySelector("legend");
    const found = legend || node.querySelector("h1,h2,h3,h4,h5,h6,[role=heading]");
    return found && painted(found) ? safeText(found) : "";
  };
  const contextInfo = node => {
    const kind = role(node);
    if (["row", "listitem"].includes(kind)) return {role: kind, name: labelled(node) || normalize(node.getAttribute("aria-label")), text: safeText(node)};
    if (["dialog", "alertdialog", "form", "region", "article", "group"].includes(kind) ||
        /^(SECTION|ARTICLE|FIELDSET)$/.test(node.tagName) ||
        (node.tagName === "DIV" && Array.from(node.children).some(child => /^H[1-6]$/.test(child.tagName)))) {
      const title = labelled(node) || normalize(node.getAttribute("aria-label")) || heading(node);
      return title ? {role: kind || "group", name: title, text: title} : null;
    }
    return null;
  };
  const identityAttributes = node => Array.from(node.attributes).filter(attribute =>
    /^(id|name|type|role|href|aria-label|aria-labelledby|placeholder|title|for|accept|multiple|data-(.*-)?(id|key|index))$/.test(attribute.name)
  ).map(attribute => [attribute.name, attribute.value]);
  const contextsFor = node => {
    const result = [];
    for (let current = parent(node); current && result.length < 6; current = parent(current)) {
      const info = contextInfo(current);
      if (info) result.push({node: current, ...info});
    }
    return result;
  };
  const fingerprint = node => JSON.stringify([identityAttributes(node), role(node), name(node),
    contextsFor(node).map(context => [identityAttributes(context.node), context.role, context.name, context.text])]);
  const contains = (ancestor, node) => {
    for (let current = node; current; current = parent(current)) if (current === ancestor) return true;
    return false;
  };
  const processMutations = records => {
    for (const mutation of records) {
      if (ignored.has(mutation.target)) continue;
      const changed = [...(mutation.addedNodes || []), ...(mutation.removedNodes || [])];
      if (changed.length && changed.every(node => ignored.has(node))) continue;
      for (const removed of mutation.removedNodes || []) {
        for (const entry of entries.values()) {
          if (contains(removed, entry.node) || entry.contexts.some(context => contains(removed, context))) entry.stale = true;
        }
      }
      let editable = false;
      for (let current = mutation.target.nodeType === 1 ? mutation.target : mutation.target.parentElement; current; current = parent(current)) {
        if (field(current)) { editable = true; break; }
      }
      const attribute = mutation.attributeName || "";
      const recordAttribute = mutation.type === "attributes" && /^(id|data-)/.test(attribute);
      if ((!editable && mutation.type !== "attributes") || recordAttribute) {
        for (const entry of entries.values()) {
          const owner = entry.parent && !/^(BODY|HTML)$/.test(entry.parent.tagName) ? entry.parent : entry.node;
          if (contains(entry.node, mutation.target) || contains(owner, mutation.target) ||
              (recordAttribute && contains(mutation.target, entry.node)) ||
              entry.contexts.some(context => contains(context, mutation.target))) entry.stale = true;
        }
      }
    }
  };
  const watch = root => {
    if (observers.has(root)) return;
    const observer = new MutationObserver(processMutations);
    observer.observe(root, {subtree: true, childList: true, characterData: true, attributes: true});
    observers.set(root, observer);
  };
  const drain = () => { for (const observer of observers.values()) processMutations(observer.takeRecords()); };
  const frameFor = doc => doc === document ? null : Array.from(frames.values()).find(frame => frame.document === doc);
  const frameCurrent = frame => {
    if (!frame || !frame.node.isConnected || frame.node.ownerDocument !== frame.owner) return false;
    try {
      if (frame.node.contentDocument !== frame.document || !frame.document || frame.root !== frame.document.documentElement || !frame.document.defaultView) return false;
      const contexts = contextsFor(frame.node).map(context => context.node);
      if (fingerprint(frame.node) !== frame.fingerprint || contexts.length !== frame.contexts.length ||
          contexts.some((node, i) => node !== frame.contexts[i])) return false;
      if (frame.owner !== document && !frameCurrent(frameFor(frame.owner))) return false;
      return true;
    } catch { return false; }
  };
  const current = entry => {
    drain();
    if (document.documentElement !== documentRoot || !entry || entry.stale || !entry.node.isConnected ||
        entry.node.ownerDocument !== entry.document || parent(entry.node) !== entry.parent) return false;
    if (entry.document !== document && !frameCurrent(frameFor(entry.document))) return false;
    const contexts = contextsFor(entry.node).map(context => context.node);
    return contexts.length === entry.contexts.length && contexts.every((node, i) => node === entry.contexts[i]) &&
      fingerprint(entry.node) === entry.fingerprint;
  };
  const capture = node => {
    const old = entries.get(byNode.get(node));
    if (current(old)) { entries.delete(old.id); entries.set(old.id, old); return old; }
    const id = token();
    const entry = {id, node, parent: parent(node), document: node.ownerDocument, fingerprint: fingerprint(node),
      contexts: contextsFor(node).map(context => context.node), stale: false};
    entries.set(id, entry);
    byNode.set(node, id);
    while (entries.size > MAX_REFERENCES) entries.delete(entries.keys().next().value);
    return entry;
  };
  const xpath = node => {
    const path = [];
    for (let current = node; current && current.nodeType === 1; current = current.parentElement) {
      let index = 1;
      for (let sibling = current.previousElementSibling; sibling; sibling = sibling.previousElementSibling) {
        if (sibling.tagName === current.tagName) index++;
      }
      path.unshift(`${current.localName}[${index}]`);
    }
    return "/" + path.join("/");
  };
  const transformed = node => {
    for (let current = node; current; current = parent(current)) {
      const css = style(current);
      if ((css.transform && css.transform !== "none") || (css.perspective && css.perspective !== "none") ||
          (css.zoom && css.zoom !== "normal" && Number(css.zoom) !== 1) ||
          (css.rotate && css.rotate !== "none") || (css.scale && css.scale !== "none") ||
          (css.translate && css.translate !== "none")) return true;
    }
    return false;
  };
  const clip = (node, rect) => {
    const win = node.ownerDocument.defaultView;
    let left = Math.max(0, rect.left), top = Math.max(0, rect.top);
    let right = Math.min(win.innerWidth, rect.right), bottom = Math.min(win.innerHeight, rect.bottom);
    for (let current = parent(node); current; current = parent(current)) {
      const css = style(current), bounds = current.getBoundingClientRect();
      if (/(hidden|clip|scroll|auto)/.test(css.overflowX)) { left = Math.max(left, bounds.left); right = Math.min(right, bounds.right); }
      if (/(hidden|clip|scroll|auto)/.test(css.overflowY)) { top = Math.max(top, bounds.top); bottom = Math.min(bottom, bounds.bottom); }
    }
    return {left, top, right, bottom};
  };
  const deepHit = (root, x, y) => {
    let hit = root.elementFromPoint(x, y);
    while (hit && hit.shadowRoot && typeof hit.shadowRoot.elementFromPoint === "function") {
      const inner = hit.shadowRoot.elementFromPoint(x, y);
      if (!inner || inner === hit) break;
      hit = inner;
    }
    return hit;
  };
  const geometry = (node, hitTest = false) => {
    if (!painted(node)) return {success: false, code: "hidden"};
    const raw = node.getBoundingClientRect();
    let bounds = clip(node, raw), doc = node.ownerDocument, offsetX = 0, offsetY = 0;
    const chain = [];
    while (doc !== document) {
      const frame = frameFor(doc);
      if (!frameCurrent(frame)) return {success: false, code: "target_changed"};
      const host = frame.node, rect = host.getBoundingClientRect();
      if (transformed(host) || Math.abs(rect.width - host.offsetWidth) > 1 || Math.abs(rect.height - host.offsetHeight) > 1) {
        return {success: false, code: "frame_geometry"};
      }
      if (!painted(host)) return {success: false, code: "hidden"};
      const dx = rect.left + host.clientLeft, dy = rect.top + host.clientTop;
      const outer = clip(host, rect);
      bounds = {left: Math.max(bounds.left + dx, outer.left, dx), top: Math.max(bounds.top + dy, outer.top, dy),
        right: Math.min(bounds.right + dx, outer.right, dx + host.clientWidth),
        bottom: Math.min(bounds.bottom + dy, outer.bottom, dy + host.clientHeight)};
      chain.push({host, dx, dy});
      offsetX += dx; offsetY += dy; doc = host.ownerDocument;
    }
    if (!(bounds.right > bounds.left && bounds.bottom > bounds.top)) return {success: false, code: "hidden"};
    const x = (bounds.left + bounds.right) / 2, y = (bounds.top + bounds.bottom) / 2;
    if (hitTest) {
      let localX = x - offsetX, localY = y - offsetY;
      const hit = deepHit(node.ownerDocument, localX, localY);
      if (!hit || !contains(node, hit)) return {success: false, code: "intercepted"};
      for (const link of chain) {
        localX += link.dx; localY += link.dy;
        if (deepHit(link.host.ownerDocument, localX, localY) !== link.host) return {success: false, code: "intercepted"};
      }
    }
    return {success: true, x, y, rect: [raw.left + offsetX, raw.top + offsetY, raw.width, raw.height],
      bounds: {x: raw.left + offsetX, y: raw.top + offsetY, width: raw.width, height: raw.height}};
  };
  const enabled = node => {
    for (let current = node; current; current = parent(current)) {
      if (current.inert || current.getAttribute("aria-disabled") === "true") return false;
    }
    return !node.disabled && !node.matches(":disabled");
  };
  const focused = node => {
    let active = node.ownerDocument.activeElement;
    while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement;
    if (active !== node && !contains(node, active)) return false;
    let doc = node.ownerDocument;
    while (doc !== document) {
      const frame = frameFor(doc);
      if (!frameCurrent(frame)) return false;
      let ownerActive = frame.owner.activeElement;
      while (ownerActive && ownerActive.shadowRoot && ownerActive.shadowRoot.activeElement) ownerActive = ownerActive.shadowRoot.activeElement;
      if (ownerActive !== frame.node) return false;
      doc = frame.owner;
    }
    return true;
  };
  const kinds = node => {
    const result = [], tag = node.tagName, kind = role(node);
    if ((tag === "INPUT" && node.type !== "hidden") || tag === "TEXTAREA" || tag === "SELECT" || node.isContentEditable ||
        ["textbox", "searchbox", "combobox", "checkbox", "radio", "spinbutton"].includes(kind)) result.push("input");
    if (["button", "link", "checkbox", "radio", "combobox", "switch", "tab", "menuitem", "option"].includes(kind) ||
        node.hasAttribute("onclick") || (node.hasAttribute("tabindex") && node.tabIndex >= 0)) result.push("clickable");
    const css = style(node);
    if ((/(auto|scroll)/.test(css.overflowY) && node.scrollHeight > node.clientHeight + 1) ||
        (/(auto|scroll)/.test(css.overflowX) && node.scrollWidth > node.clientWidth + 1)) result.push("scrollable");
    return result;
  };
  const describe = node => {
    const entry = capture(node), frame = frameFor(node.ownerDocument);
    const contexts = contextsFor(node).map(context => ({role: context.role, name: context.name, text: context.text,
      reference: capture(context.node).id, xpath: xpath(context.node),
      document_frame_id: frame ? frame.id : null, shadow: context.node.getRootNode().nodeType !== 9}));
    const inputType = node.tagName === "INPUT" ? node.type : node.tagName === "SELECT" ? "select" : node.localName;
    const row = {reference: entry.id, xpath: xpath(node), document_frame_id: frame ? frame.id : null,
      shadow: node.getRootNode().nodeType !== 9, tagName: node.localName, type: inputType,
      role: role(node), name: name(node), label: labels(node), placeholder: normalize(node.getAttribute("placeholder")),
      text: safeText(node), contexts, context: contexts.map(context => context.name || context.text).filter(Boolean).join(" > "),
      kinds: kinds(node), disabled: !enabled(node), focused: focused(node), required: node.required === true};
    if (node.tagName === "INPUT" && ["checkbox", "radio"].includes(node.type)) row.checked = node.checked;
    else if (node.hasAttribute("aria-checked")) row.checked = node.getAttribute("aria-checked") === "mixed" ? "mixed" : node.getAttribute("aria-checked") === "true";
    if (node.hasAttribute("aria-expanded")) row.expanded = node.getAttribute("aria-expanded") === "true";
    if (node.tagName === "SUMMARY" && node.parentElement && node.parentElement.tagName === "DETAILS") row.expanded = node.parentElement.open;
    const measured = geometry(node);
    if (measured.success) row.bounds = measured.bounds;
    return row;
  };
  const discover = (frameId = null, text = null) => {
    drain();
    const roots = new Map([[document, null]]), inventory = [], seenFrames = new Set(), liveRoots = new Set();
    let visited = 0, truncated = false;
    const scan = (root, doc, depth) => {
      if (depth > 16) { truncated = true; return; }
      watch(root); liveRoots.add(root);
      for (const node of root.querySelectorAll("*")) {
        if (++visited > 30000) { truncated = true; break; }
        if (node.shadowRoot) scan(node.shadowRoot, doc, depth + 1);
        if (node.tagName !== "IFRAME" && node.tagName !== "FRAME") continue;
        if (inventory.length >= MAX_FRAMES) { truncated = true; continue; }
        let child = null;
        try { child = node.contentDocument; if (child) void child.documentElement; } catch { child = null; }
        let frame = Array.from(frames.values()).find(item => item.node === node && item.document === child && item.owner === doc && item.root === (child && child.documentElement) && item.fingerprint === fingerprint(node) &&
          contextsFor(node).length === item.contexts.length && contextsFor(node).every((context, i) => context.node === item.contexts[i]));
        if (!frame) { frame = {id: token(), node, document: child, owner: doc, root: child && child.documentElement, fingerprint: fingerprint(node), contexts: contextsFor(node).map(context => context.node)}; frames.set(frame.id, frame); }
        seenFrames.add(frame.id);
        const supported = !!child && painted(node) && !transformed(node);
        inventory.push({document_frame_id: frame.id, name: normalize(node.getAttribute("title") || node.getAttribute("name")),
          parent_document_frame_id: (frameFor(doc) || {}).id || null, same_origin: !!child, supported,
          reason: !child ? "cross_origin_or_unavailable" : !painted(node) ? "hidden" : transformed(node) ? "unsupported_transform" : ""});
        if (child) { roots.set(child, frame.id); scan(child, child, depth + 1); }
      }
    };
    scan(document, document, 0);
    for (const [id] of frames) if (!seenFrames.has(id)) frames.delete(id);
    for (const [root, observer] of observers) if (!liveRoots.has(root)) { observer.disconnect(); observers.delete(root); }
    const selected = frameId === null ? document : (frames.get(frameId) || {}).document;
    if (!selected || (frameId !== null && !roots.has(selected))) return {success: false, error: "Document frame is unknown, stale, cross-origin, or unproven. Refresh the frame inventory."};
    if (frameId !== null && !inventory.find(frame => frame.document_frame_id === frameId && frame.supported)) {
      return {success: false, error: "Document frame is hidden or has unsupported transformed geometry."};
    }
    let collected = 0;
    const rows = [], needle = text === null ? null : normalize(text, 10000).toLocaleLowerCase();
    const collect = root => {
      for (const node of root.querySelectorAll("*")) {
        if (++collected > 30000 || rows.length >= MAX_ROWS) { truncated = true; break; }
        if (node.shadowRoot) collect(node.shadowRoot);
        if (!painted(node) || !geometry(node).success) continue;
        const actionable = kinds(node).length > 0 || ["alert", "status", "dialog", "alertdialog"].includes(role(node));
        if (needle !== null) {
          if (node.tagName === "INPUT" && node.type === "password") continue;
          const textContent = safeText(node);
          if (!textContent.toLocaleLowerCase().includes(needle)) continue;
          if (Array.from(node.children).some(child => safeText(child).toLocaleLowerCase().includes(needle))) continue;
        } else if (!actionable) continue;
        rows.push(describe(node));
      }
    };
    collect(selected);
    for (const [id, entry] of entries) if (!entry.node.isConnected || (entry.document !== document && !frameCurrent(frameFor(entry.document)))) entries.delete(id);
    const retainedRows = rows.filter(row => entries.has(row.reference) && row.contexts.every(context => entries.has(context.reference)));
    truncated = truncated || retainedRows.length !== rows.length;
    return {success: true, rows: retainedRows, frames: inventory, truncated, document_frame_id: frameId, document_generation: generation};
  };
  const store = {document, root: documentRoot, ignore: node => ignored.add(node), parent, painted, safeText, focused, geometry, enabled, discover,
    resolve: id => { const entry = entries.get(id); return current(entry) ? entry.node : null; },
    valid: (id, node) => { const entry = entries.get(id); return !!entry && entry.node === node && current(entry); },
    check: id => { const node = store.resolve(id); return node ? {success: true, row: describe(node)} : {success: false, code: "target_changed"}; },
    clear: () => { entries.clear(); frames.clear(); for (const observer of observers.values()) observer.disconnect(); observers.clear(); }};
  globalThis.__agentcrewSemanticDOM = store;
  return store;
}

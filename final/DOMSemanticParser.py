import logging
from typing import List, Dict, Any, Optional

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# -------------------------------
# DOM Walker (your script)
# -------------------------------
_DOM_WALKER = r'''(() => {
  const noise = new Set(['script','style','meta','link','noscript']);

  function keepAttr(name) {
    if (name.startsWith('data-') || name.startsWith('aria-')) return true;
    const keep = ['id','class','name','role','title','placeholder','alt','type','src','srcdoc','aria-label','href','value'];
    return keep.includes(name);
  }

  function getAttrs(el) {
    const out = {};
    if (!el.getAttribute) return out;
    for (let i = 0; i < el.attributes.length; i++) {
      const at = el.attributes[i];
      if (!at || !at.name) continue;
      if (!at.value) continue;
      if (keepAttr(at.name)) out[at.name] = at.value;
    }
    return out;
  }

  function getFormAttrs(el) {
    const formAttrs = {};
    if (el.type) formAttrs.type = el.type;
    if (el.name) formAttrs.name = el.name;
    if (el.value) formAttrs.value = el.value;
    if (el.href) formAttrs.href = el.href;
    if (el.src) formAttrs.src = el.src;
    return formAttrs;
  }

  function getText(el) {
    try {
      const aria = el.getAttribute ? el.getAttribute('aria-label') : null;
      if (aria && aria.trim()) return aria.trim();
      const alt = el.getAttribute ? el.getAttribute('alt') : null; if (alt && alt.trim()) return alt.trim();
      const title = el.getAttribute ? el.getAttribute('title') : null; if (title && title.trim()) return title.trim();
      const placeholder = el.getAttribute ? el.getAttribute('placeholder') : null; if (placeholder && placeholder.trim()) return placeholder.trim();
    } catch(e) {}
    const t = (el.innerText || el.textContent || '').trim();
    if (!t) return '';
    return t.length <= 200 ? t : t.slice(0,200) + '…';
  }

  function computeCssPath(el) {
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1) {
      let seg = cur.tagName.toLowerCase();
      if (cur.id) seg += '#' + cur.id;
      else if (cur.className) {
        const cls = ('' + cur.className).split(' ').filter(Boolean)[0];
        if (cls) seg += '.' + cls;
      }
      parts.unshift(seg);
      cur = cur.parentElement;
    }
    return parts.join(' > ');
  }

  function rectSafe(el) {
    try { const r = el.getBoundingClientRect(); return {x: r.x, y: r.y, width: r.width, height: r.height}; } catch(e) { return null; }
  }

  function getState(el) {
    const state = {};
    if (el.disabled !== undefined) state.disabled = el.disabled;
    if (el.checked !== undefined) state.checked = el.checked;
    if (el.selected !== undefined) state.selected = el.selected;
    if (el.tabIndex !== undefined) state.tabindex = el.tabIndex;
    const style = getComputedStyle(el);
    state.display = style.display;
    state.visibility = style.visibility;
    return state;
  }

  function getStyle(el) {
    const style = getComputedStyle(el);
    return {
      color: style.color,
      backgroundColor: style.backgroundColor,
      fontSize: style.fontSize,
      fontWeight: style.fontWeight,
      display: style.display,
      visibility: style.visibility
    };
  }

  function shortXPath(n) {
    const parts = [];
    let cur = n;
    while (cur && cur.nodeType === 1) {
      let t = cur.tagName.toLowerCase();
      let idx = 1; 
      let sib = cur.previousElementSibling;
      while (sib) { if (sib.tagName && sib.tagName.toLowerCase() === t) idx++; sib = sib.previousElementSibling; }
      parts.unshift(t + '[' + idx + ']');
      cur = cur.parentElement;
    }
    return '/' + parts.join('/');
  }

  function getHierarchyInfo(node, depth = 0) {
    const siblings = Array.from(node.parentElement?.children || []);
    const index = siblings.filter(n => n.tagName === node.tagName).indexOf(node);
    return { depth, siblingIndex: index, isShadow: !!node.getRootNode?.()?.host };
  }

  const out = [];
  let counter = 0;

  function walk(node, parentXpath) {
    if (!node || node.nodeType !== 1) return;
    const tag = node.tagName.toLowerCase();
    if (noise.has(tag)) return;

    const xpath = shortXPath(node);
    const attrs = getAttrs(node);
    const formAttrs = getFormAttrs(node);
    const text = getText(node);
    const rect = rectSafe(node);
    const path = computeCssPath(node);
    const visible = rect ? (rect.width > 0 && rect.height > 0) : true;
    const local_id = 'n' + (counter++).toString();
    const state = getState(node);
    const style = getStyle(node);
    const hierarchy = getHierarchyInfo(node, parentXpath ? parentXpath.split('/').length : 0);

    out.push({ xpath, parent_xpath: parentXpath, tag, text, attrs, formAttrs, rect, visible, path, local_id, state, style, hierarchy });

    for (let i = 0; i < node.children.length; i++) walk(node.children[i], xpath);

    if (node.shadowRoot) {
      for (let i = 0; i < node.shadowRoot.children.length; i++) walk(node.shadowRoot.children[i], xpath + '::shadow');
    }
  }

  walk(document.documentElement, null);
  return out;
})();'''


# -------------------------------
# DOMSemanticParser
# -------------------------------
class DOMSemanticParser:
    """
    Produces a parsed structure like:
    {
      "main": {
         "frameId": "frame-0",
         "frameName": null,
         "frameUrl": "https://...",
         "frameChain": [],            # root => []
         "isFrame": false,
         "playwrightTarget": { type: "page", selector: null },
         "children": [
            {
              "local_id": "n0",
              "tag": "div",
              "xpath": "/html[1]/body[1]/div[1]",
              "frameId": "frame-0",
              "frameChain": [],
              ...
            },
            {
              "type": "iframe",
              "frameId": "frame-1",
              "frameChain": ["frame-1"],
              "children": [ ... nodes of that iframe ... ]
            }
         ]
      }
    }
    """

    def __init__(self, max_nodes: int = 5000, verbose: bool = True):
        self.max_nodes = max_nodes
        self.verbose = verbose
        self._frame_counter = 0

    def _progress(self, msg: str):
        if self.verbose:
            logger.info(msg)

    def _make_canonical_frame_id(self) -> str:
        cid = f"frame-{self._frame_counter}"
        self._frame_counter += 1
        return cid

    async def run_full_sequence(self, url: str) -> Dict[str, Any]:
        out = await self.parse_url(url)
        return out

    async def parse_url(self, url: str) -> Dict[str, Any]:
        from playwright.async_api import async_playwright

        self._progress(f"Launching browser for: {url}")
        p = await async_playwright().start()
        browser = await p.chromium.launch(headless=False)
        try:
            page = await browser.new_page()
            await page.goto(url, wait_until="networkidle")
            await page.pause()
            root = await self.parse_page(page)
            return {"main": root}
        finally:
            await browser.close()
            await p.stop()

    async def parse_page(self, page) -> Dict[str, Any]:
        root_frames = [f for f in page.frames if f.parent_frame is None]
        if not root_frames:
            return {}
        root_frame = root_frames[0]
        root_obj = await self.parse_frame_recursive(root_frame, parent_chain=[])
        return root_obj

    async def parse_frame_recursive(self, frame, parent_chain: List[str]) -> Dict[str, Any]:
        # Assign canonical frame id
        if not hasattr(frame, "_canonical_id"):
            frame._canonical_id = self._make_canonical_frame_id()
        canonical_id = frame._canonical_id

        # frameChain for nodes inside this frame:
        # - root frame => []
        # - nested frame => parent_chain + [canonical_id]
        if frame.parent_frame is None:
            frame_chain = []           # root: no frame chain
        else:
            frame_chain = list(parent_chain) + [canonical_id]

        human_id = frame.name or frame.url or canonical_id
        self._progress(f"Parsing frame: {human_id} ({canonical_id}), chain={frame_chain}")

        # Get flat list of nodes from DOM walker
        raw_nodes = await self.fetch_raw_dom(frame, canonical_id, frame_chain)
        if not isinstance(raw_nodes, list):
            raw_nodes = []

        # Optional trimming
        if self.max_nodes and len(raw_nodes) > self.max_nodes:
            self._progress(f"Trimming nodes {len(raw_nodes)} → {self.max_nodes}")
            raw_nodes = raw_nodes[: self.max_nodes]

        # Ensure identity priority and attach frameChain list
        nodes_out: List[Dict[str, Any]] = []
        for n in raw_nodes:
            if not isinstance(n, Dict):
                continue
            # identity priority: local_id → frameId → xpath
            local_id = n.get("local_id")
            xpath = n.get("xpath")
            # we attach canonical frameId separately; do not override local_id
            n["id"] = local_id or canonical_id or xpath
            n["frameId"] = canonical_id
            n["frameChain"] = list(frame_chain)
            nodes_out.append(n)

        entry: Dict[str, Any] = {
            "frameId": canonical_id,
            "frameName": frame.name,
            "frameUrl": frame.url,
            "frameChain": list(frame_chain),
            "isFrame": frame.parent_frame is not None,
            "playwrightTarget": {
                "type": "page" if frame.parent_frame is None else "frame",
                "selector": frame.name or frame.url or canonical_id,
            },
            "children": nodes_out,
        }

        # Collect child frames and embed them as iframe nodes in children
        try:
            child_frames = list(frame.child_frames or [])
        except Exception:
            child_frames = []

        for cf in child_frames:
            try:
                if cf.is_detached():
                    continue
            except Exception:
                pass

            sub = await self.parse_frame_recursive(cf, parent_chain=frame_chain)
            iframe_node = {
                "id": sub["frameId"],       # frame-level node id
                "type": "iframe",
                "frameId": sub["frameId"],
                "frameName": sub.get("frameName"),
                "frameUrl": sub.get("frameUrl"),
                "frameChain": sub.get("frameChain", []),
                "playwrightTarget": sub.get("playwrightTarget"),
                "children": sub.get("children", []),
            }
            entry["children"].append(iframe_node)

        return entry

    async def fetch_raw_dom(
        self,
        frame,
        canonical_id: str,
        frame_chain: List[str],
    ) -> Optional[List[Dict[str, Any]]]:
        try:
            self._progress("Executing DOM_WALKER…")
            raw = await frame.evaluate(_DOM_WALKER)
            if not raw:
                return []
            # annotate each node with frame info and chain (frameChain as list[str])
            annotated: List[Dict[str, Any]] = []
            for n in raw:
                if not isinstance(n, Dict):
                    continue
                n["frameId"] = canonical_id
                n["frameChain"] = list(frame_chain)
                annotated.append(n)
            return annotated
        except Exception as e:
            logger.error(f"DOM walker failed: {e}")
            return []



from KnowledgeGraph import KnowledgeGraph
from typing import Dict, Any, List, Optional


class EmbeddingEngine:
    def __init__(self, kg: KnowledgeGraph, model_name: str = 'sentence-transformers/stsb-roberta-large'):
        from sentence_transformers import SentenceTransformer
        import faiss
        self.kg = kg
        self.model = SentenceTransformer(model_name)
        self.faiss = faiss
        self.index = None
        self.texts = []
        self.nid_order = []

    def compute_hash(self, text: str) -> str:
        import hashlib
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def load_cache(self, cache_path='embedding_cache.json'):
        import json, os
        if os.path.exists(cache_path):
            with open(cache_path,'r') as f:
                self.cache = json.load(f)
        else:
            self.cache = {}

    def save_cache(self, cache_path='embedding_cache.json'):
        import json
        with open(cache_path,'w') as f:
            json.dump(self.cache,f,indent=2)

    def build_node_text(self, meta: Dict[str, Any]) -> str:
        # Core fields
        tag = meta.get('tag', '')
        text = meta.get('text', '').strip()
        attrs = meta.get('attrs', {}) or {}

        # Frame awareness
        frame_chain = meta.get("frameChain", "") or ""

        # Visibility + shape
        rect = meta.get('rect', {}) or {}
        is_visible = rect.get('width', 0) > 0 and rect.get('height', 0) > 0

        # Relations (if stored in KG)
        parent = meta.get('parent_xpath', '')
        xpath = meta.get('xpath', '')
        path = meta.get('path', '')

        # Semantic flags
        is_clickable = (
            tag in ['button', 'a'] or
            attrs.get('role') == 'button' or
            'onclick' in str(attrs).lower()
        )
        is_input = tag in ['input', 'textarea', 'select']

        # Build semantic text input for embedding
        parts = [
            f"TAG={tag}",
            f"TEXT={text}",
            f"ATTRS={attrs}",
            f"FRAMECHAIN={frame_chain}",
            f"XPATH={xpath}",
            f"PATH={path}",
            f"PARENT={parent}",
            f"VISIBLE={is_visible}",
            f"IS_CLICKABLE={is_clickable}",
            f"IS_INPUT={is_input}"
        ]
        return ' '.join(str(p) for p in parts)

    def embed_nodes(self, cache_path='embedding_cache.json'):
        import numpy as np
        texts = []
        for nid, meta in self.kg.node_metadata.items():
            text = self.build_node_text(meta)
            texts.append((nid, text))
        corpus = [t[1] for t in texts]
        self.load_cache(cache_path)
        embeddings = []
        for nid, meta in self.kg.node_metadata.items():
            text = self.build_node_text(meta)
            h = self.compute_hash(text)
            if h in self.cache:
                emb = np.array(self.cache[h],dtype='float32')
            else:
                emb = self.model.encode([text],convert_to_numpy=True)[0]
                self.cache[h]=emb.tolist()
            embeddings.append(emb)
            self.nid_order.append(nid)
        self.save_cache(cache_path)
        embeddings = np.vstack(embeddings)
        self.faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        self.index = self.faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        self.nid_order = [t[0] for t in texts]
        return True

    def _heuristic_score(self, meta: Dict[str, Any], query: str) -> float:
        q = query.lower()
        score = 0.0
        if meta.get('text') and q in meta.get('text', '').lower():
            score += 0.5
        if meta.get('attrs') and q in str(meta.get('attrs', '')).lower():
            score += 0.5
        if meta.get('tag') in ['button', 'input', 'a']:
            score += 0.2
        return score

    def search(self, query: str, top_k: int = 5):
        if self.index is None:
            raise RuntimeError('Call embed_nodes() first.')
        q_emb = self.model.encode([query], convert_to_numpy=True)
        self.faiss.normalize_L2(q_emb)
        scores, idxs = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            nid = self.nid_order[idx]
            meta = self.kg.node_metadata.get(nid, {})
            h_score = self._heuristic_score(meta, query)
            final = float(score) * 0.7 + h_score * 0.3
            results.append({'node_id': nid, 'score': final, 'metadata': meta})
        results.sort(key=lambda x: x['score'], reverse=True)
        return results

    def generate_playwright_locator(self, nid: str) -> str:
        meta = self.kg.node_metadata.get(nid, {})
        attrs = meta.get('attrs', {}) or {}
        tag = meta.get('tag', '')
        if 'id' in attrs:
            return f'page.locator("#{attrs["id"]}")'
        if 'name' in attrs:
            return f'page.locator("{tag}[name={attrs["name"]}]")'
        if meta.get('text'):
            return f'page.get_by_text("{meta.get("text")}")'
        return f'page.locator("{tag}")'

    def detect_action_type(self, nid: str) -> str:
        meta = self.kg.node_metadata.get(nid, {})
        tag = meta.get('tag', '')
        if tag in ['button', 'a'] or meta.get('attrs', {}).get('role') == 'button':
            return 'click'
        if tag in ['input', 'textarea']:
            return 'fill'
        return 'unknown'
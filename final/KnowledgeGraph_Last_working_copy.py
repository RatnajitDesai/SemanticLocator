from typing import Dict, List, Any, Optional

# --------------------------------------------
# Node Identity Manager (Normalization Layer)
# --------------------------------------------
class NodeIdentityManager:
    def normalize_node(self, node: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure stable identity:
        1) local_id  (semantic)
        2) frameId   (contextual)
        3) xpath     (fallback only)
        Also ensure frameChain = list[str]
        """
        local_id = node.get("local_id")
        frame_id = node.get("frameId")
        xpath = node.get("xpath")

        node["id"] = local_id or frame_id or xpath or f"node-{id(node)}"

        frame_chain = node.get("frameChain", [])
        if isinstance(frame_chain, str):
            node["frameChain"] = frame_chain.split(" > ")
        elif isinstance(frame_chain, list):
            node["frameChain"] = frame_chain
        else:
            node["frameChain"] = []

        return node


# --------------------------------------------
# Knowledge Graph
# --------------------------------------------
class KnowledgeGraph:
    def __init__(self):
        self.nodes = set()
        self.relations = []              # triples: [from, relation, to]
        self.node_metadata = {}          # node_id → node properties
        self.identity_mgr = NodeIdentityManager()

    def load_parsed_structure(self, parsed_json: Dict[str, Any]):
        # support { "main": { ... } }
        self.parsed = parsed_json.get("main", parsed_json)

    def add_node(self, node_id: str, metadata: Dict[str, Any] = None):
        self.nodes.add(node_id)
        if metadata:
            self.node_metadata[node_id] = metadata

    def add_relation(self, from_id: str, relation: str, to_id: str):
        self.relations.append([from_id, relation, to_id])

    def convert_to_graph(self):
        def traverse(entry, parent_id=None):
            cur_id = entry.get('local_id') or entry.get('frameId') or entry.get('xpath')
            if not cur_id:
                return

            # extract current frame ID
            cur_frame = entry.get('frameId', parent_id) or parent_id
            
            # store full metadata *including frame*
            meta = {k: v for k, v in entry.items() if k != 'children'}
            meta["frameId"] = cur_frame 

            self.add_node(cur_id, meta)

            # relation: only if both nodes share same frame OR nested correctly
            if parent_id:
                parent_meta = self.node_metadata.get(parent_id, {})
                if parent_meta.get("frameId") == cur_frame:
                    self.add_relation(parent_id, 'parent_of', cur_id)
                    self.add_relation(cur_id, 'child_of', parent_id)
            
            # recurse over children
            for c in entry.get('children', []):
                traverse(c, cur_id)

        # handle root list
        root = self.parsed
        if isinstance(root, list):
            for f in root:
                traverse(f)
        else:
            traverse(root)


    def validate_graph(self) -> Dict[str, Any]:
        """
        Validate integrity of Knowledge Graph.
        Returns summary statistics & suspicious cases.
        """
        issues = {
            "nodes_missing_metadata": [],
            "orphan_nodes": [],
            "frames_without_children": [],
            "total_nodes": len(self.nodes),
            "total_relations": len(self.relations)
        }

        # 1) Check nodes missing metadata
        for nid in self.nodes:
            if nid not in self.node_metadata or not self.node_metadata[nid]:
                issues["nodes_missing_metadata"].append(nid)

        # 2) Detect orphan nodes (no parent_of relation)
        child_nodes = {rel[2] for rel in self.relations if rel[1] == "parent_of"}
        for nid in self.nodes:
            if nid not in child_nodes:  # may be root OR missing relation
                # exclude root if ONLY one node exists
                if len(self.nodes) > 1:
                    issues["orphan_nodes"].append(nid)

        # 3) Find frames missing children
        for nid, meta in self.node_metadata.items():
            if meta.get("tag") == "iframe":
                # Find children of this frame
                has_child = any(rel[0] == nid and rel[1] == "parent_of" for rel in self.relations)
                if not has_child:
                    issues["frames_without_children"].append(nid)

        return issues

    def export_json(self, path: str):
        import json
        data = {
            "nodes": list(self.nodes),
            "relations": self.relations,
            "metadata": self.node_metadata
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)




class GraphTraversal:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def get_hierarchy(self, node_id: str) -> List[str]:
        ancestors = []
        current = node_id
        visited = set()
        while current and current not in visited:
            visited.add(current)
            parent = next((rel[0] for rel in self.kg.relations if rel[1] == 'parent_of' and rel[2] == current), None)
            if parent:
                ancestors.append(parent)
                current = parent
            else:
                break
        return list(reversed(ancestors))

    def get_full_node_chain(self, node_id: str) -> List[Dict[str, Any]]:
        chain = []
        hierarchy = self.get_hierarchy(node_id)
        hierarchy.append(node_id)
        for nid in hierarchy:
            meta = self.kg.node_metadata.get(nid, {})
            chain.append({'node_id': nid, 'metadata': meta})
        return chain

    def build_subtree_context(self, top_nodes: List[str]) -> Dict[str, Any]:
        subtree = []
        for nid in top_nodes:
            chain = self.get_full_node_chain(nid)
            subtree.append(chain)
        return {"context_subtrees": subtree}

    def prepare_llm_prompt(self, query: str, top_nodes: List[str]) -> str:
        context = self.build_subtree_context(top_nodes)
        prompt = {
            "query": query,
            "context": context
        }
        import json
        instruction = (
            "You are a QA assistant. Use the provided DOM context and query to generate the best Playwright locator."
            " Return JSON with: locator, justification."
        )
        return instruction + json.dumps(prompt, indent=2)
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg

    def get_hierarchy(self, node_id: str) -> List[str]:
        ancestors = []
        current = node_id
        visited = set()
        while current and current not in visited:
            visited.add(current)
            parent = next((rel[0] for rel in self.kg.relations if rel[1] == 'parent_of' and rel[2] == current), None)
            if parent:
                ancestors.append(parent)
                current = parent
            else:
                break
        return list(reversed(ancestors))
    
    def build_hierarchical_subtree(self, node_id: str) -> Dict[str, Any]:
        """
        Build a DOM-like hierarchical structure from a single top node.
        Includes all ancestors and direct children of each chain node.
        """
        subtree = {}

        # 1. get ancestors + self
        chain = self.get_full_node_chain(node_id)  # ordered list of nodes

        # 2. traverse hierarchy and reconstruct nested dict
        current_level = subtree
        for item in chain:
            nid = item["node_id"]
            meta = self.kg.node_metadata.get(nid, {})
            current_level[nid] = {"meta": meta, "children": {}}
            current_level = current_level[nid]["children"]

        # 3. add *direct children* of final node (if exist in KG)
        final_node = chain[-1]["node_id"]
        for (src, rel, tgt) in self.kg.relations:
            if src == final_node and rel == "parent_of":
                child_meta = self.kg.node_metadata.get(tgt, {})
                current_level[tgt] = {"meta": child_meta, "children": {}}

        return subtree


    def get_full_node_chain(self, node_id: str) -> List[Dict[str, Any]]:
        chain = []
        hierarchy = self.get_hierarchy(node_id)
        hierarchy.append(node_id)
        for nid in hierarchy:
            meta = self.kg.node_metadata.get(nid, {})
            chain.append({'node_id': nid, 'metadata': meta})
        return chain
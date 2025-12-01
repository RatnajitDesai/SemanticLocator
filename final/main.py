from DOMSemanticParser import DOMSemanticParser
import asyncio
import asyncio, json, sys
from KnowledgeGraph import GraphTraversal, KnowledgeGraph
from EmbeddingEngine import EmbeddingEngine

async def main():
 ############### Parse the DOM ###############

    # parser = DOMSemanticParser(max_nodes=20000, verbose=True)
    # tree = await parser.run_full_sequence("https://markets-uat.jpmorgan.com")
    # with open("semantic_tree_markets.json", "w", encoding="utf-8") as f:
    #     json.dump(tree, f, indent=2)

    ############### Build Knowledge Graph ###############
    with open("semantic_tree_markets.json", "r", encoding="utf-8") as f:
        parsed_json = json.load(f)
    kg = KnowledgeGraph()
    kg.load_parsed_structure(parsed_json["main"])
    kg.convert_to_graph()
    kg.export_json("semantic_tree_kg_nodes_markets.json")
    issues = kg.validate_graph()
    with open("semantic_tree_kg_issues_markets.json", "w", encoding="utf-8") as f:
        json.dump(issues, f, indent=2)


    # Initialize embedding engine
    engine = EmbeddingEngine(kg)

    # Step 1 — Embed all nodes
    engine.embed_nodes()
    query = "Click on tab next to Sales & Trading"
    # Step 2 — Semantic search!
    results = engine.search(query=query, top_k=5)

    print("Top search results:")
    for res in results:
        print(f"Node ID: {res['node_id']}, Score: {res['score']:.4f}, Metadata: {res['metadata']}")


    traverser = GraphTraversal(kg)
    for r in results:
        nid = r["node_id"]
        locator = engine.generate_playwright_locator(nid)
        action = engine.detect_action_type(nid)
        print(nid, action, locator)
        chain = traverser.get_full_node_chain(nid)
        with open(f"semantic_tree_kg_node_chain_{nid}.json", "w", encoding="utf-8") as f:
            json.dump(chain, f, indent=2)

    top_nodes = [r["node_id"] for r in results]

    # subtrees = []
    # for nid in top_nodes:
    #     subtrees.append(traverser.build_hierarchical_subtree(nid))
    # with open("subtree.json", "w", encoding="utf-8") as f:
    #     json.dump(subtrees, f, indent=2)

    # prompt = traverser.prepare_llm_prompt("Click on Research button", top_nodes)



    # print(prompt)   # ← Send this directly to ChatGPT / API
    # with open("llm_prompt.json", "w", encoding="utf-8") as f:
    #     json.dump(prompt, f, indent=2)

    prompt_context = traverser.build_subtree_context(top_nodes, query, engine)
    with open("llm_prompt_context.json", "w", encoding="utf-8") as f:
        json.dump(prompt_context, f, indent=2)

    


asyncio.run(main())


#  await page.get_by_role("region", name="Hero block on homepage").locator("iframe[title=\"Markets login\"]").content_frame.get_by_role("textbox", name="Email or Username").click()
#     await page.get_by_role("region", name="Hero block on homepage").locator("iframe[title=\"Markets login\"]").content_frame.get_by_role("textbox", name="Email or Username").click()
#     await page.get_by_role("region", name="Hero block on homepage").locator("iframe[title=\"Markets login\"]").content_frame.get_by_role("textbox", name="Email or Username").fill("jumcp834")
#     await page.get_by_role("region", name="Hero block on homepage").locator("iframe[title=\"Markets login\"]").content_frame.get_by_role("button", name="LOGIN Continue").click()
#     await page.goto("https://nwas-uat.jpmorgan.com/sso/redirectLoginUser?URI=https%3a%2f%2fmarkets-uat.jpmorgan.com%2f&msg=+&securityLevel=0&xroute=nadc&cookieMode=true&app=1716477&ref=1716476&cs=le%2f1c8Hn7X1ot5JS7m3EJjHBAsA%3d&xroute=nadc&URI=https://markets-uat.jpmorgan.com/&loginHost=https://nwas-uat.jpmorgan.com/sso/redirectLoginUser&eventType=PRELOGIN")
#     await page.get_by_role("textbox", name="Password").click()
#     await page.get_by_role("textbox", name="Password").fill("Container@346")
#     await page.get_by_role("textbox", name="Password").press("Enter")
#     await page.get_by_test_id("button-cta").click()
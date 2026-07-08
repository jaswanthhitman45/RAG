"""Simple retrieval recall eval for the telecom RAG chatbot."""

from retriever import search_collections


TEST_CASES = [
    ("My mobile internet stopped working after switching to 4G", "TK-001"),
    ("My calls and data keep dropping several times per day", "TK-002"),
    ("The app still shows the old data balance after I bought a 5 GB add-on", "TK-003"),
    ("I was charged for roaming in Spain even though I had a bundle", "TK-004"),
    ("My Android update made the SIM say not provisioned", "TK-005"),
    ("I got charged twice for my monthly plan on the same date", "TK-006"),
    ("Incoming calls go straight to voicemail with full signal", "TK-007"),
    ("My 4G speeds are below 1 Mbps in the city centre", "TK-008"),
    ("My iPhone eSIM QR code keeps failing during activation", "TK-009"),
    ("The PDF bill download button spins forever", "TK-010"),
]


def run_eval() -> None:
    hits = 0
    for query, expected_ticket_id in TEST_CASES:
        results = search_collections(query)
        top_three_ticket_ids = [
            item.document.metadata.get("ticket_id")
            for item in results[:3]
            if item.document.metadata.get("source") == "ticket"
        ]
        hit = expected_ticket_id in top_three_ticket_ids
        hits += int(hit)
        print(
            f"query={query!r}\n"
            f"expected={expected_ticket_id} top3_tickets={top_three_ticket_ids} hit={hit}\n"
            "---"
        )

    total = len(TEST_CASES)
    print(f"Top-3 recall: {hits}/{total} = {hits / total:.2%}")


if __name__ == "__main__":
    run_eval()
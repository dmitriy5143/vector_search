import requests
import json

BASE_URL = "http://localhost:8004"

test_cases = [
    ("Qdrant векторная база", "прямое соответствие"),
    ("семантический поиск по документам", "семантический запрос"),
    ("как работает гибридный поиск", "вопрос"),
    ("пример запроса с формулировками", "конкретный пример из данных"),
]

def test_query(query, description):
    print(f"\n{'='*60}")
    print(f"Запрос: '{query}' ({description})")
    print('='*60)
    
    # Без реранкера
    response1 = requests.post(f"{BASE_URL}/search", json={
        "query": query,
        "top_k": 3,
        "use_reranker": False
    })
    
    # С реранкером
    response2 = requests.post(f"{BASE_URL}/search", json={
        "query": query,
        "top_k": 3,
        "use_reranker": True,
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
    })
    
    results1 = response1.json()["results"]
    results2 = response2.json()["results"]
    
    print("Без реранкера:")
    for i, r in enumerate(results1, 1):
        print(f"  {i}. [{r['score']:.4f}] {r['text'][:80]}...")
    
    print("\nС реранкером:")
    for i, r in enumerate(results2, 1):
        rerank_score = r['metadata'].get('rerank_score', 'N/A') if r.get('metadata') else 'N/A'
        print(f"  {i}. [rerank: {rerank_score}] {r['text'][:80]}...")
    
    # Проверяем, изменился ли порядок
    texts1 = [r['text'] for r in results1]
    texts2 = [r['text'] for r in results2]
    
    if texts1 != texts2:
        print("\n⚠️  Реранкер изменил порядок результатов!")
    else:
        print("\n✓ Порядок результатов не изменился")

if __name__ == "__main__":
    print("Тестирование реранкера\n")
    
    for query, description in test_cases:
        test_query(query, description)
    
    print("\n" + "="*60)
    print("Тестирование завершено!")
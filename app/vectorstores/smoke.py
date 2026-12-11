import os


def smoke_current_backend():
    from app.vectorstores.factory import get_vector_store
    store = get_vector_store()
    store.upsert(
        ids=["smoke-vector-store"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["offline local vector store smoke"],
        metadatas=[{"source_file":"smoke.txt","page":1,"domain":"general"}],
    )
    results = store.search([1.0, 0.0, 0.0], top_k=1)
    store.delete(["smoke-vector-store"])
    return {"backend": store.backend, "result_count": len(results), "health": store.health()}

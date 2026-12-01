"""Limit the original Reader to exact delivered passages."""
from collections import defaultdict
from types import SimpleNamespace


def scoped_corpus(engine, delivered):
    from ._legacy.retrieval import RetrievalDiagnostics, RetrievalResult, V3Retriever
    from ._legacy.schema import RetrievedEvidence

    refs = {}
    chunks = {}
    for row in delivered:
        cid = row["chunk_id"]
        chunk = engine.chunk_by_id[cid]
        title = engine.document_by_id[chunk.document_id].title
        if cid in chunks or row["ref"] in refs.values() or (chunk.text, title) != (row["text"], row["title"]):
            raise ValueError("Reader passage differs from the original delivered chunk")
        chunks[cid] = chunk
        refs[f"evidence:{cid}"] = row["ref"]
    documents = {chunk.document_id: engine.document_by_id[chunk.document_id] for chunk in chunks.values()}
    relations = [rel for rel in engine.relations if rel.evidence.chunk_id in chunks
                 and rel.evidence.quote in chunks[rel.evidence.chunk_id].text]
    ids_by_chunk = defaultdict(list)
    for rel in relations:
        ids_by_chunk[rel.evidence.chunk_id].append(rel.id)
    evidence = [
        RetrievedEvidence(evidence_id=f"evidence:{cid}", document_id=chunk.document_id,
                          chunk_id=cid, title=documents[chunk.document_id].title, text=chunk.text,
                          relation_ids=ids_by_chunk[cid])
        for cid, chunk in chunks.items()
    ]
    scope = SimpleNamespace(
        documents=list(documents.values()), document_by_id=documents, chunks=list(chunks.values()), chunk_by_id=chunks,
        mentions=[m for m in engine.mentions if m.chunk_id in chunks], relations=relations,
        relation_by_id={rel.id: rel for rel in relations}, relation_ids_by_chunk=ids_by_chunk,
        retrieve=lambda _question, top_k: RetrievalResult(evidence[:top_k], RetrievalDiagnostics(route="delivered")),
    )
    V3Retriever._build_plan_surfaces(scope)
    return scope, evidence, refs


def scoped_answer(engine, question, delivered, wire):
    from ._legacy.answer import answer_question
    from ._legacy.reader import AnswerReader

    scope, _, refs = scoped_corpus(engine, delivered)
    answer = answer_question(question, scope, AnswerReader(wire), bridge_max_added=0,
                             max_repair_rounds=0, max_reader_repairs=0)
    info = answer.diagnostics
    if not set(answer.evidence_ids) <= refs.keys():
        raise ValueError("Reader used an undelivered passage")
    citations = [{"ref": refs[c.evidence_id], "quote": c.quote} for c in answer.citations]
    return {
        "status": answer.status,
        "answer": answer.answer,
        "citations": citations,
        "verification": answer.verification.model_dump(mode="json"),
        "reader_status": info.get("reader_status"),
        "reader_error": info.get("reader_error"),
        "typed_shortcut": info.get("typed_shortcut", False),
    }

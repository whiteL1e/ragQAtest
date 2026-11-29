import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from app.db.database import build_engine
from app.db.models import Base, Chunk, Document
from app.ingest.pipeline import IngestionPipeline


@pytest.fixture
def session(tmp_path):
    engine = build_engine(str(tmp_path / "ingest.db"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as db:
        yield db


def doc_count(session) -> int:
    return int(session.scalar(select(func.count()).select_from(Document)) or 0)


def test_ingest_markdown(session, sample_files):
    report = IngestionPipeline(session).ingest_file(sample_files["md"])
    assert report.status == "indexed"
    assert report.chunk_count > 0
    doc = session.get(Document, report.doc_id)
    assert doc is not None
    assert doc.status == "indexed"
    assert doc.file_type == "md"
    chunks = list(session.scalars(select(Chunk).where(Chunk.doc_id == report.doc_id)))
    assert len(chunks) == report.chunk_count
    assert all(chunk.source_file == "sample.md" for chunk in chunks)
    assert any(chunk.heading_path for chunk in chunks)


def test_duplicate_file_skipped(session, sample_files):
    pipeline = IngestionPipeline(session)
    first = pipeline.ingest_file(sample_files["md"])
    second = pipeline.ingest_file(sample_files["md"])
    assert first.status == "indexed"
    assert second.status == "duplicate"
    assert second.doc_id == first.doc_id
    assert doc_count(session) == 1


def test_replace_document(session, sample_files):
    pipeline = IngestionPipeline(session)
    first = pipeline.ingest_file(sample_files["md"])
    replacement = pipeline.ingest_file(sample_files["txt"], replace_doc_id=first.doc_id)
    assert replacement.status == "indexed"
    assert replacement.doc_id != first.doc_id
    assert session.get(Document, first.doc_id) is None
    assert doc_count(session) == 1


def test_corrupt_pdf_leaves_no_residue(session, tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4 broken")
    report = IngestionPipeline(session).ingest_file(broken)
    assert report.status == "failed"
    assert report.error
    assert doc_count(session) == 0


def test_pdf_metadata(session, sample_pdf):
    report = IngestionPipeline(session).ingest_file(sample_pdf)
    assert report.status == "indexed"
    chunks = list(session.scalars(select(Chunk).where(Chunk.doc_id == report.doc_id)))
    assert {chunk.page_no for chunk in chunks} == {1, 2, 3}
    assert all(chunk.line_start is None for chunk in chunks)

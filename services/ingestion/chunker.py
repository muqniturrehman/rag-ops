from tokenizers import Tokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter

_tok = Tokenizer.from_file("/models/tokenizer.json")   # same tokenizer as the embedding model

def n_tokens(text: str) -> int:
    return len(_tok.encode(text, add_special_tokens=False).ids)

def chunk_blocks(blocks: list[dict], size: int, overlap: int) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              length_function=n_tokens)
    chunks = []
    for b in blocks:
        for piece in splitter.split_text(b["text"]):
            if len(piece.strip()) > 30:          # drop tiny fragments
                chunks.append({**b, "text": piece})
    for i, c in enumerate(chunks):
        c["chunk_index"] = i
    return chunks
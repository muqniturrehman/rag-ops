import os, sys
from qdrant_client import QdrantClient, models

name = sys.argv[1] if len(sys.argv) > 1 else os.environ["QDRANT_COLLECTION"]
client = QdrantClient(url=os.environ["QDRANT_URL"], timeout=60, check_compatibility=False)

if not client.collection_exists(name):
    client.create_collection(
        collection_name=name,
        vectors_config=models.VectorParams(size=int(os.environ["EMBEDDING_DIM"]),
                                           distance=models.Distance.COSINE),
        shard_number=3,            # spread over the 3 nodes
        replication_factor=2,      # each shard stored on 2 nodes
        timeout=60,
    )
for field in ["doc_id", "policy_type", "file_name"]:
    try:
        client.create_payload_index(name, field_name=field,
                                    field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
    except Exception as e:
        print("index", field, "->", e)
print(client.get_collection(name))
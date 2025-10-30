from enum import StrEnum

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import EmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: EmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )


    def process_text_file(self, file_name: str, chunk_size: int, overlap: int,
                          dimensions: int, truncate_table: bool = True):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")

        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            # Truncate table if needed
            if truncate_table:
                cursor.execute("TRUNCATE TABLE vectors;")
                conn.commit()
                print("Table vectors was truncated")

            # Read file content
            with open(file_name, 'r', encoding='utf-8') as file:
                text_content = file.read()
            print(f"Read {len(text_content)} characters from file")

            # Split text into chunks
            chunks = chunk_text(text_content, chunk_size, overlap)
            print(f"Created {len(chunks)} chunks")

            # Generate embeddings for each chunk
            embeddings = self.embeddings_client.get_embeddings(chunks, dimensions)
            print(f"Total embeddings: {len(embeddings)}")

            for i in range(len(chunks)):
                vector_string = f"[{','.join(map(str, embeddings[i]))}]"
                cursor.execute(
                    "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector)",
                    (file_name, chunks[i], vector_string))
            conn.commit()
            print(f"Successfully processed and saved {len(chunks)} chunks")
            print(f"Stored chunk from document: {file_name}")

        except Exception as e:
            conn.rollback()
            print(f"✗ Error processing file: {e}")
            raise
        finally:
            cursor.close()
            conn.close()


    def search(
            self,
            search_mode: SearchMode,
            user_request: str,
            top_k: int,
            score_threshold: float,
            dimensions: int
    ) -> list[str]:

        # Generate embedding for user request
        embedding = self.embeddings_client.get_embeddings(
            user_request,
            dimensions
        )[0]
        print(f"Generated embedding for query: '{user_request}'")

        vector_string = f"[{','.join(map(str, embedding))}]"
        print(f"Vector string created with {len(embedding)} dimensions")

        if search_mode == SearchMode.COSINE_DISTANCE:
            max_distance = 1.0 - score_threshold
        else:
            max_distance = float('inf') if score_threshold == 0 else (1.0 / score_threshold) - 1.0

        retrieved_chunks = []
        with self._get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:

                query = self._get_search_query(search_mode)

                cursor.execute(query, (vector_string, vector_string, max_distance, top_k))

                results = cursor.fetchall()
                print(f"Found {len(results)} results")

                for row in results:
                    if search_mode == SearchMode.COSINE_DISTANCE:
                        similarity = 1.0 - row['distance']
                    else:
                        similarity = 1.0 / (1.0 + row['distance'])

                    print(f"---Similarity score: {similarity:.2f}---")
                    print(f"Data: {row['text']}\n")
                    retrieved_chunks.append(row['text'])

        return retrieved_chunks

    def _get_search_query(self, search_mode: SearchMode) -> str:
        return """SELECT text, embedding {mode} %s::vector AS distance
                  FROM vectors
                  WHERE embedding {mode} %s::vector <= %s
                  ORDER BY distance
                  LIMIT %s
                """.format(mode='<->' if search_mode == SearchMode.EUCLIDIAN_DISTANCE else '<=>')

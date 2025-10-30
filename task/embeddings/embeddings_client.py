import json

import requests

#TODO:
# ---
# https://platform.openai.com/docs/api-reference/embeddings
# ---
# Implement EmbeddingsClient:
# - constructor should apply model name and api key
# - endpoint is https://api.openai.com/v1/embeddings
# - create method `get_embeddings` that will generate embeddings for input list (don't forget about dimensions)
#   with Embedding model and return back a dict with indexed embeddings (key is index from input list and value vector list)

class EmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, model_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = 'https://api.openai.com/v1/embeddings'
        self._api_key = "Bearer " + api_key
        self._model_name = model_name

    def get_embeddings(self, inputs: str | list[str],
                       dimensions: int, print_response: bool = False
                       ) -> dict[int, list[float]]:
        print(f"Searching similarities for `{inputs}` \nAnd such dimensions: {dimensions}\n📋Results:\n")

        headers = {
            "Authorization": self._api_key,
            "Content-Type": "application/json"
        }

        request_data = {
            "input": inputs,
            "dimensions": dimensions,
            "model": self._model_name
        }

        response = requests.post(url=self._endpoint, headers=headers, json=request_data, timeout=60)

        if response.status_code == 200:
            response_json = response.json()
            data = response_json.get("data", [])

            if print_response:
                print("\n" + "=" * 50 + " RESPONSE " + "=" * 50)
                print(json.dumps(response_json, indent=2))
                print("=" * 108)
            return self._from_data(data)
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    def _from_data(self, data: list[dict]) -> dict[int, list[float]]:
        return {embedding_obj['index']: embedding_obj['embedding'] for embedding_obj in data}


# Hint:
# Request:
# curl https://api.openai.com/v1/embeddings \
#   -H "Content-Type: application/json" \
#   -H "Authorization: Bearer $OPENAI_API_KEY" \
#   -d '{
#     "input": "Your text string goes here",
#     "model": "text-embedding-3-small",
#     "dimensions": 384
#   }'
#
#  Response JSON:
#  {
#     "data": [
#         {
#             "embedding": [
#                 0.19686688482761383,
#                 ...
#             ],
#             "index": 0,
#             "object": "embedding"
#         }
#     ],
#     ...
#  }


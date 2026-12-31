"""Exercise the long-text fallback with the HY4 Fastokens post-processor."""

import hashlib
import json

from sglang.srt.entrypoints.openai.parallel_prompt_encode import parallel_prompt_encode
from sglang.srt.hf_transformers.tokenizer import get_tokenizer


def main():
    tokenizer = get_tokenizer("/model", tokenizer_backend="fastokens", trust_remote_code=True)
    assert not callable(getattr(tokenizer._tokenizer.post_processor, "num_special_tokens_to_add", None))
    text = "The warehouse inventory lists crates, pallets, shelves and cartons.\n" * 13120
    assert len(text) > 32768
    results = []
    for specials in (False, True):
        reference = tokenizer.encode(text, add_special_tokens=specials)
        actual = parallel_prompt_encode(tokenizer, text, {"add_special_tokens": specials})
        assert actual == reference and len(actual) >= 196608
        results.append(
            dict(
                add_special_tokens=specials,
                tokens=len(actual),
                ids_sha256=hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
            )
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Shared chat formatting and exact token traces for the local workers."""


def raw_trace(tokenizer, prompt_ids, response_ids, *, protocol=None):
    options = dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = {"prompt": tokenizer.decode(prompt_ids, **options),
              "response": tokenizer.decode(response_ids, **options),
              "prompt_token_ids": list(prompt_ids), "response_token_ids": list(response_ids)}
    if protocol:
        result["protocol"] = protocol
    return result

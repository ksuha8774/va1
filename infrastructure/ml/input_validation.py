"""Use the actual tokenizer and model limits before inference."""


class InputLengthError(ValueError):
    """The selected model would truncate or reject this input."""


def check_length(actual, limit, unit="токенов"):
    if limit is not None and actual > limit:
        raise InputLengthError(f"Запрос превышает лимит модели: {actual} из {limit} {unit}")


def token_limit(tokenizer, config, maximum=None):
    limits = (maximum, getattr(tokenizer, "model_max_length", None),
              getattr(config, "max_position_embeddings", None))
    return min((limit for limit in limits if isinstance(limit, int) and 0 < limit < 10**9), default=None)


def check_pipeline_length(pipe, text):
    tokenizer = getattr(pipe, "tokenizer", None)
    if tokenizer is not None:
        limit = token_limit(tokenizer, getattr(getattr(pipe, "model", None), "config", None))
        if limit is not None:
            encoded = tokenizer(text, truncation=False, verbose=False)
            check_length(len(encoded["input_ids"]), limit)


def check_gliner_length(model, text, labels):
    processor = getattr(model, "data_processor", None)
    if processor is None:
        return
    tokens = [token for token, _, _ in processor.words_splitter(text)]
    check_length(len(tokens), getattr(model.config, "max_len", None), "слов")
    tokenizer = processor.transformer_tokenizer
    limit = token_limit(tokenizer, getattr(model.config, "encoder_config", None))
    if limit is not None:
        inputs, _ = processor.prepare_inputs([tokens], [list(dict.fromkeys(labels))])
        if processor.preprocess_text:
            inputs = processor.prepare_texts(inputs)
        encoded = tokenizer(inputs, is_split_into_words=True, truncation=False, verbose=False)
        check_length(len(encoded["input_ids"][0]), limit)

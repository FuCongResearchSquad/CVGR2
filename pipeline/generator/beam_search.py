import torch


@torch.no_grad()
def cached_t5_beam_search(
    *,
    decoder,
    lm_head,
    encoder_hidden_states,
    encoder_attention_mask,
    max_length,
    num_beams,
    num_return_sequences,
    vocab_size,
    output_scale=1.0,
    input_embed_fn=None,
    include_start_token=False,
    return_scores=False,
):
    """Beam search with T5 self/cross-attention KV caches."""
    batch_size = int(encoder_hidden_states.size(0))
    beam_size = int(num_beams)
    max_length = int(max_length)
    num_return_sequences = int(num_return_sequences)
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")
    if beam_size <= 0 or beam_size > int(vocab_size):
        raise ValueError(
            f"num_beams must be in [1, {vocab_size}], got {beam_size}"
        )
    if num_return_sequences <= 0 or num_return_sequences > beam_size:
        raise ValueError(
            "num_return_sequences must be positive and no greater than num_beams"
        )

    device = encoder_hidden_states.device
    start_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
    prefill_inputs = (
        {"input_ids": start_ids}
        if input_embed_fn is None
        else {"input_ids": None, "inputs_embeds": input_embed_fn(start_ids)}
    )
    prefill = decoder(
        **prefill_inputs,
        encoder_hidden_states=encoder_hidden_states,
        encoder_attention_mask=encoder_attention_mask,
        use_cache=True,
        return_dict=True,
    )
    first_logits = lm_head(prefill.last_hidden_state[:, -1, :] * output_scale)
    first_log_probs = torch.log_softmax(first_logits, dim=-1)
    beam_scores, next_tokens = torch.topk(first_log_probs, beam_size, dim=-1)
    sequences = next_tokens.unsqueeze(-1)

    cache = prefill.past_key_values
    if cache is None:
        raise RuntimeError("T5 decoder did not return past_key_values with use_cache=True")

    if max_length > 1:
        cache.batch_repeat_interleave(beam_size)
        expanded_memory = encoder_hidden_states.repeat_interleave(beam_size, dim=0)
        expanded_mask = encoder_attention_mask.repeat_interleave(beam_size, dim=0)
        current_tokens = next_tokens.reshape(batch_size * beam_size, 1)

        for _ in range(1, max_length):
            step_inputs = (
                {"input_ids": current_tokens}
                if input_embed_fn is None
                else {
                    "input_ids": None,
                    "inputs_embeds": input_embed_fn(current_tokens),
                }
            )
            outputs = decoder(
                **step_inputs,
                past_key_values=cache,
                encoder_hidden_states=expanded_memory,
                encoder_attention_mask=expanded_mask,
                use_cache=True,
                return_dict=True,
            )
            logits = lm_head(outputs.last_hidden_state[:, -1, :] * output_scale)
            log_probs = torch.log_softmax(logits, dim=-1)
            candidate_scores = beam_scores.unsqueeze(-1) + log_probs.view(
                batch_size, beam_size, int(vocab_size)
            )
            candidate_scores = candidate_scores.view(batch_size, -1)
            beam_scores, candidate_indices = torch.topk(
                candidate_scores, beam_size, dim=-1
            )
            parent_beams = candidate_indices // int(vocab_size)
            next_tokens = candidate_indices % int(vocab_size)

            gather_index = parent_beams.unsqueeze(-1).expand(
                batch_size, beam_size, sequences.size(-1)
            )
            sequences = torch.gather(sequences, 1, gather_index)
            sequences = torch.cat([sequences, next_tokens.unsqueeze(-1)], dim=-1)

            batch_offsets = torch.arange(batch_size, device=device) * beam_size
            flat_parent = (parent_beams + batch_offsets[:, None]).reshape(-1)
            cache.batch_select_indices(flat_parent)
            current_tokens = next_tokens.reshape(batch_size * beam_size, 1)

    top_scores, top_indices = torch.topk(
        beam_scores, num_return_sequences, dim=-1
    )
    gather_index = top_indices.unsqueeze(-1).expand(
        batch_size, num_return_sequences, sequences.size(-1)
    )
    sequences = torch.gather(sequences, 1, gather_index)
    if include_start_token:
        start_column = torch.zeros(
            batch_size,
            num_return_sequences,
            1,
            dtype=torch.long,
            device=device,
        )
        sequences = torch.cat([start_column, sequences], dim=-1)
    if return_scores:
        return sequences, top_scores
    return sequences

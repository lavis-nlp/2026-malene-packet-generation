

def create_metadata_train(
    time_start,
    time_end,
    train_data, # List of filepaths
    eval_data, # List of filepaths
    config, # dict of all the relevant stuff
):
    time_diff = time_start - time_end

    # Create dict
    result = {
        "time_start": time_start,
        "time_end": time_end,
        "time_diff": time_diff,
        "train_data": train_data,
        "eval_data": eval_data,
        "config": config,
    }
    return result


def create_metadata_generation(
    time_start,
    time_end,
    generated_data, # List of filepaths
    reference_data, # List of filepaths
    metrics, # dict
    config, # dict of all the relevant stuff
):
    time_diff = time_start - time_end

    # Create dict
    result = {
        "time_start": time_start,
        "time_end": time_end,
        "time_diff": time_diff,
        "generated_data": generated_data,
        "reference_data": reference_data,
        "metrics": metrics,
        "config": config,
    }
    return result


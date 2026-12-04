"""Existing selector used by the labeling workflow."""


def select(trajectories, cv_filter, budget):
    if cv_filter is not None:
        raise NotImplementedError("implement the optional COLVAR filter")
    return [
        {"trajectory": i, "frame": frame}
        for i, stream in enumerate(trajectories)
        for frame, deviation in stream["candidates"]
    ][:budget]

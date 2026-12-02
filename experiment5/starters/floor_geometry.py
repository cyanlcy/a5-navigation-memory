def decide(observation, tools):
    points = tools.point()
    index = 1 if points[0] is None else 0
    view = observation["views"][index]
    if points[index] is None:
        score = tools.identify()
        index = int(score[1] > score[0])
        view = observation["views"][index]
        distance = 1.5
    else:
        vertical = points[index][1]
        calibration = observation["calibration"]
        ray = atan((2 * vertical - 1) * tan(radians(calibration["vertical_fov_deg"] / 2)))
        angle = radians(view["pitch"]) + ray
        distance = calibration["height_m"] / tan(angle) if angle > 0.02 else 12
    x = view["right_of_end_m"] + distance * (1 if view["heading"] > 0 else -1)
    return index, "right" if x > 0 else "left", {"distance": distance}

"""
Fixed color settings for the two real RealSense cameras.

With the default auto exposure, the mostly dark scene makes the cameras expose for the black
cloth: the white PLA parts clip to 255 (the tabletop face loses its holes and edges), and the
brightness changes as the white arm moves in and out of view. The renderer never clips, so this
is a sim-to-real gap exactly where insertion happens.

Pick the values with the tuner, write them below, and every real script that opens the cameras
applies the same ones:

    python -m src.real.tune_camera_exposure          # polymetis-local env, cameras plugged in

None keeps the camera's automatic control for that setting. exposure is in units of 100 us for
every camera, so 330 = 33 ms, the longest that keeps 30 fps. That is the D435 color sensor's own
unit; the D405 counts in us, and get_exposure()/set_exposure() convert. gain is in the sensor's
own units, which aren't comparable between the two models.
Options stay on the camera until it is power-cycled, so apply_color_settings() always sets
every option explicitly, auto included.
"""

import pyrealsense2 as rs

COLOR_SETTINGS = {
    "front": dict(exposure=30, gain=64, white_balance=None),
    "wrist": dict(exposure=30, gain=64, white_balance=None),
}


def _set(sensor, option, value):
    r = sensor.get_option_range(option)
    if not r.min <= value <= r.max:
        raise ValueError(f"{option.name} = {value} is outside [{r.min}, {r.max}]")
    sensor.set_option(option, float(value))


def get_color_sensor(pipe):
    """The sensor with the color controls of a started pipeline.

    The D405 has no separate color sensor: its color image comes from the stereo module.
    """
    device = pipe.get_active_profile().get_device()
    try:
        return device.first_color_sensor()
    except RuntimeError:
        return device.first_depth_sensor()


def exposure_scale(sensor) -> int:
    """Sensor exposure units per 100 us: 1 for a color sensor (D435), 100 for a stereo module (D405)."""
    return 100 if sensor.is_depth_sensor() else 1


def get_exposure(sensor) -> float:
    """Exposure in units of 100 us, on any camera."""
    return sensor.get_option(rs.option.exposure) / exposure_scale(sensor)


def set_exposure(sensor, value):
    """Set the exposure in units of 100 us, on any camera."""
    _set(sensor, rs.option.exposure, value * exposure_scale(sensor))


def apply_color_settings(pipe, settings: dict, name: str = "") -> dict:
    """Apply exposure/gain/white balance to a started pipeline's color sensor.

    exposure set: manual exposure, with gain as given (the sensor's default gain if None).
    exposure None: auto exposure. white_balance None: auto white balance.
    Returns the values read back from the camera, for logging in the episode metadata.
    """
    sensor = get_color_sensor(pipe)

    if settings.get("exposure") is not None:
        sensor.set_option(rs.option.enable_auto_exposure, 0)
        set_exposure(sensor, settings["exposure"])
        gain = settings.get("gain")
        _set(sensor, rs.option.gain, gain if gain is not None else sensor.get_option_range(rs.option.gain).default)
    else:
        sensor.set_option(rs.option.enable_auto_exposure, 1)

    if settings.get("white_balance") is not None:
        sensor.set_option(rs.option.enable_auto_white_balance, 0)
        _set(sensor, rs.option.white_balance, settings["white_balance"])
    else:
        sensor.set_option(rs.option.enable_auto_white_balance, 1)

    applied = dict(
        auto_exposure=bool(sensor.get_option(rs.option.enable_auto_exposure)),
        exposure=get_exposure(sensor),
        gain=sensor.get_option(rs.option.gain),
        auto_white_balance=bool(sensor.get_option(rs.option.enable_auto_white_balance)),
        white_balance=sensor.get_option(rs.option.white_balance),
    )
    if applied["auto_exposure"]:
        desc = "auto exposure"
    else:
        desc = f"exposure {applied['exposure']:.0f}, gain {applied['gain']:.0f}"
    desc += ", auto white balance" if applied["auto_white_balance"] else f", white balance {applied['white_balance']:.0f} K"
    print(f"{name} camera: {desc}")
    return applied

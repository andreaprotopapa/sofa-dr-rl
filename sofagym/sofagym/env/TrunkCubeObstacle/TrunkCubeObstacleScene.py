import sys

import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()) + "/../")
sys.path.insert(0, str(pathlib.Path(__file__).parent.absolute()))

from sofagym.env.TrunkCube.TrunkCubeScene import createScene as create_trunkcube_scene


def createScene(
    rootNode,
    config={"source": [-600.0, -25, 100], "target": [30, -25, 100], "goalPos": [0, 0, 0]},
    mode="simu_and_visu",
):
    """
    Reuse the original TrunkCube scene and then add a single fixed obstacle.
    """
    rootNode = create_trunkcube_scene(rootNode, config=config, mode=mode)

    if not hasattr(rootNode, "Simulation"):
        raise ValueError(
            "TrunkCubeObstacleScene expected rootNode.Simulation to exist after base scene creation."
        )

    for required_key in ("obstacle_translation", "obstacle_rotation", "obstacle_scale_xyz", "obstacle_mass", "floorHeight"):
        if required_key not in config:
            raise ValueError(f"Missing required config key: {required_key}")

    # Use the exact same object construction path as the working cube in TrunkCubeScene.
    from sofagym.env.TrunkCube.TrunkCubeScene import CreateObject

    visu = "visu" in mode
    simu = "simu" in mode

    if "dt" not in config:
        raise ValueError("Missing required config key: dt")
    dt_value = float(config["dt"])
    if dt_value <= 0.0:
        raise ValueError(f"dt must be > 0. Got {dt_value}.")
    rootNode.dt.value = dt_value

    fast_contact = bool(config.get("fast_contact", False))
    if fast_contact and simu:
        for required_key in (
            "fast_contact_solver_max_iterations",
            "fast_contact_solver_tolerance",
            "fast_contact_alarm_distance",
            "fast_contact_contact_distance",
            "fast_contact_disable_line_point_on_obstacle",
        ):
            if required_key not in config:
                raise ValueError(f"Missing required config key for fast_contact mode: {required_key}")

        if not hasattr(rootNode, "GenericConstraintSolver"):
            raise ValueError("Expected rootNode.GenericConstraintSolver to exist in fast_contact mode.")
        if not hasattr(rootNode, "LocalMinDistance"):
            raise ValueError("Expected rootNode.LocalMinDistance to exist in fast_contact mode.")

        solver_max_iterations = int(config["fast_contact_solver_max_iterations"])
        solver_tolerance = float(config["fast_contact_solver_tolerance"])
        alarm_distance = float(config["fast_contact_alarm_distance"])
        contact_distance = float(config["fast_contact_contact_distance"])

        if solver_max_iterations <= 0:
            raise ValueError(f"fast_contact_solver_max_iterations must be > 0. Got {solver_max_iterations}.")
        if solver_tolerance <= 0.0:
            raise ValueError(f"fast_contact_solver_tolerance must be > 0. Got {solver_tolerance}.")
        if contact_distance <= 0.0:
            raise ValueError(f"fast_contact_contact_distance must be > 0. Got {contact_distance}.")
        if alarm_distance < contact_distance:
            raise ValueError(
                "fast_contact_alarm_distance must be >= fast_contact_contact_distance. "
                f"Got alarm={alarm_distance}, contact={contact_distance}."
            )

        rootNode.GenericConstraintSolver.maxIterations = solver_max_iterations
        rootNode.GenericConstraintSolver.tolerance = solver_tolerance
        rootNode.LocalMinDistance.alarmDistance = alarm_distance
        rootNode.LocalMinDistance.contactDistance = contact_distance

        print(
            "[WARNING] fast_contact mode enabled for TrunkCubeObstacle: "
            f"maxIterations={solver_max_iterations}, tolerance={solver_tolerance}, "
            f"alarmDistance={alarm_distance}, contactDistance={contact_distance}"
        )

    scale_xyz = config["obstacle_scale_xyz"]
    if not isinstance(scale_xyz, (list, tuple)) or len(scale_xyz) != 3:
        raise ValueError(f"obstacle_scale_xyz must be a 3D vector, got: {scale_xyz}")
    sx = float(scale_xyz[0])
    sy = float(scale_xyz[1])
    sz = float(scale_xyz[2])
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise ValueError(f"obstacle_scale_xyz must contain strictly positive values. Got: {scale_xyz}")
    if abs(sx - sz) > 1e-9:
        raise ValueError(
            "For robust exact-cube collision mode, obstacle_scale_xyz[0] must equal obstacle_scale_xyz[2]. "
            f"Got sx={sx}, sz={sz}."
        )
    segments_float = sy / sx
    segments_rounded = round(segments_float)
    if abs(segments_float - segments_rounded) > 1e-9:
        raise ValueError(
            "For robust exact-cube collision mode, obstacle_scale_xyz[1] must be an integer multiple of "
            "obstacle_scale_xyz[0]. "
            f"Got sy/sx={segments_float}. Example valid values: sx=8 -> sy=8,16,24,..."
        )
    n_segments = int(segments_rounded)
    if n_segments < 1:
        raise ValueError(f"Number of obstacle segments must be >= 1. Computed: {n_segments}")

    translation = list(config["obstacle_translation"])
    if not isinstance(translation, list) or len(translation) != 3:
        raise ValueError(f"obstacle_translation must be a 3D vector, got: {config['obstacle_translation']}")

    target_y = float(config["floorHeight"]) + float(scale_xyz[1])
    if abs(float(translation[1]) - target_y) > 1e-12:
        print(
            "[WARNING] TrunkCubeObstacleScene overriding obstacle y translation "
            f"from {translation[1]} to {target_y} to ensure floor contact."
        )
    translation[1] = target_y

    total_mass = float(config["obstacle_mass"])
    if total_mass <= 0.0:
        raise ValueError(f"obstacle_mass must be > 0. Got: {total_mass}")
    mass_per_segment = total_mass / n_segments

    # Build the obstacle from vertically stacked cubes using the exact same CreateObject path
    # as the working trunk/cube setup, but as static root objects (like floor/wall),
    # to avoid adding extra dynamic rigid bodies in the Simulation solver.
    x_center = float(translation[0])
    z_center = float(translation[2])
    floor_height = float(config["floorHeight"])
    for seg_idx in range(n_segments):
        segment_center_y = floor_height + sx * (2 * seg_idx + 1)
        obstacle_segment = CreateObject(
            rootNode,
            name=f"Obstacle_{seg_idx}",
            surfaceMeshFileName="mesh/smCube27.obj",
            visu=visu,
            simu=simu,
            color=[0.8, 0.2, 0.2, 1.0],
            isAStaticObject=True,
            translation=[x_center, segment_center_y, z_center],
            rotation=config["obstacle_rotation"],
            totalMass=mass_per_segment,
            uniformScale=sx,
        )
        if simu and fast_contact and bool(config["fast_contact_disable_line_point_on_obstacle"]):
            # Keep triangle contacts for the obstacle and disable line/point obstacle contacts,
            # which are costly and usually less relevant here.
            obstacle_segment.collision.LineCollisionModel.simulated = False
            obstacle_segment.collision.PointCollisionModel.simulated = False
            obstacle_segment.collision.LineCollisionModel.moving = False
            obstacle_segment.collision.PointCollisionModel.moving = False

    return rootNode

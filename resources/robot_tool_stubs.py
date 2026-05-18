def avoid_api_move(x: float, y: float, z: float, time: float) -> str:
    return f"move x={x} y={y} z={z} time={time}"


def avoid_api_stop() -> str:
    return "stop"


def backtracking_via_timestamp(timestamp: float) -> dict:
    return {"success": True, "timestamp": timestamp}


def backtracking_via_second(seconds: float) -> dict:
    return {"success": True, "seconds": seconds}


def stop_backtracking_drive() -> dict:
    return {"success": True}


def task_planner(instruction: str) -> str:
    return f"Task 1: {instruction}"


def check_client_status() -> str:
    return "Client thread is available in the offline stub."


def client_thread_on(command: str) -> str:
    return f"navigation command: {command}"


def client_thread_off() -> str:
    return "client thread off"


def get_lidar_slam_timestamp() -> dict:
    return {"success": True, "timestamp": 0.0}
